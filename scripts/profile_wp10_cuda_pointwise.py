"""Attribute the original WP10 CUDA pointwise and its frozen native inputs."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path.cwd()))
import torch

from compression.int8_cuda_pointwise import CudaInt8PointConv, require_cuda_pointwise
from inference import wp10_precision_deployment as wp
from inference.native_deployment import Runtime
from inference.wp11_frozen_deployment import deployment_arithmetic, place_requests
from research_runtime import code_snapshot, external_directory, write_json
from scripts.qualify_wp10_cuda_pointwise import ARM, LAYER, layer_input_hook, run
from transfer.container_runtime import training_container_kind
from transfer.p4_runtime_device import snapshot


def elapsed(start):
    return (perf_counter_ns()-start)/1e6


def quantiles(values):
    t = torch.tensor(values, dtype=torch.float64)
    return dict(samples=len(values), p50_ms=t.quantile(.50).item(), p95_ms=t.quantile(.95).item())


def split_forward(layer, x, stage, *, export=False):
    """Split the original forward at semantic boundaries without internal timing barriers."""
    flag = stage("finite_device", lambda: torch.isfinite(x).all())
    if not stage("finite_host_read", flag.item):
        raise ValueError("Nonfinite layer input")
    values = stage("float_layout", lambda: x.permute(0, 2, 3, 1).reshape(-1, 64).contiguous())
    lo, hi = -layer.input_zero, 127-layer.input_zero
    pixels = stage("input_quantization", lambda:
        values.clamp(lo*layer.input_scale, hi*layer.input_scale).mul(1/layer.input_scale).round().clamp(lo, hi).to(torch.int8))
    weight = stage("weight_view", lambda: layer.integer_weight.T)
    accum = stage("integer_gemm", lambda: torch._int_mm(pixels, weight))

    def output_codes():
        scaled = accum.float().mul(layer.accumulator_scale).mul(1/layer.output_scale)
        codes = scaled.round().add(layer.output_zero).clamp(0,255).to(torch.uint8)
        return codes.view(x.shape[0], x.shape[2], x.shape[3], 128).permute(0,3,1,2)

    codes = stage("output_requantization", output_codes)
    value = stage("output_dequantization", lambda: (codes.float()-layer.output_zero)*layer.output_scale)
    if export:
        stage("external_cpu_output", value.cpu)
    return value


def timing_sweep(layer, inputs, split):
    torch.cuda.synchronize()
    started = perf_counter_ns()
    events = []
    host = Counter()

    def stage(name, operation):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        start = perf_counter_ns()
        value = operation()
        host[name] += elapsed(start)
        e1.record()
        events.append((name, e0, e1))
        return value

    for x in inputs:
        if split:
            split_forward(layer, x, stage, export=True)
        else:
            stage("unmodified_pointwise", lambda: layer(x))
    before_barrier = perf_counter_ns()
    torch.cuda.synchronize()
    host["terminal_barrier"] = elapsed(before_barrier)
    total = elapsed(started)
    gpu = Counter()
    for name, a, b in events:
        gpu[name] += a.elapsed_time(b)
    return {"wall_ms":total, "host_ms":dict(host), "cuda_event_ms":dict(gpu)}


def profiler_sweep(layer, inputs):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=activities, profile_memory=True, record_shapes=True) as trace:
        def stage(name, operation):
            with torch.profiler.record_function("wp10_stage::" + name):
                return operation()
        for x in inputs:
            split_forward(layer, x, stage, export=True)
        torch.cuda.synchronize()
    main = [ev for ev in trace.events() if ev.name.startswith("wp10_stage::")]
    def descendants(ev):
        yield ev
        for child in ev.cpu_children:
            yield from descendants(child)
    stages = {}
    for region in main:
        name = region.name.split("::", 1)[1]
        entry = stages.setdefault(name, dict(calls=0, host_us=0, linked_kernel_us=0,
                                      positive_self_device_bytes=0, allocator_ops=Counter(),
                                      driver_barriers=Counter(), kernel_names=Counter()))
        entry["calls"] += 1
        entry["host_us"] += region.cpu_time_total
        # Each profiler kernel link belongs to an ATen node. Use the linked activity,
        # rather than counting a cudaLaunch in both the parent and child.
        for ev in descendants(region):
            if ev.self_device_memory_usage > 0:
                entry["positive_self_device_bytes"] += ev.self_device_memory_usage
                entry["allocator_ops"][ev.name] += 1
            if "synchronize" in ev.name.lower():
                entry["driver_barriers"][ev.name] += 1
            for kernel in ev.kernels:
                entry["kernel_names"][kernel.name] += 1
                entry["linked_kernel_us"] += kernel.duration
    return stages


def capture(cap, plan, device):
    requests = place_requests(wp.read_requests(cap, plan), device)
    model, _ = wp._load(cap, plan, ARM, None, cuda_pointwise=True)
    runtime = Runtime(device=device, full=model)
    layer = model.get_submodule(LAYER)
    samples = []
    restore = layer_input_hook(layer, samples)
    try:
        run(runtime, requests)
    finally:
        layer.forward = restore
    if len(samples) != 5 or any(tuple(x.shape) != (1,64,28,28) for x in samples):
        raise ValueError("Unexpected original pointwise inputs")
    return layer, samples


def probe(cap, gpu):
    _, plan = wp.read_source(cap / "source-plan.json", wp.QAT_PLAN)
    before = snapshot(gpu)
    with deployment_arithmetic(gpu) as numeric, torch.no_grad():
        require_cuda_pointwise(numeric["device"])
        layer, inputs = capture(cap, plan, numeric["device"])
        native, _ = wp._load_archived(cap, plan, ARM)
        original = native.get_submodule(LAYER)
        def same(name, operation):
            return operation()
        for x in inputs:
            if not torch.equal(layer(x), split_forward(layer, x, same)):
                raise ValueError("Profile phases changed the original output")
        prep = {"cpu_pack_ms": [], "transfer_ms": [], "allocation_only_host_ms": [],
                "functional_gemm_host_ms": [], "preallocated_gemm_host_ms": []}
        pixels = layer.centered_pixels(inputs[0])
        weight = layer.integer_weight.T
        out = torch.empty((784,128), dtype=torch.int32, device=pixels.device)
        original_acc = torch._int_mm(pixels, weight)
        for _ in range(12):
            start = perf_counter_ns()
            prepared = CudaInt8PointConv(original)
            prep["cpu_pack_ms"].append(elapsed(start))
            torch.cuda.synchronize()
            start = perf_counter_ns()
            prepared.to(pixels.device)
            torch.cuda.synchronize()
            prep["transfer_ms"].append(elapsed(start))
            for name, action in (
                ("allocation_only_host_ms", lambda: torch.empty_like(out)),
                ("functional_gemm_host_ms", lambda: torch._int_mm(pixels, weight)),
                ("preallocated_gemm_host_ms", lambda: torch.ops.aten._int_mm.out(pixels, weight, out=out)),
            ):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                action()
                prep[name].append(elapsed(start))
        if not torch.equal(original_acc, out):
            raise ValueError("Preallocated GEMM changed the accumulator")
        for _ in range(3):
            timing_sweep(layer,inputs,True)
            timing_sweep(layer,inputs,False)
        instrumented, total = [], []
        for index in range(16):
            # Reverse order in alternate pairs to reduce drift.
            for split in ((True, False) if index%2==0 else (False,True)):
                (instrumented if split else total).append(timing_sweep(layer,inputs,split))
        trace = profiler_sweep(layer, inputs)
        # A transposed view should share storage and add no per-call packing.
        layout = [dict(input_stride=list(x.stride()), copied_float=x.data_ptr() !=
                       x.permute(0,2,3,1).reshape(-1,64).contiguous().data_ptr())
                  for x in inputs]
        view = layer.integer_weight.T
        weight = dict(shape=list(view.shape), stride=list(view.stride()),
                      shares_storage=view.data_ptr()==layer.integer_weight.data_ptr())
    return dict(schema="wp10_cuda_pointwise_stage_probe_v1", baseline=code_snapshot()["commit"],
                mode="frozen_qat_first", plan_sha256=wp.QAT_PLAN, device_before=before,
                device_after=snapshot(gpu), layout=layout, weight=weight,
                profiles=trace, instrumented=instrumented, unmodified=total,
                preparation={name:quantiles(values) for name,values in prep.items()},
                observations=5, optimizer_updates=0, calibration_updates=0, query_reads=0, raw_label_reads=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expected-commit", required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    code = code_snapshot()
    if not training_container_kind() or code["dirty"] or code["commit"] != args.expected_commit:
        raise ValueError("Clean expected LXC checkout required")
    out = external_directory(args.out)
    if out.exists():
        raise FileExistsError(out)
    write_json(out, probe(args.inputs.resolve(strict=True), args.gpu))


if __name__ == "__main__":
    main()
