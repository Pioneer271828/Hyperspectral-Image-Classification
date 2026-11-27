"""Benchmark paired FP32, original CUDA INT8 and optimized CUDA INT8 frozen scans."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn

from compression.int8_cuda_pointwise import CudaInt8PointConvOptimized, CudaPointwiseExecutionError
from compression.int8_model import _replace
from compression.int8_torchao_reference import frozen_parameters
from inference import wp10_precision_deployment as wp
from inference.native_deployment import Runtime
from inference.wp11_frozen_deployment import deployment_arithmetic, place_requests
from research_runtime import code_snapshot, external_directory, require_frozen_code, write_json
from scripts.benchmark_wp10_cuda_pointwise import duration_ms, summarize
from scripts.qualify_wp10_cuda_pointwise import ARM, LAYER, compare, hashes, layer_input_hook, run
from transfer.container_runtime import training_container_kind
from transfer.p4_runtime_device import snapshot


ARMS = ("same-weights-fp32", "reference", "optimized", "budget-fp32")


class SameWeightFloatControl(nn.Module):
    """Dequantize the frozen QAT weights; execute an actual FP32 1x1 convolution."""

    def __init__(self, native):
        super().__init__()
        p = frozen_parameters(native)
        self.register_buffer("weight", (p["weight"].float()*p["weight_scales"].float()[:, None])[:, :, None, None])
        self.eval()

    def forward(self, x):
        return torch.nn.functional.conv2d(x, self.weight)


def open_runtime(cap, plan, arm, device):
    if arm == "same-weights-fp32":
        model, _ = wp._load_archived(cap, plan, ARM)
        _replace(model, LAYER, SameWeightFloatControl(model.get_submodule(LAYER)))
    elif arm == "budget-fp32":
        model, _ = wp._load(cap, plan, "fp32", None)
    else:
        model, _ = wp._load(cap, plan, ARM, None, cuda_pointwise=True, cuda_variant=arm)
    runtime = Runtime(device=device, full=model)
    layer = model.get_submodule(LAYER)
    return runtime, layer if arm == "optimized" else None


def rotations(rounds):
    for index in range(rounds):
        offset = index % len(ARMS)
        arms = ARMS[offset:] + ARMS[:offset]
        for arm in (arms if (index//len(ARMS))%2 == 0 else tuple(reversed(arms))):
            yield index, arm


def check_proofs(proofs, plan, numeric, code):
    wp.require_cuda_pointwise(numeric["device"])
    for arm, pin in proofs.items():
        wp.read_cuda_pointwise_proof(pin, plan, numeric, code, cuda_variant=arm)


def point_scan(layer, inputs):
    if type(layer) is CudaInt8PointConvOptimized:
        with layer.pending_inputs() as checks:
            for x in inputs:
                layer(x)
            if len(checks) != 2*len(inputs) or not layer.inputs_finite(checks):
                raise ValueError("Invalid microbenchmark activation")
    else:
        for x in inputs:
            layer(x)


def point_profile(layer, inputs):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, profile_memory=True, record_shapes=True) as trace:
        with torch.profiler.record_function("wp10_point_scan"):
            point_scan(layer, inputs)
        torch.cuda.synchronize()
    root = next(e for e in trace.events() if e.name == "wp10_point_scan")
    def events(ev):
        yield ev
        for child in ev.cpu_children:
            yield from events(child)
    ops = list(events(root))
    return dict(positive_self_device_bytes=sum(max(0, e.self_device_memory_usage) for e in ops),
                device_allocating_ops=sum(e.self_device_memory_usage > 0 for e in ops),
                stream_synchronizations=sum(e.name == "cudaStreamSynchronize" for e in ops),
                gpu_names=Counter(k.name for e in ops for k in e.kernels))


def point_cost(layers, inputs):
    samples = {arm: [] for arm in ARMS}
    for index, arm in rotations(28):
        torch.cuda.synchronize()
        start, terminal = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        wall = perf_counter_ns()
        start.record()
        point_scan(layers[arm], inputs)
        terminal.record()
        terminal.synchronize()
        if index >= 4:
            samples[arm].append(dict(cuda_event_ms=start.elapsed_time(terminal), synchronized_wall_ms=duration_ms(wall)))
    return {arm: dict(
        views={col:summarize([r[col] for r in rows]) for col in rows[0]},
        profile=point_profile(layers[arm], inputs)) for arm, rows in samples.items()}


def scope_test(cap, plan, dev, original, native_layer_input):
    model, _ = wp._load(cap, plan, ARM, None, cuda_pointwise=True, cuda_variant="optimized")
    other = model.get_submodule(LAYER).to(dev)
    before = original(native_layer_input)
    other.integer_weight.neg_()  # Test-local synthetic foreign state; the frozen package stays unchanged.
    changed = other(native_layer_input)
    after = original(native_layer_input)
    if torch.equal(before, changed) or not torch.equal(before, after):
        raise ValueError("A different loaded instance reused the first model's weight")
    for replacement in (float("nan"), float("inf"), -float("inf")):
        broken = native_layer_input.clone()
        broken[0,0,0,0] = replacement
        try:
            original(broken)
        except CudaPointwiseExecutionError:
            pass
        else:
            raise ValueError("A direct nonfinite layer input was accepted")
        with original.pending_inputs() as marks:
            original(broken)
            if original.inputs_finite(marks):
                raise ValueError("A deferred nonfinite layer input was accepted")
        if not torch.equal(original(native_layer_input), before):
            raise ValueError("Validation scope leaked across standalone calls")
    return dict(model_switch_preserved=True, invalid_fixture_direct_and_deferred=["nan","+inf","-inf"])


def warm(cap, plan, gpu, code, proofs):
    with deployment_arithmetic(gpu) as numeric, torch.no_grad():
        check_proofs(proofs, plan, numeric, code)
        requests = place_requests(wp.read_requests(cap, plan), numeric["device"])
        runtimes = {arm: open_runtime(cap, plan, arm, numeric["device"]) for arm in ARMS}
        layers = {arm: pair[0].full.get_submodule(LAYER) for arm, pair in runtimes.items()}
        activations = []
        saved = layer_input_hook(layers["reference"], activations)
        try:
            ref = run(runtimes["reference"][0], requests)
        finally:
            layers["reference"].forward = saved
        expected = {"reference": hashes(ref)}
        for arm in ARMS:
            if arm != "reference":
                output = run(runtimes[arm][0], requests, runtimes[arm][1])
                expected[arm] = hashes(output)
                if arm == "same-weights-fp32":
                    float_delta = compare(ref, output)
        if expected["optimized"] != expected["reference"]:
            raise ValueError("Optimized scan must exactly reproduce original CUDA INT8")
        scope = scope_test(cap, plan, numeric["device"], layers["optimized"], activations[0])
        for _, arm in rotations(2):
            run(runtimes[arm][0], requests, runtimes[arm][1])
        costs = {arm: [] for arm in ARMS}
        for index, arm in rotations(12):
            before = snapshot(gpu)
            torch.cuda.synchronize()
            clock = perf_counter_ns()
            values = run(runtimes[arm][0], requests, runtimes[arm][1])
            torch.cuda.synchronize()
            ms = duration_ms(clock)
            if hashes(values) != expected[arm]:
                raise ValueError("Repeated scan differed after switching arms")
            costs[arm].append(dict(index=index, ms=ms, before=before, after=snapshot(gpu)))
        point = point_cost(layers, activations)
    return costs, expected, point, scope, float_delta


def cold_worker(cap, plan, arm, gpu, code, proofs, out):
    with deployment_arithmetic(gpu) as numeric:
        check_proofs(proofs, plan, numeric, code)
        torch.cuda.reset_peak_memory_stats()
        requests = place_requests(wp.read_requests(cap, plan), numeric["device"])
        runtime, layer = open_runtime(cap, plan, arm, numeric["device"])
        predictions = run(runtime, requests, layer)
        peak = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    write_json(out, dict(hashes=hashes(predictions), memory=peak, selected=arm))


def cold(args, out, expected):
    cli = [sys.executable, "-B", str(Path(__file__).resolve()), "--expected-commit", args.expected_commit,
           "--inputs", str(args.inputs), "--gpu", args.gpu,
           "--reference-proof", *args.reference_proof, "--optimized-proof", *args.optimized_proof]
    rows = {arm: [] for arm in ARMS}
    for index, arm in rotations(3):
        target = out / f"cold-{index}-{arm}.json"
        before = snapshot(args.gpu)
        start = perf_counter_ns()
        with target.with_suffix(".log").open("xb") as stream:
            subprocess.run([*cli, "--cold-worker", arm, "--out", str(target)],
                           check=True, stdout=stream, stderr=subprocess.STDOUT)
        ms = duration_ms(start)
        observation = json.loads(target.read_bytes())
        if observation["selected"] != arm or observation["hashes"] != expected[arm]:
            raise ValueError("Restored cold arm differs from resident arm")
        rows[arm].append(dict(index=index, ms=ms, before=before, after=snapshot(args.gpu), **observation))
    return rows


def fallback(cap, code, proof, gpu, out, expected):
    observations = {}
    original_mm = torch._int_mm
    original_forward = CudaInt8PointConvOptimized.forward
    for fault in ("second_integer_call", "nonfinite_input"):
        calls = 0

        def broken_mm(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("Injected second integer failure")
            return original_mm(*args, **kwargs)

        def broken_input(layer, x):
            nonlocal calls
            calls += 1
            if calls == 2:
                x = x.clone()
                x[0,0,0,0] = float("nan")
            return original_forward(layer, x)

        injection = (patch("torch._int_mm", side_effect=broken_mm) if fault == "second_integer_call"
                     else patch.object(CudaInt8PointConvOptimized, "forward", broken_input))
        target = out/f"fallback-{fault}"
        with injection:
            wp.execute(cap, wp.QAT_PLAN, target, code, requested=ARM, gpu=gpu,
                       cuda_pointwise_proof=proof, cuda_pointwise_variant="optimized")
        receipt = json.loads((target/"receipt.json").read_bytes())
        observed = hashes(torch.load(target/"predictions.pt", map_location="cpu", weights_only=True))
        if (receipt["executed"] != "fp32" or receipt["reason"] != "cuda_pointwise_execution_failed"
                or observed != expected):
            raise ValueError("Optimized fault did not replay the complete FP32 control")
        observations[fault] = dict(calls_before_replay=calls, attempted=receipt["recovered_attempt"],
                                   replayed_fp32_exact=True)
    return observations


def paired(rows):
    values = {arm:summarize([r["ms"] for r in data]) for arm, data in rows.items()}
    deltas = [o["ms"]-r["ms"] for o, r in zip(rows["optimized"], rows["reference"], strict=True)
              if o["index"] == r["index"]]
    if len(deltas) != len(rows["reference"]):
        raise ValueError("Mismatched pair identity")
    rng = random.Random(20261128)
    boot = torch.tensor([median(rng.choices(deltas, k=len(deltas))) for _ in range(4096)], dtype=torch.float64)
    return dict(arms=values, delta_opt_minus_original_ms=deltas, median_delta_ms=median(deltas),
                bootstrap_interval_conditional_ms=[boot.quantile(.025).item(),boot.quantile(.975).item()])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expected-commit", required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--reference-proof", nargs=2, required=True)
    ap.add_argument("--optimized-proof", nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cold-worker", choices=ARMS)
    args = ap.parse_args()
    code = code_snapshot()
    if not training_container_kind() or code["dirty"] or code["commit"] != args.expected_commit:
        raise ValueError("Clean expected LXC checkout required")
    out = external_directory(args.out)
    cap = args.inputs.resolve(strict=True)
    if out == cap or out.is_relative_to(cap) or out.exists():
        raise ValueError("Use a new output outside the frozen capsule")
    _, plan = wp.read_source(cap/"source-plan.json", wp.QAT_PLAN)
    proofs = {"reference":args.reference_proof, "optimized":args.optimized_proof}
    if args.cold_worker:
        cold_worker(cap, plan, args.cold_worker, args.gpu, code, proofs, out)
        return
    out.mkdir()
    warm_rows, expected, point, scope, float_delta = warm(cap, plan, args.gpu, code, proofs)
    write_json(out/"warm.json", dict(rows=warm_rows, hashes=expected, point=point, scope=scope,
                                    same_weights_fp32_vs_original_int8=float_delta, paired=paired(warm_rows)))
    cold_rows = cold(args, out, expected)
    write_json(out/"cold.json", dict(rows=cold_rows, paired=paired(cold_rows)))
    faults = fallback(cap, code, args.optimized_proof, args.gpu, out, expected["budget-fp32"])
    require_frozen_code(code)
    write_json(out/"receipt.json", dict(commit=code["commit"], source_hash=code["source_hash"], gpu=args.gpu,
               plan_sha256=wp.QAT_PLAN, proof_shas={arm:p[1] for arm,p in proofs.items()}, fallback=faults,
               calibration_updates=0, optimizer_updates=0, raw_label_reads=0, query_reads=0))


if __name__ == "__main__":
    main()
