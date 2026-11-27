"""Qualify the original frozen WP10 single-layer QAT capsule on an explicit CUDA UUID."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from compression.int8_cuda_pointwise import require_cuda_pointwise
from compression.int8_model import _replace
from compression.int8_torchao_onednn import OneDNNPointConv
from inference import wp10_precision_deployment as wp
from inference.native_deployment import Runtime
from inference.wp11_frozen_deployment import deployment_arithmetic, place_requests
from research_runtime import code_snapshot, external_directory, require_frozen_code, write_json
from transfer.container_runtime import training_container_kind
from transfer.p4_runtime_device import snapshot


ARM = "qat-first"
LAYER = wp.LAYER_ORDER[0]


def run(runtime, requests, optimized_layer=None):
    result = wp.run_precision_scan(runtime, requests, optimized_layer)
    return [tuple(value.cpu() for value in row) for row in result["predictions"]]


def hashes(predictions):
    return [dict(zip(wp.HEADS, map(wp.tensor_hash, row), strict=True)) for row in predictions]


def compare(reference, candidate):
    result = {name: dict(probabilities=0, pixels=0, max_abs=0., tolerance_violations=0, argmax_changed=0)
              for name in wp.HEADS}
    for expected, actual in zip(reference, candidate, strict=True):
        for name, a, b in zip(wp.HEADS, expected, actual, strict=True):
            if a.shape != b.shape or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise ValueError("Unexpected deployed probability shape or finite scope")
            delta = (b - a).abs()
            row = result[name]
            row["probabilities"] += a.numel()
            row["pixels"] += a.numel() // a.shape[-1]
            row["max_abs"] = max(row["max_abs"], float(delta.max()))
            row["tolerance_violations"] += int((delta > 1e-6 + 1e-5*a.abs()).sum())
            row["argmax_changed"] += int((a.argmax(dim=-1) != b.argmax(dim=-1)).sum())
    return result


def layer_input_hook(layer, capture):
    forward = layer.forward

    def observe(x):
        capture.append(x.detach().clone())
        return forward(x)

    layer.forward = observe
    return forward


def cpu_reference(cap, plan, requests):
    started = monotonic()
    with deployment_arithmetic(None):
        fp32, _ = wp._load(cap, plan, "fp32", None)
        dense = run(Runtime(device="cpu", full=fp32), requests)
        native, _ = wp._load_archived(cap, plan, ARM)
        wp._read(wp._local(cap, "backend.json", plan["backend"]))
        one_dnn = OneDNNPointConv(native.get_submodule(LAYER))
        _replace(native, LAYER, one_dnn)
        quantized = run(Runtime(device="cpu", full=native), requests)
    return one_dnn, dense, quantized, monotonic() - started


def boundary_inputs(reference):
    scale, zero = reference.input_scale, reference.input_zero
    lower, upper = -zero*scale, (127-zero)*scale
    half = (torch.arange(127, dtype=torch.float32) + 0.5 - zero) * scale
    values = torch.cat((torch.tensor([lower-10*scale, lower, 0, upper, upper+10*scale]), half,
                        torch.nextafter(half, torch.full_like(half, -torch.inf)),
                        torch.nextafter(half, torch.full_like(half, torch.inf))))
    padded = torch.nn.functional.pad(values, (0, (-values.numel()) % 64))
    rectangular = padded.view(1, 1, -1, 64).permute(0, 3, 1, 2)
    return [rectangular, rectangular[:, :, :, :1], rectangular.transpose(2, 3)]


def layer_check(backend, one_dnn, samples):
    weight = backend.integer_weight.cpu().to(torch.int64)
    rows = []
    for kind, item in samples:
        on_gpu = item.to(backend.integer_weight.device)
        on_cpu = item.cpu()
        centered = backend.centered_pixels(on_gpu)
        reference = one_dnn.quantize_input(on_cpu).int_repr().permute(0, 2, 3, 1).reshape(-1, 64)
        ref_centered = reference.to(torch.int64) - backend.input_zero
        i32 = backend.accumulate(centered).cpu()
        ref_codes = one_dnn.codes(on_cpu)
        observed = backend.codes(on_gpu).cpu()
        rows.append(dict(kind=kind, shape=tuple(item.shape), accumulator_dtype=str(i32.dtype),
                         values=observed.numel(), input_mismatch=int((centered.cpu()!=ref_centered).sum()),
                         accumulator_mismatch=int((i32!=ref_centered @ weight.T).sum()),
                         output_mismatch=int((observed!=ref_codes).sum()),
                         saturated_zero=int((ref_codes==0).sum()), saturated_255=int((ref_codes==255).sum())))
    return rows


def qualifier(cap, plan, gpu, code, *, cuda_variant="reference"):
    requests = wp.read_requests(cap, plan)
    one_dnn, cpu_fp32, cpu_qat, cpu_seconds = cpu_reference(cap, plan, requests)
    before = snapshot(gpu)
    begin = monotonic()
    with deployment_arithmetic(gpu) as numeric:
        require_cuda_pointwise(numeric["device"])
        gpu_requests = place_requests(requests, numeric["device"])
        fp32, _ = wp._load(cap, plan, "fp32", None)
        cuda_fp32 = run(Runtime(device=numeric["device"], full=fp32), gpu_requests)
        model, _ = wp._load(cap, plan, ARM, None, cuda_pointwise=True, cuda_variant=cuda_variant)
        runtime = Runtime(device=numeric["device"], full=model)
        layer = model.get_submodule(LAYER)
        captured = []
        original = layer_input_hook(layer, captured)
        try:
            events = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=events) as observer:
                cuda_qat = run(runtime, gpu_requests, layer if cuda_variant == "optimized" else None)
        finally:
            layer.forward = original
        counts = Counter(e.name for e in observer.events() if str(e.device_type).endswith("CUDA"))
        integer_events = [e for e in observer.events() if e.name == "aten::_int_mm"]
        linked = Counter(kernel.name for event in integer_events for kernel in event.kernels)
        integer_kernels = {name: n for name, n in linked.items()
                           if "gemm" in name.lower() and any(marker in name.lower()
                               for marker in ("int8", "i8i8", "_s8", "i16832", "s16832"))}
        operations = len(integer_events)
        with torch.no_grad():
            layer_rows = layer_check(layer, one_dnn, [("frozen_gpu_layer", x) for x in captured]
                                     + [("boundary", x) for x in boundary_inputs(one_dnn)])
    after = snapshot(gpu)
    qat = compare(cpu_qat, cuda_qat)
    dense = compare(cpu_fp32, cuda_fp32)
    exact_qat = hashes(cpu_qat) == wp._expected(plan, ARM)
    exact_fp32 = hashes(cpu_fp32) == wp._expected(plan, "fp32")
    exact_layer = all(row["input_mismatch"] == row["accumulator_mismatch"] == row["output_mismatch"] == 0
                      for row in layer_rows) and len(captured) == 5
    passed = (exact_qat and exact_fp32 and exact_layer and operations == sum(integer_kernels.values()) == 5
              and all(row["tolerance_violations"] == row["argmax_changed"] == 0
                      for result in (qat, dense) for row in result.values()))
    return dict(schema=wp.CUDA_POINTWISE_PROOF, status="passed" if passed else "failed", tested_commit=code["commit"],
                variant=cuda_variant,
                source_hash=code["source_hash"], plan_sha256=wp.QAT_PLAN, uuid=gpu, torch=numeric["torch"],
                cuda=numeric["cuda"], driver=numeric["driver"], cudnn=numeric["cudnn"],
                observations_sha256=plan["resident_inputs"]["sha256"],
                qat_weight_sha256=plan["packages"][ARM]["weights"]["sha256"],
                fp32_weight_sha256=plan["packages"]["fp32"]["weights"]["sha256"],
                cpu_qat_archived_exact=exact_qat, cpu_fp32_archived_exact=exact_fp32,
                boundary_exact=exact_layer, layer_rows=layer_rows, native_cuda_int_mm_calls=operations,
                integer_cuda_kernel_calls=sum(integer_kernels.values()), integer_cuda_kernels=integer_kernels,
                cuda_kernels_linked_to_int_mm=linked,
                all_gemm_kernel_names={name: n for name, n in counts.items() if "gemm" in name.lower()},
                qat_cpu_gpu=qat, fp32_cpu_gpu=dense, qat_vs_fp32_cuda=compare(cuda_fp32, cuda_qat),
                original_guards=plan["guards"], guards_inherited_by_all_pixel_decision_identity=passed,
                cpu_reference_seconds=cpu_seconds, gpu_review_seconds=monotonic()-begin,
                gpu_before=before, gpu_after=after, raw_label_reads=0, query_reads=0, calibration_updates=0,
                optimizer_updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--variant", choices=tuple(wp.CUDA_POINTWISE_VARIANTS), default="reference")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    code = code_snapshot()
    if not training_container_kind() or code["dirty"] or code["commit"] != args.expected_commit:
        raise ValueError("Clean expected LXC checkout required")
    out = external_directory(args.out)
    if out.exists():
        raise FileExistsError(out)
    cap = args.inputs.resolve(strict=True)
    if out == cap or out.is_relative_to(cap):
        raise ValueError("Review output must be outside the frozen capsule")
    _, plan = wp.read_source(cap / "source-plan.json", wp.QAT_PLAN)
    proof = qualifier(cap, plan, args.gpu, code, cuda_variant=args.variant)
    require_frozen_code(code)
    write_json(out, proof)
    return 0 if proof["status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
