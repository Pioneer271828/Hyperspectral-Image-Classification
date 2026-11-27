"""Compare qualified CUDA pointwise QAT and the original frozen FP32 on one card."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from inference import wp10_precision_deployment as wp
from inference.native_deployment import Runtime
from inference.wp11_frozen_deployment import deployment_arithmetic, place_requests
from research_runtime import code_snapshot, external_directory, require_frozen_code, write_json
from scripts.qualify_wp10_cuda_pointwise import ARM, LAYER, hashes, layer_input_hook, run
from transfer.container_runtime import training_container_kind
from transfer.p4_runtime_device import snapshot


ARMS = ("fp32", ARM)


def duration_ms(start):
    return (perf_counter_ns() - start)/1e6


def summarize(samples):
    return dict(samples_ms=samples, p50_ms=float(torch.tensor(samples, dtype=torch.float64).quantile(.50)),
                p95_ms=float(torch.tensor(samples, dtype=torch.float64).quantile(.95)))


def interleave(repeats):
    for index in range(repeats):
        for arm in (ARMS if index % 2 == 0 else tuple(reversed(ARMS))):
            yield index, arm


def gpu_events(fn, items):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall = perf_counter_ns()
    start.record()
    for item in items:
        fn(item)
    end.record()
    end.synchronize()
    return dict(cuda_ms=start.elapsed_time(end), synchronized_wall_ms=duration_ms(wall))


def micro(runtimes, activations, gpu):
    fp32 = runtimes["fp32"].full.get_submodule(LAYER)
    qat = runtimes[ARM].full.get_submodule(LAYER)
    pairs = {
        "pointwise_including_quantize_and_dequantize": {"fp32": (fp32, activations), ARM: (qat, activations)},
        "gemm_with_same_centered_activation_and_weight_values": {},
    }
    pixels = [qat.centered_pixels(x) for x in activations]
    float_pixels = [x.float() for x in pixels]
    weight = qat.integer_weight.float().T
    pairs["gemm_with_same_centered_activation_and_weight_values"] = {
        "fp32": (lambda x: x @ weight, float_pixels), ARM: (qat.accumulate, pixels),
    }
    for fx, qx in zip(float_pixels, pixels, strict=True):
        if not torch.equal(fx @ weight, qat.accumulate(qx).float()):
            raise ValueError("The microbenchmark's shared-value FP32 control differs")
    result = {}
    for name, group in pairs.items():
        for _, arm in interleave(2):
            gpu_events(*group[arm])
        observed = {arm: [] for arm in ARMS}
        before = snapshot(gpu)
        for _, arm in interleave(24):
            observed[arm].append(gpu_events(*group[arm]))
        result[name] = dict(
            views={arm: {field: summarize([row[field] for row in observations])
                         for field in ("cuda_ms", "synchronized_wall_ms")}
                   for arm, observations in observed.items()}, before=before, after=snapshot(gpu))
    return result


def warm(cap, plan, gpu, code, proof):
    before = snapshot(gpu)
    with deployment_arithmetic(gpu) as numeric, torch.no_grad():
        wp.require_cuda_pointwise(numeric["device"])
        wp.read_cuda_pointwise_proof(proof, plan, numeric, code)
        requests = place_requests(wp.read_requests(cap, plan), numeric["device"])
        runtimes = {}
        for arm in ARMS:
            model, _ = wp._load(cap, plan, arm, None, cuda_pointwise=arm == ARM)
            runtimes[arm] = Runtime(device=numeric["device"], full=model)
        layer = runtimes[ARM].full.get_submodule(LAYER)
        activations = []
        original = layer_input_hook(layer, activations)
        try:
            proof_output = run(runtimes[ARM], requests)
        finally:
            layer.forward = original
        expected = {ARM: hashes(proof_output), "fp32": hashes(run(runtimes["fp32"], requests))}
        del proof_output
        for _, arm in interleave(3):
            run(runtimes[arm], requests)
        results = {arm: [] for arm in ARMS}
        for index, arm in interleave(12):
            device_before = snapshot(gpu)
            torch.cuda.synchronize()
            start = perf_counter_ns()
            output = run(runtimes[arm], requests)
            torch.cuda.synchronize()
            elapsed = duration_ms(start)
            device_after = snapshot(gpu)
            if hashes(output) != expected[arm]:
                raise ValueError("Warm route predictions changed")
            results[arm].append(dict(pair=index, ms=elapsed, before=device_before, after=device_after))
        layers = micro(runtimes, activations, gpu)
    return dict(before=before, after=snapshot(gpu), rows=results, layer=layers,
                hashes=expected, scopes={"warm": "five resident native tiles, graph rebuild, materialized CPU probabilities",
                    "pointwise": "five matching NCHW layer inputs; original FP32 point convolution versus CUDA QAT with affine conversion",
                    "gemm": "five matching integer activation/int8 weight values, converted before timing for FP32 GEMM"})


def cold(cap, gpu, code, proof, out, expected):
    commands = {}
    results = {arm: [] for arm in ARMS}
    for index, arm in interleave(3):
        destination = out / f"cold-{arm}-{index}"
        command = [sys.executable, "-B", "-m", "scripts.run_wp11_execution", "--expected-commit", code["commit"],
                   "deploy-precision", "--inputs", str(cap), "--input-sha256", wp.QAT_PLAN,
                   "--gpu", gpu, "--arm", arm, "--out", str(destination)]
        if arm == ARM:
            command.extend(["--cuda-int8-pointwise", *proof])
        commands[destination.name] = command
        before = snapshot(gpu)
        start = perf_counter_ns()
        with (out / f"{destination.name}.log").open("xb") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        ms = duration_ms(start)
        after = snapshot(gpu)
        receipt = json.loads((destination / "receipt.json").read_bytes())
        predictions = torch.load(destination / "predictions.pt", map_location="cpu", weights_only=True)
        if (receipt["precision"] != ("cuda_s8s8_s32" if arm == ARM else "fp32")
                or receipt["executed"] != arm or hashes(predictions) != expected[arm]):
            raise ValueError("Cold public command did not reproduce the measured arm")
        results[arm].append(dict(pair=index, ms=ms, before=before, after=after, receipt=receipt))
    return results, commands


def fallback(cap, code, proof, gpu, out, expected):
    arm = out / "injected-fallback"
    original = torch._int_mm
    attempted = 0

    def fail_after_one(*args, **kwargs):
        nonlocal attempted
        attempted += 1
        if attempted == 2:
            raise RuntimeError("Injected second CUDA integer operation failure")
        return original(*args, **kwargs)

    with patch("torch._int_mm", side_effect=fail_after_one):
        wp.execute(cap, wp.QAT_PLAN, arm, code, requested=ARM, gpu=gpu, cuda_pointwise_proof=proof)
    receipt = json.loads((arm / "receipt.json").read_bytes())
    observed = hashes(torch.load(arm / "predictions.pt", map_location="cpu", weights_only=True))
    if (attempted != 2 or receipt["executed"] != "fp32" or receipt["reason"] != "cuda_pointwise_execution_failed"
            or receipt["recovered_attempt"]["full_calls"] != 2 or observed != expected):
        raise ValueError("The partial CUDA INT8 execution did not replay the full FP32 control")
    return dict(attempted_integer_calls=attempted, completed_integer_calls_before_fault=1,
                fallback_fp32_hashes_equal=True, receipt=receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--proof", nargs=2, required=True, metavar=("JSON", "SHA256"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    code = code_snapshot()
    if not training_container_kind() or code["dirty"] or code["commit"] != args.expected_commit:
        raise ValueError("Clean expected LXC checkout required")
    out = external_directory(args.out)
    cap = args.inputs.resolve(strict=True)
    if out == cap or out.is_relative_to(cap):
        raise ValueError("Benchmark outputs must be outside the original capsule")
    out.mkdir()
    _, plan = wp.read_source(cap / "source-plan.json", wp.QAT_PLAN)
    start = perf_counter_ns()
    measured = warm(cap, plan, args.gpu, code, args.proof)
    warm_seconds = duration_ms(start)/1000
    start = perf_counter_ns()
    cold_rows, commands = cold(cap, args.gpu, code, args.proof, out, measured["hashes"])
    cold_seconds = duration_ms(start)/1000
    fallback_receipt = fallback(cap, code, args.proof, args.gpu, out, measured["hashes"]["fp32"])
    summary = {}
    for kind, rows in (("warm", measured["rows"]), ("cold", cold_rows)):
        summary[kind] = {}
        for arm, samples in rows.items():
            view = summarize([row["ms"] for row in samples])
            summary[kind][arm] = dict(view, pixels_per_second_at_p50=3920000/view["p50_ms"])
    require_frozen_code(code)
    write_json(out / "benchmark.json", dict(schema="wp10_cuda_pointwise_cost_v1", tested_commit=code["commit"],
               plan_sha256=wp.QAT_PLAN, proof_sha256=args.proof[1], gpu=args.gpu, pixels_per_scan=3920,
               warm=measured, cold=cold_rows, cold_commands=commands, fallback=fallback_receipt,
               cold_scope="clean process startup, input/package verification, transfer, full five-tile scan and saved output",
               summary=summary, warm_phase_seconds=warm_seconds, cold_phase_seconds=cold_seconds,
               optimizer_updates=0, calibration_updates=0, query_reads=0, label_reads=0))


if __name__ == "__main__":
    main()
