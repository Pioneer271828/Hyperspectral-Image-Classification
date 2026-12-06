"""Run the controlled native WP10 factorial and sealed CPU/CUDA deployment checks."""

import argparse
from copy import deepcopy
from hashlib import sha256
import io
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from compression.g4_compact_precision import (
    ARMS, CLASSES, HEADS, LAYER, RUNTIME_ERRORS, SCHEMA, CompactCudaInt8PointConv, CudaPointwiseExecutionError,
    NoIntegerBackend, OneDNNExecutionError,
    calibrate, calibration_state, complete_scan, dispatch, evidence_scope, geometry, integer_model, protection, qualify,
)
from compression.g4_compact_recovery import (
    ALIGN16_REMOVED, FIT_ROLES, REMOVED, SEEDS, UPDATES, fixture, recover_factorial, resolve_removed,
)
from compression.g4_cnn_stage1 import SECOND
from compression.int8_model import _replace
from inference.wp11_frozen_deployment import deployment_arithmetic
from research_runtime import code_snapshot, digest, external_directory, now, require_frozen_code, tensor_hash, write_json
from target_training import read_rows
from transfer.container_runtime import training_container_kind
from transfer.shared_gpu_lease import dispatch_lease


def require(condition, message):
    if not condition:
        raise ValueError(message)


def millis(start):
    return (perf_counter_ns() - start) / 1e6


def read_metrics(heads, tiles):
    combined = torch.cat([tile.labels for tile in tiles])
    metrics, probabilities = read_rows(heads, combined - 1, len(CLASSES))
    return dict(heads=metrics, probability_sha256={k: tensor_hash(v) for k, v in probabilities.items()})


def hash_heads(heads):
    data = io.BytesIO()
    torch.save(heads, data)
    return sha256(data.getbuffer()).hexdigest()


def payload_size(candidate, arm):
    model = candidate
    if arm.low_bit:
        model = deepcopy(candidate)
        _replace(model, LAYER, model.get_submodule(LAYER).convert())
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return stream.tell()


def profile(candidate, tiles, device, expected):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as profiler:
        complete_scan(candidate, tiles)
    events = profiler.events()
    dispatches = {event: sum(row.name == event for row in events)
                  for event in ("onednn::qconv2d_pointwise", "aten::_int_mm")}
    native = {row.name for row in events if row.device_type == torch.autograd.DeviceType.CUDA
              and any(token in row.name.lower() for token in ("gemm", "int8", "s8"))}
    require(sum(dispatches.values()) == (len(tiles) if expected else 0), "Physical integer dispatch count differs")
    return dict(integer_dispatches=dispatches, gemm_cuda_kernel_names=sorted(native),
                integer_layers=[LAYER] if expected else [])


def benchmark(invoke, device, pixels):
    samples = []
    for _ in range(5):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter_ns()
        output, route = invoke()
        scan_ms = millis(started)
        published = hash_heads(output)
        duration = millis(started)
        samples.append(dict(route=route, scan_ms=scan_ms, full_ms=duration, pixels_per_s=pixels * 1000 / duration,
                            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                            output_sha256=published))
    require(len({row["output_sha256"] for row in samples}) == 1, "Repeated complete output changed")
    return samples


def compare_device(models, calibration, roles, arithmetic, removed=REMOVED):
    removed = resolve_removed(removed)
    device = torch.device(arithmetic["device"])
    guard, report = (roles[k] for k in FIT_ROLES[2:])
    totals = torch.bincount(torch.cat([row.labels for row in roles[FIT_ROLES[0]]]), minlength=4)[1:].tolist()
    guard_truth = torch.cat([tile.labels for tile in guard])
    pixels = sum(tile.labels.numel() for tile in report)
    matrix, running = {}, {}
    for arm in ARMS:
        source = models[arm.name]
        started = perf_counter_ns()
        row = dict(requested=arm.name, serialized_model_bytes=payload_size(source, arm),
                   portable_state_only=True)
        if not arm.low_bit:
            geometry(source, arm, removed)
            fp32 = deepcopy(source).requires_grad_(False).to(device).eval()
            if device.type == "cuda":
                torch.cuda.synchronize()
            row["prepare_ms"] = millis(started)
            checked, independently = (complete_scan(fp32, tiles) for tiles in (guard, report))
            row.update(guard_metrics=read_metrics(checked, guard), report_metrics=read_metrics(independently, report),
                       route="fp32", profile=profile(fp32, report, device, expected=False),
                       repeated=benchmark(lambda: (complete_scan(fp32, report), "fp32"), device, pixels))
            running[arm.name] = dict(device_model=fp32, guard=checked, report=independently)
        else:
            match = ARMS[int(arm.compact)].name
            paired = running[match]
            plan, scales = calibration[arm.name]
            scope = evidence_scope(source, models[match], arm, removed, plan, scales, device, arithmetic, guard)
            candidate = None
            backend_reason = None
            try:
                candidate = integer_model(source, arm, removed, device)
            except NoIntegerBackend as error:
                backend_reason = str(error)
            if device.type == "cuda":
                torch.cuda.synchronize()
            row["prepare_ms"] = millis(started)
            proof = None
            if candidate is not None:
                try:
                    guarded = complete_scan(candidate, guard)
                    proposed = complete_scan(candidate, report)
                except RUNTIME_ERRORS:
                    candidate = None
                    backend_reason = "integer_execution_during_controlled_qualification"
                else:
                    proof = qualify(scope, protection(paired["guard"], guarded, guard_truth, totals))
                    row.update(candidate_guard_metrics=read_metrics(guarded, guard),
                               candidate_report_metrics=read_metrics(proposed, report),
                               candidate_profile=profile(candidate, report, device, expected=True))
            proof_pin = None if proof is None else digest(proof)

            def invoke():
                live = evidence_scope(source, models[match], arm, removed, plan, scales, device, arithmetic, guard)
                return dispatch(candidate, paired["device_model"], report, proof, live, expected_proof_sha256=proof_pin)

            final, route = invoke()
            if route != "integer":
                require(all(torch.equal(left, right) for left, right in zip(final, paired["report"], strict=True)),
                        "Whole-scan fallback changed the matching physical FP32 endpoint")
            row.update(route=route, fallback=match, backend_reason=backend_reason, proof=proof, proof_sha256=proof_pin,
                       report_metrics=read_metrics(final, report), repeated=benchmark(invoke, device, pixels))
            running[arm.name] = dict(device_model=candidate, scope=scope, proof=proof, proof_sha256=proof_pin)
        matrix[arm.name] = row
    return matrix, running


def counterexample():
    truth = torch.tensor([1] * 40 + [2] * 40 + [3] * 2)
    old, new = truth.clone(), truth.clone()
    old[:5] = 2
    new[-1] = 1
    encode = torch.nn.functional.one_hot
    return protection((encode(old - 1, 3),) * 3, (encode(new - 1, 3),) * 3, truth, [100, 100, 12])


def expect_rejected(call, expected):
    try:
        call()
    except ValueError as error:
        require(expected in str(error), "Unexpected validation error")
        return str(error)
    raise ValueError("Invalid controlled combination was accepted")


def negative_cases(models, calibration, roles, runtime, removed=REMOVED):
    removed = resolve_removed(removed)
    dense, compact = ARMS[2:]
    report = roles[FIT_ROLES[-1]]
    compact_model = models[compact.name]
    plan, scales = calibration[compact.name]
    alien, _ = calibration[dense.name]
    floating = models["compact-fp32"]
    case = deepcopy(compact_model)
    case.backbone.interaction = torch.nn.Identity()
    dependency = expect_rejected(lambda: geometry(case, compact, removed), "branch dependency")
    case = deepcopy(compact_model)
    _replace(case, SECOND + ".point_conv", deepcopy(models["dense-fp32"].get_submodule(SECOND + ".point_conv")))
    shape = expect_rejected(lambda: geometry(case, compact, removed), "channel axes")
    scale = expect_rejected(lambda: calibration_state(compact_model, compact, removed, alien), "calibration")
    rejected_role = expect_rejected(
        lambda: calibrate(floating, compact, removed, report, plan, expected_sha256=digest(plan)), "training tiles")
    case = deepcopy(compact_model)
    case.get_submodule(LAYER).input_quant.scale.add_(.1)
    require(calibration_state(case, compact, removed, plan) != scales, "Tampered scale escaped detection")
    proposal = runtime[compact.name]
    candidate = proposal["device_model"]
    require(candidate is not None, "CPU negative cases require a real compact integer implementation")
    baseline = runtime["compact-fp32"]["device_model"]
    expected = hash_heads(complete_scan(baseline, report))
    scope, genuine = proposal["scope"], proposal["proof"]
    guards = counterexample()
    require(all(row["oa_drop"] < 0 and row["failed_recall_classes"] == [3]
                and row["new_small_class_errors"] == {"3": 1} for row in guards.values()),
            "Aggregate gain masked the small class in the counterexample")
    rejected = qualify(scope, guards)
    requested = dict(
        foreign=(runtime[dense.name]["proof"], scope, runtime[dense.name]["proof_sha256"], "foreign_or_expired_proof"),
        expired=(genuine, digest([scope, "different arithmetic"]), digest(genuine), "foreign_or_expired_proof"),
        wrong_pin=(genuine, scope, "0" * 64, "foreign_or_expired_proof"),
        failed_small_class=(rejected, scope, digest(rejected), "three_head_protection"),
    )
    for proof, live_scope, pin, reason in requested.values():
        actual, route = dispatch(candidate, baseline, report, proof, live_scope, expected_proof_sha256=pin)
        require(route == reason and hash_heads(actual) == expected, "Invalid precision did not replay the entire FP32 scan")
    guard = genuine["guards"]
    if not genuine["passed"]:
        reference = runtime["compact-fp32"]["guard"]
        guard = protection(reference, reference, torch.cat([row.labels for row in roles[FIT_ROLES[2]]]), [100, 100, 12])
    passing = qualify(scope, guard)
    layer = candidate.get_submodule(LAYER)
    original, calls = layer.integer_conv, []

    def broken(codes):
        calls.append(1)
        if len(calls) == 2:
            raise OneDNNExecutionError("Controlled fault on the second real compact integer tile")
        return original(codes)

    with patch.object(layer, "integer_conv", side_effect=broken):
        actual, route = dispatch(candidate, baseline, report, passing, scope, expected_proof_sha256=digest(passing))
    require(route == "integer_runtime_fault" and len(calls) == 2 and hash_heads(actual) == expected,
            "Partial compact integer work leaked into full FP32 replay")
    return dict(dependency=dependency, shape=shape, old_scale=scale, role=rejected_role, tampered_scale=True,
                qualification_rejections={name: item[-1] for name, item in requested.items()},
                counterexample=guards, runtime_fault=dict(reason=route, integer_tiles_attempted=len(calls),
                    fallback_tiles=len(report), exact_matching_fp32=True, isolated_fault_attestation=not genuine["passed"]))


def interactions(matrix, field):
    if not all(field in matrix[arm.name] or not arm.low_bit for arm in ARMS):
        return None
    results = {}
    for head in HEADS:
        metrics = [matrix[a.name][field if a.low_bit else "report_metrics"]["heads"][head] for a in ARMS]
        results[head] = {stat: 100 * (metrics[3][stat] - metrics[1][stat] - metrics[2][stat] + metrics[0][stat])
                         for stat in ("oa", "aa")}
    return results


def cuda_negative_cases(roles, cuda_runtime):
    """Verify three-head protection and mid-scan CUDA runtime fault replay on CompactCudaInt8PointConv."""
    dense, compact = ARMS[2:]
    proposal = cuda_runtime[compact.name]
    candidate = proposal["device_model"]
    if candidate is None:
        return None
    layer = candidate.get_submodule(LAYER)
    require(type(layer) is CompactCudaInt8PointConv, "Expected CompactCudaInt8PointConv for CUDA compact negative cases")
    report = roles[FIT_ROLES[-1]]
    baseline = cuda_runtime["compact-fp32"]["device_model"]
    expected = hash_heads(complete_scan(baseline, report))
    scope, genuine = proposal["scope"], proposal["proof"]
    guards = counterexample()
    rejected = qualify(scope, guards)
    requested = dict(
        foreign=(cuda_runtime[dense.name]["proof"], scope, cuda_runtime[dense.name]["proof_sha256"], "foreign_or_expired_proof"),
        expired=(genuine, digest([scope, "different arithmetic"]), digest(genuine), "foreign_or_expired_proof"),
        wrong_pin=(genuine, scope, "0" * 64, "foreign_or_expired_proof"),
        failed_small_class=(rejected, scope, digest(rejected), "three_head_protection"),
    )
    for proof, live_scope, pin, reason in requested.values():
        actual, route = dispatch(candidate, baseline, report, proof, live_scope, expected_proof_sha256=pin)
        require(route == reason and hash_heads(actual) == expected, "Invalid CUDA compact precision did not replay FP32")
    guard = genuine["guards"]
    if not genuine["passed"]:
        reference = cuda_runtime["compact-fp32"]["guard"]
        guard = protection(reference, reference, torch.cat([row.labels for row in roles[FIT_ROLES[2]]]), [100, 100, 12])
    passing = qualify(scope, guard)
    original, calls = layer.accumulate, []

    def broken(pixels):
        calls.append(1)
        if len(calls) == 2:
            raise CudaPointwiseExecutionError("Controlled CUDA fault on the second compact integer tile")
        return original(pixels)

    with patch.object(layer, "accumulate", side_effect=broken):
        actual, route = dispatch(candidate, baseline, report, passing, scope, expected_proof_sha256=digest(passing))
    require(route == "integer_runtime_fault" and len(calls) == 2 and hash_heads(actual) == expected,
            "Partial CUDA compact integer work leaked into full FP32 replay")
    return dict(
        qualification_rejections={name: item[-1] for name, item in requested.items()},
        runtime_fault=dict(reason=route, integer_tiles_attempted=len(calls), fallback_tiles=len(report),
                           exact_matching_fp32=True, isolated_fault_attestation=not genuine["passed"]),
    )


def run(args):
    code = code_snapshot()
    require(code["commit"] == args.expected_commit and not code["dirty"] and training_container_kind() == "lxc",
            "Expected clean synchronized checkout and authorized LXC")
    if args.gpu is not None:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == args.gpu, "Use the explicitly leased physical GPU")
    profile_name = "align16" if getattr(args, "align16_profile", False) else None
    removed_arg = getattr(args, "removed_channels", None)
    removed = resolve_removed(removed=removed_arg, profile=profile_name)
    out = external_directory(args.out)
    out.mkdir()
    started = now()
    roles = fixture()
    results, recovered = {}, {}
    with deployment_arithmetic(None) as numeric:
        for seed in SEEDS:
            target = out / str(seed)
            target.mkdir()
            models, calibration, data = recover_factorial(seed, roles, target, removed=removed)
            cpu, runtime = compare_device(models, calibration, roles, numeric, removed=removed)
            row = dict(recovery=data, cpu=cpu, cpu_candidate_did_pp=interactions(cpu, "candidate_report_metrics"),
                       cpu_effective_did_pp=interactions(cpu, "report_metrics"))
            if seed == SEEDS[0]:
                row["negative_cases"] = negative_cases(models, calibration, roles, runtime, removed=removed)
            recovered[seed] = (models, calibration)
            results[str(seed)] = row
            write_json(out / "cpu-progress.json", results)
    if args.gpu is not None:
        with dispatch_lease(args.gpu), deployment_arithmetic(args.gpu) as numeric:
            for seed in SEEDS:
                cuda, cuda_runtime = compare_device(*recovered[seed], roles, numeric, removed=removed)
                results[str(seed)].update(cuda=cuda, cuda_candidate_did_pp=interactions(cuda, "candidate_report_metrics"),
                                          cuda_effective_did_pp=interactions(cuda, "report_metrics"))
                if seed == SEEDS[0]:
                    cuda_neg = cuda_negative_cases(roles, cuda_runtime)
                    if cuda_neg is not None:
                        results[str(seed)]["cuda_negative_cases"] = cuda_neg
    require_frozen_code(code)
    write_json(out / "factorial.json", dict(schema=SCHEMA, evidence="controlled_native_only", started=started,
               finished=now(), commit=code["commit"], source_sha256=code["source_hash"], torch=str(torch.__version__),
               cuda_uuid=args.gpu, profile=profile_name or ("custom" if removed_arg else "default"),
               removed=list(removed), compact_width=128 - len(removed), update_budget=UPDATES, results=results,
               inputs={k: [item.pin() for item in tiles] for k, tiles in roles.items()},
               true_training_updates=0, query_reads=0, new_real_qualification=False, scene_release_admitted=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", help="Explicit leased GPU UUID for native CUDA evaluation")
    parser.add_argument("--align16-profile", action="store_true",
                        help="Opt-in 16-aligned compaction removing 16 stage-1 channels (width=112) for CUDA INT8")
    parser.add_argument("--removed-channels", help="Explicit comma-separated stage-1 channel indices to remove")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
