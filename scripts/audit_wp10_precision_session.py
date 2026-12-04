"""Audit real CUDA kernels, layer outputs and whole-scan precision fallback."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from pathlib import Path
import sys
from unittest.mock import patch

from run_wp10_fixed_session import CONTRACT, ROOT, QualifiedProducer, publish_scan, read_json, verify_checkout


def tensors(value, torch):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item, torch)
    elif isinstance(value, dict):
        for name in sorted(value):
            yield from tensors(value[name], torch)


def observe_layers(producer, root, arm):
    captured = defaultdict(list)
    torch = producer.torch
    load = producer.deployment._load

    def observe_forward(name, forward):
        def receive(*args, **kwargs):
            result = forward(*args, **kwargs)
            for tensor in tensors(result, torch):
                captured[name].append(tensor.detach().cpu().clone())
            return result
        return receive

    def instrument(*args, **kwargs):
        model, package = load(*args, **kwargs)
        for name, module in model.named_modules():
            if name and not list(module.children()):
                # Match the original qualifier's diagnostic forward wrapper.
                # The production Runtime continues to reject registered hooks.
                module.forward = observe_forward(name, module.forward)
        return model, package

    with patch.object(producer.deployment, "_load", side_effect=instrument):
        row = publish_scan(producer, arm, root, 0)
    assert row["selected"] == arm and captured
    return captured


def layers(left, right, *, torch, pair):
    output = []
    for name in sorted(set(left) | set(right)):
        a, b = left.get(name, []), right.get(name, [])
        aligned = len(a) == len(b) and all(x.shape == y.shape for x, y in zip(a, b))
        same_dtype = aligned and all(x.dtype == y.dtype for x, y in zip(a, b))
        exact = same_dtype and all(torch.equal(x, y) for x, y in zip(a, b))
        maximum = max((float((x.double()-y.double()).abs().max()) for x, y in zip(a, b) if x.numel()),
                      default=0.0) if aligned else None
        output.append(dict(pair=pair, layer=name, left_tensor_events=len(a), right_tensor_events=len(b),
                           shapes_aligned=aligned, same_dtype=same_dtype, elementwise_exact=exact,
                           max_abs_delta=maximum))
    return output


def profile_scan(producer, root, arm):
    torch = producer.torch
    profile = torch.profiler
    with profile.profile(activities=(profile.ProfilerActivity.CPU, profile.ProfilerActivity.CUDA)) as capture:
        row = publish_scan(producer, arm, root, 0)
    ops = [e for e in capture.events() if e.name == "aten::_int_mm"]
    kernels = Counter(kernel.name for event in ops for kernel in event.kernels)
    actual = {name: n for name, n in kernels.items() if "gemm" in name.lower() and
              any(token in name.lower() for token in ("int8", "_s8", "i8i8", "i16832", "s16832"))}
    assert len(ops) == sum(actual.values()) == (0 if arm == "budget-fp32" else 5)
    assert row["selected"] == arm
    return dict(arm=arm, native_int_mm_calls=len(ops), integer_cuda_kernels=actual,
                graph_builds=row["producer"]["counts"]["graph_builds"], endpoint_hashes=row["head_hashes"])


def fallback(producer, root):
    deployment = producer.deployment
    operator = deployment.CUDA_POINTWISE_VARIANTS["optimized"]
    apply = operator.accumulate
    attempts, finished = 0, 0

    def fail_second(self, pixels):
        nonlocal attempts, finished
        attempts += 1
        if attempts == 2:
            raise deployment.CudaPointwiseExecutionError("Controlled second integer-call fault")
        result = apply(self, pixels)
        finished += 1
        return result

    with patch.object(operator, "accumulate", fail_second):
        result = publish_scan(producer, "optimized", root, 0)
    r = result["producer"]
    assert (attempts, finished, result["selected"], r["reason"]) == (2, 1, "budget-fp32", "cuda_pointwise_execution_failed")
    assert r["recovered_attempt"]["full_calls"] > 0 and r["counts"]["full_calls"] == 5
    return dict(integer_attempts=attempts, successful_before_fault=finished, final_arm=result["selected"],
                final_counts=r["counts"], recovered_attempt=r["recovered_attempt"], reason=r["reason"],
                all_fp32_heads_exact=result["head_hashes"] == producer.anchors["budget-fp32"])


def reviewed_quality(path, rule):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != rule["prior_v5_counts"]:
        raise ValueError("Historical precision guards fingerprint differs")
    rows = [r for r in csv.DictReader(io.StringIO(raw.decode())) if r["arm"] in rule["arms"]]
    parts = defaultdict(dict)
    for r in rows:
        parts[r["arm"]][(r["head"], int(r["class_id"]))] = (int(r["support"]), int(r["correct"]))
    for arm in rule["arms"]:
        assert set(parts[arm]) == {(h, c) for h in ("fused", "graph", "cnn") for c in range(1, 10)}
        assert all(support == 5 for support, _ in parts[arm].values())
    assert len(rows) == 81 and parts["budget-fp32"] == parts["reference"] == parts["optimized"]
    return rows


def csv_out(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    for name in ("producer", "capsule", "proof-dir", "reference-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    verify_checkout(ROOT, args.expected_commit)
    rule = read_json(CONTRACT)
    producer = QualifiedProducer(args.producer.resolve(), args.capsule.resolve(), args.proof_dir.resolve(),
                                 args.reference_dir / "reference-hashes.json", rule)
    # Imported only after binding the unchanged executable and its own code.
    from research_runtime import write_json
    from transfer.shared_gpu_lease import physical_lease
    out = args.out.resolve()
    if not out.is_relative_to("/dev/shm") or any(out.is_relative_to(x) for x in (ROOT, producer.capsule, producer.source)):
        raise ValueError("Use a new LXC memory directory outside source and the original capsule")
    out.mkdir()
    profile, observations = {}, {}
    with physical_lease(rule["gpu"]):
        producer.require_physical_device()
        for arm in rule["arms"]:
            profile_dir, layer_dir = out / (arm + "-profile"), out / (arm + "-layers")
            profile_dir.mkdir()
            layer_dir.mkdir()
            profile[arm] = profile_scan(producer, profile_dir, arm)
            observations[arm] = observe_layers(producer, layer_dir, arm)
        fault = out / "fallback"
        fault.mkdir()
        fault_result = fallback(producer, fault)
    optimized = layers(observations["reference"], observations["optimized"],
                       torch=producer.torch, pair="reference_to_optimized")
    dense = layers(observations["budget-fp32"], observations["optimized"],
                   torch=producer.torch, pair="budget_fp32_to_optimized")
    assert all(any(r["layer"] == rule["quantized_layer"] for r in group) for group in (optimized, dense))
    csv_out(out / "layer-differences.csv", optimized + dense)
    per_class = reviewed_quality(args.reference_dir / "v5-guards.csv", rule)
    csv_out(out / "v5-protection.csv", per_class)
    write_json(out / "audit.json", dict(commit=args.expected_commit, producer=producer.code["commit"], device=rule["gpu"],
               profile=profile, fallback=fault_result, qat_layer_correspondences=len(optimized),
               qat_exact_correspondences=sum(r["elementwise_exact"] for r in optimized),
               qat_all_layer_outputs_exact=all(r["elementwise_exact"] for r in optimized),
               prior_full_pixel_head_identity=True,
               quality_source_sha256=rule["prior_v5_counts"], precision_proofs=rule["proofs"],
               independent_confirmation=False, label_reads=0, query_reads=0, optimizer_updates=0))
    producer.require_frozen_code(producer.code)
    verify_checkout(ROOT, args.expected_commit)


if __name__ == "__main__":
    main()
