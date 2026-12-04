"""Check actual native graphs, kernels and resident fault transactions outside timing."""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .audit_wp10_precision_session import csv_out, profile_scan, reviewed_quality
    from .run_wp10_fixed_session import CONTRACT, ROOT, QualifiedProducer, publish_scan, read_json, verify_checkout
    from .wp10_resident_precision import DOWNGRADES, FAULT, ResidentPrecision
else:
    from audit_wp10_precision_session import csv_out, profile_scan, reviewed_quality
    from run_wp10_fixed_session import CONTRACT, ROOT, QualifiedProducer, publish_scan, read_json, verify_checkout
    from wp10_resident_precision import DOWNGRADES, FAULT, ResidentPrecision


def completed_fp32(producer, runner, out, reason, kind, *, ordinal=0):
    scan = publish_scan(runner, runner.arm, out, ordinal)
    row = scan["producer"]
    assert scan["selected"] == "budget-fp32" and scan["head_hashes"] == producer.anchors["budget-fp32"]
    assert (row["reason"], row["fallback_kind"]) == (reason, kind)
    assert row["counts"]["full_calls"] == row["counts"]["graph_builds"] == 5
    return {key: row[key] for key in ("reason", "fallback_kind", "counts", "recovered_attempt", "abandoned_attempt",
                                     "quantized_paths", "resident")}


def rejected(runner, out, error_type, expected, *, ordinal=0, verify=None):
    existing = sorted(x.name for x in out.iterdir())
    try:
        publish_scan(runner, runner.arm, out, ordinal, verify=verify)
    except error_type as error:
        assert expected in str(error), str(error)
        assert sorted(x.name for x in out.iterdir()) == existing
        return dict(error=type(error).__name__, exact_no_publication=True)
    raise AssertionError("An invalid scan was published")


@contextmanager
def graph_hashes(producer):
    from model.learnable_superpixel_graph import LearnableSuperpixelGraph

    actual = LearnableSuperpixelGraph.build_graph
    records = []

    def observe(builder, *args, **kwargs):
        state = actual(builder, *args, **kwargs)
        records.append(dict(Q=producer.tensor_hash(state.Q), A0=producer.tensor_hash(state.A0)))
        return state

    with patch.object(LearnableSuperpixelGraph, "build_graph", observe):
        yield records


def graph_audit(producer, root):
    runner = ResidentPrecision(producer, "optimized")
    with graph_hashes(producer) as graphs:
        original = publish_scan(producer, "optimized", folder(root, "graph-original"), 0)
        resident_out = folder(root, "graph-resident")
        first = publish_scan(runner, "optimized", resident_out, 0)
        second = publish_scan(runner, "optimized", resident_out, 1)
    assert len(graphs) == 15 and graphs[:5] == graphs[5:10] == graphs[10:]
    assert original["head_hashes"] == first["head_hashes"] == second["head_hashes"]
    assert len(first["producer"]["resident"]["model_loads"]) == 1
    assert second["producer"]["resident"]["model_loads"] == [] and second["producer"]["resident"]["cache_hits"] == ["qat-first"]
    assert first["producer"]["resident"]["graph_identity_sha256"] == second["producer"]["resident"]["graph_identity_sha256"]
    return dict(actual_qa_per_tile=graphs[:5], compared_scans=3, all_qa_exact=True, reused_model_same_endpoints=True)


def frozen_graph_audit(producer, root, rebuilt_qa):
    """Verify bounded frozen graph replay, integer kernel preservation and tamper rejection."""
    d = producer.deployment
    torch = producer.torch
    arms = {}
    for arm in ("budget-fp32", "optimized"):
        runner = ResidentPrecision(producer, arm, graph_cache="bounded-frozen")
        out = folder(root, f"frozen-replay-{arm}")
        with graph_hashes(producer) as graphs:
            first = publish_scan(runner, arm, out, 0)
            second = publish_scan(runner, arm, out, 1)
        assert len(graphs) == 5
        if arm == "optimized":
            assert graphs == rebuilt_qa
        c0 = first["producer"]["resident"]["graph_cache"]
        c1 = second["producer"]["resident"]["graph_cache"]
        assert first["head_hashes"] == second["head_hashes"] == producer.anchors[arm]
        assert (first["producer"]["counts"]["graph_builds"], first["producer"]["counts"]["graph_reuses"]) == (5, 0)
        assert (second["producer"]["counts"]["graph_builds"], second["producer"]["counts"]["graph_reuses"]) == (0, 5)
        assert c0 is not None and c1 == c0 and c0["policy"] == "bounded-frozen"
        assert c0["tiles"] == c0["capacity"] == 5 and c0["tensor_bytes"] > 0
        assert len(first["producer"]["resident"]["model_loads"]) == 1
        assert second["producer"]["resident"]["model_loads"] == []
        assert second["producer"]["resident"]["cache_hits"] == [runner.request]
        arm_row = dict(
            build_counts=first["producer"]["counts"],
            reuse_counts=second["producer"]["counts"],
            graph_cache=c1,
            all_endpoints_exact=True,
        )
        if arm == "optimized":
            profiler = torch.profiler
            with profiler.profile(activities=(profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA)) as cap:
                third = publish_scan(runner, arm, out, 2)
            ops = [e for e in cap.events() if e.name == "aten::_int_mm"]
            kernels = Counter(k.name for e in ops for k in e.kernels)
            integer_kernels = {
                name: n for name, n in kernels.items()
                if "gemm" in name.lower() and any(t in name.lower() for t in ("int8", "_s8", "i8i8", "i16832", "s16832"))
            }
            assert len(ops) == sum(integer_kernels.values()) == 5
            assert (third["producer"]["counts"]["graph_builds"], third["producer"]["counts"]["graph_reuses"]) == (0, 5)
            assert third["head_hashes"] == producer.anchors[arm]
            arm_row["reuse_profile"] = dict(native_int_mm_calls=len(ops), integer_cuda_kernels=integer_kernels)
        arms[arm] = arm_row

    tamper = {}
    for target in ("cached_Q", "cached_A0", "cached_positions"):
        runner = ResidentPrecision(producer, "optimized", graph_cache="bounded-frozen")
        out = folder(root, f"frozen-tamper-{target}")
        publish_scan(runner, "optimized", out, 0)
        loaded = runner._loaded["qat-first"]
        first_key = next(iter(loaded.runtime.cache))
        state, _ = loaded.runtime.cache[first_key]
        with torch.inference_mode():
            if target == "cached_Q":
                state.Q.values().add_(1e-3)
            elif target == "cached_A0":
                state.A0.values().add_(1e-3)
            else:
                state.region_positions.add_(1e-3)
        tamper[target] = rejected(runner, out, ValueError, "Frozen graph cache identity or values changed", ordinal=1)
        assert not runner._loaded

    runner = ResidentPrecision(producer, "optimized", graph_cache="bounded-frozen")
    out = folder(root, "frozen-unregistered-write")
    publish_scan(runner, "optimized", out, 0)
    cache = runner._loaded["qat-first"].runtime.cache
    try:
        cache[("foreign", "tile")] = ("bad", "x")
    except ValueError as error:
        assert "unregistered write" in str(error)
        tamper["unregistered_cache_write"] = dict(error=type(error).__name__, exact_no_mutation=True)
    else:
        raise AssertionError("Frozen graph cache accepted an unregistered write")

    # Fault during a reused-graph scan must replay all five tiles on FP32 with rebuilt graphs and no graph_cache.
    runner = ResidentPrecision(producer, "optimized", graph_cache="bounded-frozen")
    out = folder(root, "frozen-reuse-fault")
    publish_scan(runner, "optimized", out, 0)
    operator = d.CUDA_POINTWISE_VARIANTS["optimized"]
    apply = operator.accumulate
    attempts, finished = 0, 0

    def fail_second(self, pixels):
        nonlocal attempts, finished
        attempts += 1
        if attempts == 2:
            raise d.CudaPointwiseExecutionError("controlled integer execution error during frozen replay")
        result = apply(self, pixels)
        finished += 1
        return result

    with patch.object(operator, "accumulate", fail_second):
        fallback = completed_fp32(producer, runner, out, FAULT, "runtime_fault", ordinal=1)
    assert (attempts, finished) == (2, 1) and fallback["recovered_attempt"]["full_calls"] == 2
    assert fallback["resident"]["graph_cache"] is None
    assert (fallback["counts"]["graph_builds"], fallback["counts"]["graph_reuses"]) == (5, 0)
    assert "qat-first" not in runner._loaded
    tamper["reuse_runtime_fault_fallback"] = fallback
    return dict(arms=arms, tamper_and_fault=tamper)


def fault_audit(producer, root, expected_commit):
    d = producer.deployment
    probes = {}
    runner = ResidentPrecision(producer, "optimized")
    unknown = folder(root, "missing-proof")
    with patch.object(runner, "proof", (str(unknown/"unguarded.json"), producer.proofs["optimized"][1])):
        probes["missing_proof"] = completed_fp32(producer, runner, unknown, DOWNGRADES[2], "qualification")
        assert [x["arm"] for x in probes["missing_proof"]["resident"]["model_loads"]] == ["fp32"]

    runner = ResidentPrecision(producer, "optimized")
    with patch.object(d, "require_cuda_pointwise", side_effect=d.CudaPointwiseUnavailable("controlled unavailable")):
        probes["missing_backend"] = completed_fp32(producer, runner, folder(root, "missing-backend"),
                                                   DOWNGRADES[1], "qualification")
    for arm in ("qat-both", "ternary"):
        probes[arm] = completed_fp32(producer, ResidentPrecision(producer, arm), folder(root, arm),
                                    DOWNGRADES[0], "qualification")

    runner = ResidentPrecision(producer, "optimized")
    preserved = runner._read_proof
    proofs = 0

    def lose_proof(*args, **kwargs):
        nonlocal proofs
        proofs += 1
        if proofs == 2:
            raise ValueError("controlled loss before publication")
        return preserved(*args, **kwargs)

    with patch.object(runner, "_read_proof", side_effect=lose_proof):
        probes["qualification_lost_after_scan"] = completed_fp32(producer, runner, folder(root, "late-proof"),
                                                                 DOWNGRADES[3], "qualification")
    assert proofs == 2 and probes["qualification_lost_after_scan"]["recovered_attempt"] is None
    assert probes["qualification_lost_after_scan"]["abandoned_attempt"]["full_calls"] == 5

    runner = ResidentPrecision(producer, "optimized")
    operator = d.CUDA_POINTWISE_VARIANTS["optimized"]
    apply = operator.accumulate
    attempts, finished = 0, 0

    def fail_second(self, pixels):
        nonlocal attempts, finished
        attempts += 1
        if attempts == 2:
            raise d.CudaPointwiseExecutionError("controlled integer execution error")
        result = apply(self, pixels)
        finished += 1
        return result

    out = folder(root, "integer-fault")
    with patch.object(operator, "accumulate", fail_second):
        probes["integer_fault"] = completed_fp32(producer, runner, out, FAULT, "runtime_fault")
    assert (attempts, finished) == (2, 1) and probes["integer_fault"]["recovered_attempt"]["full_calls"] == 2
    assert "qat-first" not in runner._loaded
    retry = publish_scan(runner, "optimized", out, 1)
    assert retry["selected"] == "optimized" and len(retry["producer"]["resident"]["model_loads"]) == 1

    for attribute in ("weights", "graph_configuration", "prepacked_weight"):
        runner = ResidentPrecision(producer, "optimized")
        out = folder(root, attribute)
        publish_scan(runner, "optimized", out, 0)
        loaded = runner._loaded["qat-first"]
        if attribute == "weights":
            # This intentionally bypasses the usual tensor version counter.
            next(loaded.runtime.full.parameters()).data.view(-1)[0].add_(1)
        elif attribute == "graph_configuration":
            loaded.runtime.full.backbone.learnable_graph.assignment_temperature *= 2
        else:
            loaded.pointwise.integer_weight.data.view(-1)[0].bitwise_xor_(1)
        assert loaded.runtime.version() == loaded.runtime.versions
        probes[attribute] = rejected(runner, out, ValueError, "Resident model or graph identity changed", ordinal=1)
        assert not runner._loaded

    runner = ResidentPrecision(producer, "optimized")
    authentic_path = d._local
    invalid = folder(root, "foreign-assets")/"foreign.pt"
    invalid.write_bytes(b"invalid test fixture")
    for filename in ("observations.pt", "qat-first.pt", "fp32.pt"):
        def local(root, name, pin):
            return {"path":str(invalid), "sha256":pin["sha256"]} if name == filename else authentic_path(root, name, pin)

        with patch.object(d, "_local", side_effect=local):
            probes[filename] = rejected(runner, folder(root, filename + "-declined"), ValueError, "Input file identity changed")
        assert not runner._loaded

    runner = ResidentPrecision(producer, "budget-fp32")
    out = folder(root, "full-fault")
    full = d.Runtime._full
    processed = 0

    def broken_full(self, *args, **kwargs):
        nonlocal processed
        if processed:
            raise RuntimeError("controlled FP32 transaction failure")
        output = full(self, *args, **kwargs)
        processed += 1
        return output

    with patch.object(d.Runtime, "_full", broken_full):
        probes["complete_request_failure"] = rejected(runner, out, d.RouteFailure, "Required full deployment path failed")
    assert processed == 1 and not runner._loaded

    out = folder(root, "changed-session")
    try:
        publish_scan(runner, "reference", out, 0)
    except ValueError as error:
        assert "Changing session configuration" in str(error) and not list(out.iterdir())
        probes["configuration_change"] = dict(error=type(error).__name__, exact_no_publication=True)
    else:
        raise AssertionError("A foreign precision mode was published")

    stages = 0

    def source_guard():
        nonlocal stages
        stages += 1
        verify_checkout(ROOT, expected_commit if stages == 1 else "0"*40)

    out = folder(root, "source-change")
    probes["source_changed_before_commit"] = rejected(runner, out, ValueError, "expected clean", verify=source_guard)
    assert stages == 2
    return probes


def folder(root, name):
    path = root / name
    path.mkdir()
    return path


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
    from research_runtime import write_json
    from transfer.shared_gpu_lease import physical_lease

    root = args.out.resolve()
    if not root.is_relative_to("/dev/shm") or any(root.is_relative_to(x) for x in (ROOT, producer.capsule, producer.source)):
        raise ValueError("Use a new LXC memory directory outside source and the original capsule")
    root.mkdir()
    with physical_lease(rule["gpu"]):
        producer.require_physical_device()
        graph = graph_audit(producer, root)
        frozen_replay = frozen_graph_audit(producer, root, graph["actual_qa_per_tile"])
        faults = fault_audit(producer, root, args.expected_commit)
        profile = {}
        for name, worker, arm in (("budget-fp32", producer, "budget-fp32"), ("reference", producer, "reference"),
                                  ("optimized-resident", ResidentPrecision(producer, "optimized"), "optimized")):
            profile[name] = profile_scan(worker, folder(root, name + "-profile"), arm)
    classes = reviewed_quality(args.reference_dir/"v5-guards.csv", rule)
    csv_out(root/"v5-protection.csv", classes)
    producer.require_frozen_code(producer.code)
    verify_checkout(ROOT, args.expected_commit)
    write_json(root/"resident-audit.json", dict(commit=args.expected_commit, producer=producer.code["commit"],
               device=rule["gpu"], graphs=graph, frozen_graph_replay=frozen_replay, faults=faults, profile=profile,
               protections=len(classes), independent_confirmation=False, optimizer_updates=0,
               calibration_updates=0, label_reads=0, query_reads=0))


if __name__ == "__main__":
    main()
