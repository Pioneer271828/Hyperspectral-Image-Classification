"""Unit and integration tests for bounded frozen graph replay and resident precision guards."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from model.graph_state import GraphState
from research_runtime import digest, tensor_hash
from scripts.benchmark_wp10_precision_session import GRAPH_PLAN, Session
from scripts.run_wp10_fixed_session import QualifiedProducer
from scripts.wp10_frozen_graph_cache import GRAPH_POLICIES, FrozenGraphs, run_with_frozen_graphs
from scripts.wp10_resident_precision import FP32, INT8, ResidentPrecision


def _make_graph_state(device="cpu", seed=0):
    gen = torch.Generator().manual_seed(100 + seed)
    q_idx = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 1]], dtype=torch.long)
    q_val = torch.ones(4, dtype=torch.float32)
    q = torch.sparse_coo_tensor(q_idx, q_val, (4, 2), device=device).coalesce()
    a_idx = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=torch.long)
    a_val = torch.tensor([0.7, 0.3, 0.4, 0.6], dtype=torch.float32)
    a0 = torch.sparse_coo_tensor(a_idx, a_val, (2, 2), device=device).coalesce()
    pos = torch.rand(2, 2, generator=gen).to(device)
    reg = {"smooth": torch.tensor(0.125 + seed * 0.01, device=device)}
    diag = {"token_count": 2, "tile_seed": seed}
    return GraphState(Q=q, A0=a0, region_positions=pos, image_shape=(2, 2), grid_shape=(1, 2),
                      regularizers=reg, diagnostics=diag)


@dataclass(frozen=True)
class _FakeRequest:
    identity: str


class _FakeRuntime:
    def __init__(self, *, model_id="model-a", device="cpu", cache=None):
        self.identity = {"full": model_id}
        self.device = torch.device(device)
        self.cache = {} if cache is None else cache


def _five_requests(prefix="tile"):
    return tuple(_FakeRequest(f"{prefix}-{i}") for i in range(5))


def _clock(_start):
    return 0.25


def _run_pair(runtime, scope, requests, *, second_counts=(0, 5), first_counts=(5, 0)):
    times = {"graph_cache_validate_ms": 0.0}
    built_states = {}

    def scan_first():
        for idx, req in enumerate(requests):
            key = (runtime.identity["full"], req.identity)
            state = _make_graph_state(device=runtime.device, seed=idx)
            runtime.cache[key] = (state, f"feat-{idx}")
            built_states[key] = state
        return {"counts": {"graph_builds": first_counts[0], "graph_reuses": first_counts[1]}, "ok": True}

    def scan_second():
        for req in requests:
            key = (runtime.identity["full"], req.identity)
            assert key in runtime.cache
        return {"counts": {"graph_builds": second_counts[0], "graph_reuses": second_counts[1]}, "ok": True}

    r1, meta1 = run_with_frozen_graphs(runtime, scope, requests, scan_first, tensor_hash, digest, _clock, times)
    r2, meta2 = run_with_frozen_graphs(runtime, scope, requests, scan_second, tensor_hash, digest, _clock, times)
    return (r1, meta1), (r2, meta2), times, built_states


def test_frozen_graph_cache_build_and_replay_roundtrip():
    runtime = _FakeRuntime()
    requests = _five_requests()
    (r1, meta1), (r2, meta2), times, _ = _run_pair(runtime, "scope-1", requests)

    assert r1["counts"] == {"graph_builds": 5, "graph_reuses": 0}
    assert r2["counts"] == {"graph_builds": 0, "graph_reuses": 5}
    assert meta1 == meta2
    assert meta1["policy"] == "bounded-frozen"
    assert meta1["scope_sha256"] == "scope-1"
    assert meta1["tiles"] == 5
    assert meta1["capacity"] == 5
    assert meta1["tensor_bytes"] > 0
    assert len(meta1["graph_sha256"]) == 64
    assert times["graph_cache_validate_ms"] > 0


@pytest.mark.parametrize("bad_requests", [
    tuple(_FakeRequest(f"t-{i}") for i in range(4)),
    tuple(_FakeRequest(f"t-{i}") for i in range(6)),
    (_FakeRequest("dup"), _FakeRequest("dup"), _FakeRequest("a"), _FakeRequest("b"), _FakeRequest("c")),
])
def test_frozen_graph_cache_requires_five_distinct_tiles(bad_requests):
    runtime = _FakeRuntime()
    with pytest.raises(ValueError, match="five distinct"):
        FrozenGraphs(runtime, "scope", bad_requests, tensor_hash, digest)


def test_frozen_graph_cache_blocks_unregistered_writes_and_mutations():
    runtime = _FakeRuntime()
    requests = _five_requests()
    cache = FrozenGraphs(runtime, "scope", requests, tensor_hash, digest)

    with pytest.raises(ValueError, match="unregistered write"):
        cache[("model-a", "foreign-tile")] = (_make_graph_state(), "f")

    valid_key = ("model-a", "tile-0")
    cache[valid_key] = (_make_graph_state(seed=0), "feat-0")
    with pytest.raises(ValueError, match="unregistered write"):
        cache[valid_key] = (_make_graph_state(seed=1), "feat-0")

    for mutation in (
        lambda: cache.update({("model-a", "tile-1"): (_make_graph_state(seed=1), "feat-1")}),
        lambda: cache.setdefault(("model-a", "tile-1"), (_make_graph_state(seed=1), "feat-1")),
        lambda: cache.pop(valid_key),
        lambda: cache.popitem(),
        lambda: cache.__delitem__(valid_key),
        lambda: cache.__ior__({("model-a", "tile-1"): (_make_graph_state(seed=1), "feat-1")}),
    ):
        with pytest.raises(ValueError, match="unregistered mutation"):
            mutation()


def test_frozen_graph_cache_rejects_prepopulated_unregistered_cache():
    runtime = _FakeRuntime(cache={("model-a", "tile-0"): ("stale", "x")})
    requests = _five_requests()
    times = {"graph_cache_validate_ms": 0.0}
    with pytest.raises(ValueError, match="Unregistered graph state"):
        run_with_frozen_graphs(runtime, "scope", requests, lambda: {}, tensor_hash, digest, _clock, times)


def test_frozen_graph_cache_detects_in_place_tensor_and_metadata_tampering():
    for tamper_kind in ("Q", "A0", "positions", "regularizer", "diagnostics"):
        runtime = _FakeRuntime()
        requests = _five_requests()
        _, _, _, built = _run_pair(runtime, "scope-1", requests)
        target_state = built[("model-a", "tile-2")]
        if tamper_kind == "Q":
            target_state.Q.values().add_(0.01)
        elif tamper_kind == "A0":
            target_state.A0.values().add_(0.01)
        elif tamper_kind == "positions":
            target_state.region_positions.add_(0.01)
        elif tamper_kind == "regularizer":
            target_state.regularizers["smooth"].add_(0.5)
        elif tamper_kind == "diagnostics":
            target_state.diagnostics["token_count"] = 999

        with pytest.raises(ValueError, match="identity or values changed"):
            runtime.cache.verify("scope-1")


def test_frozen_graph_cache_rejects_grad_and_uncoalesced_tensors():
    runtime = _FakeRuntime()
    requests = _five_requests()
    cache = FrozenGraphs(runtime, "scope", requests, tensor_hash, digest)
    for idx, req in enumerate(requests):
        state = _make_graph_state(seed=idx)
        if idx == 0:
            state.region_positions = state.region_positions.clone().requires_grad_(True)
        cache[(runtime.identity["full"], req.identity)] = (state, f"f-{idx}")
    with pytest.raises(ValueError, match="local and detached"):
        cache.snapshot()

    runtime2 = _FakeRuntime()
    cache2 = FrozenGraphs(runtime2, "scope", requests, tensor_hash, digest)
    for idx, req in enumerate(requests):
        state = _make_graph_state(seed=idx)
        if idx == 0:
            dup_idx = torch.tensor([[0, 0, 1, 2, 3], [0, 0, 0, 1, 1]], dtype=torch.long)
            dup_val = torch.tensor([0.5, 0.5, 1.0, 1.0, 1.0], dtype=torch.float32)
            state.Q = torch.sparse_coo_tensor(dup_idx, dup_val, (4, 2))
        cache2[(runtime2.identity["full"], req.identity)] = (state, f"f-{idx}")
    with pytest.raises(ValueError, match="coalesced"):
        cache2.snapshot()


def test_frozen_graph_cache_cross_scene_scope_and_request_isolation():
    runtime = _FakeRuntime()
    requests = _five_requests("scene-a")
    _run_pair(runtime, "scope-scene-a", requests)
    times = {"graph_cache_validate_ms": 0.0}

    # Different scope hash (e.g., different scene, weights, or arithmetic settings)
    with pytest.raises(ValueError, match="identity or values changed"):
        run_with_frozen_graphs(runtime, "scope-scene-b", requests, lambda: {}, tensor_hash, digest, _clock, times)

    # Reordered requests with same scope string
    reordered = tuple(reversed(requests))
    with pytest.raises(ValueError, match="request identities changed"):
        run_with_frozen_graphs(runtime, "scope-scene-a", reordered, lambda: {}, tensor_hash, digest, _clock, times)

    # Different requests (cross-scene tiles) even if caller accidentally reuses scope string
    other_requests = _five_requests("scene-b")
    with pytest.raises(ValueError, match="request identities changed"):
        run_with_frozen_graphs(runtime, "scope-scene-a", other_requests, lambda: {}, tensor_hash, digest, _clock, times)

    # Mutated runtime full identity
    runtime.identity = {"full": "model-b"}
    with pytest.raises(ValueError, match="request identities changed"):
        run_with_frozen_graphs(runtime, "scope-scene-a", requests, lambda: {}, tensor_hash, digest, _clock, times)


def test_frozen_graph_cache_clears_partial_state_on_failed_initial_build():
    runtime = _FakeRuntime()
    requests = _five_requests()
    times = {"graph_cache_validate_ms": 0.0}

    def broken_first_scan():
        runtime.cache[(runtime.identity["full"], requests[0].identity)] = (_make_graph_state(seed=0), "f-0")
        raise RuntimeError("mid-scan failure")

    with pytest.raises(RuntimeError, match="mid-scan failure"):
        run_with_frozen_graphs(runtime, "scope-1", requests, broken_first_scan, tensor_hash, digest, _clock, times)

    assert runtime.cache == {}
    assert type(runtime.cache) is dict

    # Mismatched counts on initial build must also clean up
    def bad_counts_scan():
        for idx, req in enumerate(requests):
            runtime.cache[(runtime.identity["full"], req.identity)] = (_make_graph_state(seed=idx), f"f-{idx}")
        return {"counts": {"graph_builds": 4, "graph_reuses": 1}}

    with pytest.raises(ValueError, match="agree across all five tiles"):
        run_with_frozen_graphs(runtime, "scope-1", requests, bad_counts_scan, tensor_hash, digest, _clock, times)
    assert runtime.cache == {}


def test_resident_precision_policy_validation_and_invalidation():
    fake_producer = SimpleNamespace(
        deployment=SimpleNamespace(),
        torch=torch,
        proofs={},
        rule={"gpu": "GPU-00000000-0000-0000-0000-000000000000"},
    )
    default_runner = ResidentPrecision(fake_producer, "budget-fp32")
    assert default_runner.graph_cache == "rebuild"
    assert default_runner.request == FP32

    opt_runner = ResidentPrecision(fake_producer, "optimized", graph_cache="bounded-frozen")
    assert opt_runner.graph_cache == "bounded-frozen"
    assert opt_runner.request == INT8
    opt_runner._loaded[INT8] = object()
    opt_runner.invalidate()
    assert opt_runner._loaded == {}

    with pytest.raises(ValueError, match="Unknown fixed precision arm"):
        ResidentPrecision(fake_producer, "unknown-arm")

    with pytest.raises(ValueError, match="explicit qualified resident arm"):
        ResidentPrecision(fake_producer, "budget-fp32", graph_cache="unbounded")

    for unqualified in ("qat-both", "ternary"):
        runner = ResidentPrecision(fake_producer, unqualified, graph_cache="rebuild")
        assert runner.request == unqualified
        with pytest.raises(ValueError, match="explicit qualified resident arm"):
            ResidentPrecision(fake_producer, unqualified, graph_cache="bounded-frozen")


def test_graph_replay_cost_plan_matches_supported_session_policies():
    plan = json.loads(Path(GRAPH_PLAN).read_text(encoding="utf-8"))
    assert plan["schema"] == "wp10_xuzhou_precision_residency_graph_cost_v1"
    for comparison in ("precision-residency", "graph-replay"):
        arms = plan[comparison]
        assert len(arms) == 4
        for spec in arms.values():
            assert spec["arm"] in ("budget-fp32", "optimized")
            assert spec["session_mode"] in ("per-scan", "resident")
            policy = spec.get("graph_cache", "rebuild")
            assert policy in GRAPH_POLICIES
            if policy == "bounded-frozen":
                assert spec["session_mode"] == "resident"


def test_qualified_producer_check_scan_enforces_frozen_graph_cache_contract(tmp_path: Path):
    preds = [(torch.tensor([[0.8, 0.2]]), torch.tensor([[0.7, 0.3]]), torch.tensor([[0.6, 0.4]]))]
    pred_path = tmp_path / "predictions.pt"
    torch.save(preds, pred_path)
    pred_sha = hashlib.sha256(pred_path.read_bytes()).hexdigest()
    heads = [dict(zip(("fused", "graph", "cnn"), map(tensor_hash, row), strict=True)) for row in preds]

    producer = object.__new__(QualifiedProducer)
    producer.torch = torch
    producer.tensor_hash = tensor_hash
    producer.deployment = SimpleNamespace(HEADS=("fused", "graph", "cnn"))
    producer.code = {"commit": "a" * 40}
    producer.rule = {
        "plan_sha256": "p" * 64,
        "weights": {"fp32": "w" * 64, "qat-first": "q" * 64},
        "gpu": "GPU-11111111-1111-1111-1111-111111111111",
    }
    producer.anchors = {"budget-fp32": heads, "optimized": heads}

    def write_receipt(counts, cache, *, fallback_kind=None):
        receipt = {
            "predictions_sha256": pred_sha,
            "executed": "fp32",
            "requested": "fp32",
            "reason": "requested_fp32",
            "tested_commit": "a" * 40,
            "source_plan_sha256": "p" * 64,
            "selected_weight_sha256": "w" * 64,
            "partition": "native",
            "arithmetic": {"physical_uuid": producer.rule["gpu"]},
            "counts": {
                "full_calls": 5, "light_calls": 0,
                "graph_builds": counts[0], "graph_reuses": counts[1],
            },
            "calibration_updates": 0, "optimizer_updates": 0,
            "query_reads": 0, "label_reads": 0,
            "fallback_kind": fallback_kind,
            "resident": {"graph_cache": cache},
        }
        (tmp_path / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")

    valid_cache = {
        "policy": "bounded-frozen", "scope_sha256": "s" * 64,
        "tiles": 5, "capacity": 5, "graph_sha256": "g" * 64, "tensor_bytes": 1024,
    }
    write_receipt((5, 0), valid_cache)
    assert producer.check_scan(tmp_path, "budget-fp32", "fp32", None, ())["selected"] == "budget-fp32"

    write_receipt((0, 5), valid_cache)
    assert producer.check_scan(tmp_path, "budget-fp32", "fp32", None, ())["selected"] == "budget-fp32"

    # Rebuild arm (cache=None) cannot report graph_reuses=5
    write_receipt((0, 5), None)
    with pytest.raises(ValueError, match="Unqualified or changed output"):
        producer.check_scan(tmp_path, "budget-fp32", "fp32", None, ())

    # Mixed counts (3, 2) rejected even with valid cache
    write_receipt((3, 2), valid_cache)
    with pytest.raises(ValueError, match="Unqualified or changed output"):
        producer.check_scan(tmp_path, "budget-fp32", "fp32", None, ())

    # Fallback must never carry a frozen graph cache receipt
    write_receipt((0, 5), valid_cache, fallback_kind="runtime_fault")
    with pytest.raises(ValueError, match="Invalid frozen graph cache receipt"):
        producer.check_scan(tmp_path, "budget-fp32", "fp32", None, ())

    # Invalid tile count or zero tensor bytes rejected
    write_receipt((0, 5), {**valid_cache, "tiles": 4})
    with pytest.raises(ValueError, match="Invalid frozen graph cache receipt"):
        producer.check_scan(tmp_path, "budget-fp32", "fp32", None, ())

    write_receipt((0, 5), {**valid_cache, "tensor_bytes": 0})
    with pytest.raises(ValueError, match="Invalid frozen graph cache receipt"):
        producer.check_scan(tmp_path, "budget-fp32", "fp32", None, ())


def test_benchmark_session_scan_enforces_graph_replay_and_hash_invariance(monkeypatch):
    class _FakeChild:
        def __init__(self):
            self.written = []
            self.stdin = SimpleNamespace(write=self.written.append)

    session = object.__new__(Session)
    session.arm = "budget-fp32"
    session.session_mode = "resident"
    session.graph_cache = "bounded-frozen"
    session.graph_hash = None
    session.child = _FakeChild()

    def make_event(seq, builds, reuses, graph_hash):
        return {
            "event": "scan", "seq": seq, "arm": "budget-fp32", "selected": "budget-fp32",
            "published_ms": 1.0, "staged_ms": 0.9, "verification_ms": 0.1,
            "transaction_admission_ms": 0.05, "precommit_source_ms": 0.05,
            "head_hashes": [],
            "producer": {
                "counts": {"graph_builds": builds, "graph_reuses": reuses},
                "resident": {"graph_cache": None if graph_hash is None else {"graph_sha256": graph_hash}},
                "label_reads": 0, "query_reads": 0, "optimizer_updates": 0, "calibration_updates": 0,
            },
        }

    events = iter([
        make_event(0, 5, 0, "h" * 64),
        make_event(1, 0, 5, "h" * 64),
        make_event(2, 0, 5, "x" * 64),
    ])
    monkeypatch.setattr("scripts.benchmark_wp10_precision_session.event", lambda _c, _n: next(events))

    session.scan(0)
    assert session.graph_hash == "h" * 64
    session.scan(1)
    with pytest.raises(ValueError, match="changed the frozen graph"):
        session.scan(2)

    # Rebuild arm must reject unexpected graph_cache
    session.graph_cache = "rebuild"
    monkeypatch.setattr("scripts.benchmark_wp10_precision_session.event",
                        lambda _c, _n: make_event(0, 5, 0, "h" * 64))
    with pytest.raises(ValueError, match="rebuild arm reported a graph cache"):
        session.scan(0)


def test_frozen_graph_cache_detects_inference_mode_tensor_tampering():
    runtime = _FakeRuntime()
    requests = _five_requests("inf")
    times = {"graph_cache_validate_ms": 0.0}
    built = {}

    def scan_first():
        with torch.inference_mode():
            for idx, req in enumerate(requests):
                key = (runtime.identity["full"], req.identity)
                state = _make_graph_state(device=runtime.device, seed=idx)
                runtime.cache[key] = (state, f"feat-{idx}")
                built[key] = state
        return {"counts": {"graph_builds": 5, "graph_reuses": 0}}

    run_with_frozen_graphs(runtime, "scope-inf", requests, scan_first, tensor_hash, digest, _clock, times)
    target = built[(runtime.identity["full"], requests[0].identity)]
    with torch.inference_mode():
        target.Q.values().add_(1e-3)
    with pytest.raises(ValueError, match="identity or values changed"):
        runtime.cache.verify("scope-inf", runtime=runtime, requests=requests)
