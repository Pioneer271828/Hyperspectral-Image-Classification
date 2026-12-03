"""Unit and integration tests for controlled physical compaction x INT8 recovery."""

from copy import deepcopy
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from compression.g4_cnn_stage1 import FIRST, SECOND, _mapped_geometry
from compression.g4_compact_precision import (
    ARMS, HEADS, LAYER, SCHEMA, Arm, NoIntegerBackend, Tile,
    calibrate, calibration_plan, calibration_state, complete_scan,
    dispatch, evidence_scope, geometry, integer_model, protection, qualify, state_pin,
)
from compression.g4_compact_recovery import (
    FIT_ROLES, REMOVED, SEEDS, UPDATES, compact_initial, dense_initial, fixture, gradient_equivalence, recover_factorial,
)
from compression.int8 import CalibratedMatrix
from compression.int8_cuda_pointwise import (
    CudaInt8PointConv, CudaPointwiseExecutionError, CudaPointwiseUnavailable,
)
from compression.int8_model import _replace
from compression.int8_torchao_onednn import OneDNNExecutionError, OneDNNPointConv
from inference.wp11_frozen_deployment import deployment_arithmetic
from research_runtime import digest
from scripts.run_wp10_compact_factorial import (
    compare_device, counterexample, hash_heads, interactions, negative_cases, payload_size,
)


@pytest.fixture(scope="module")
def controlled_roles():
    return fixture()


@pytest.fixture(scope="module")
def recovered_seed64(tmp_path_factory, controlled_roles):
    out = tmp_path_factory.mktemp("wp10_compact_seed64")
    models, calibration, data = recover_factorial(SEEDS[0], controlled_roles, out)
    return models, calibration, data


def test_default_dense_initial_is_plain_fp32_and_fixture_roles_are_disjoint(controlled_roles):
    assert tuple(controlled_roles.keys()) == FIT_ROLES
    all_hashes = [tile.pin()[2] for tiles in controlled_roles.values() for tile in tiles]
    assert len(all_hashes) == 11 and len(set(all_hashes)) == 11
    train_counts = torch.bincount(torch.cat([t.labels for t in controlled_roles["controlled-training"]]), minlength=4)[1:]
    assert int(train_counts[2]) == 12  # Class 3 is protected as a small class (<= 25)

    dense = dense_initial(SEEDS[0])
    layer = dense.get_submodule(LAYER)
    assert type(layer) is torch.nn.Conv2d
    assert tuple(layer.weight.shape) == (128, 64, 1, 1)
    assert geometry(dense, ARMS[0], REMOVED) == 128

    compact, retained, axes = compact_initial(dense, REMOVED)
    assert len(retained) == 128 - len(REMOVED)
    assert geometry(compact, ARMS[1], REMOVED) == 125
    assert sum(p.numel() for p in compact.parameters()) < sum(p.numel() for p in dense.parameters())

    eq = gradient_equivalence(dense, compact, retained, axes, controlled_roles["controlled-training"][0])
    assert max(eq["max_abs_probability"].values()) < 1e-5
    assert eq["max_abs_retained_gradient"] < 1e-4


def test_geometry_rejects_invalid_arms_removed_channels_and_topology():
    dense = dense_initial(SEEDS[0])
    compact, _, _ = compact_initial(dense, REMOVED)
    dense_fp32, compact_fp32, dense_int8, compact_int8 = ARMS

    with pytest.raises(ValueError, match="registered controlled arm"):
        geometry(dense, Arm("unregistered", False, False), REMOVED)

    for bad_removed in ((), (2, 2, 3), (-1, 2, 3), (2, 128, 3), tuple(range(128))):
        with pytest.raises(ValueError, match="Unique stage-1 removed channels"):
            geometry(compact, compact_fp32, bad_removed)

    # Compact model cannot masquerade as dense and vice versa
    with pytest.raises(ValueError, match="branch dependency"):
        geometry(dense, compact_fp32, REMOVED)
    with pytest.raises(ValueError, match="branch dependency"):
        geometry(compact, dense_fp32, REMOVED)

    # Interaction or attention caching breaks controlled topology
    with_interaction = deepcopy(compact)
    with_interaction.backbone.interaction = torch.nn.Identity()
    with pytest.raises(ValueError, match="branch dependency"):
        geometry(with_interaction, compact_fp32, REMOVED)

    with_cache = deepcopy(compact)
    with_cache.backbone.adapter.cache_attention = True
    with pytest.raises(ValueError, match="branch dependency"):
        geometry(with_cache, compact_fp32, REMOVED)

    # FP32 arm cannot carry CalibratedMatrix
    calibrated_fp32 = deepcopy(dense)
    _replace(calibrated_fp32, LAYER, CalibratedMatrix(calibrated_fp32.get_submodule(LAYER), qat=True))
    with pytest.raises(ValueError, match="FP32 arm cannot carry calibration"):
        geometry(calibrated_fp32, dense_fp32, REMOVED)

    # Consumer shape mismatch
    bad_consumer = deepcopy(compact)
    _replace(bad_consumer, SECOND + ".point_conv", deepcopy(dense.get_submodule(SECOND + ".point_conv")))
    with pytest.raises(ValueError, match="channel axes"):
        geometry(bad_consumer, compact_fp32, REMOVED)

    assert geometry(dense, dense_int8, REMOVED) == 128
    assert geometry(compact, compact_int8, REMOVED) == 125


def test_calibration_isolation_and_scale_binding(controlled_roles):
    dense = dense_initial(SEEDS[0])
    compact, _, _ = compact_initial(dense, REMOVED)
    _, compact_fp32, dense_int8, compact_int8 = ARMS
    train = controlled_roles["controlled-training"]

    # FP32 arm or non-training roles or empty tiles cannot build calibration plan
    with pytest.raises(ValueError, match="training tiles"):
        calibration_plan(compact, compact_fp32, REMOVED, train)
    with pytest.raises(ValueError, match="training tiles"):
        calibration_plan(compact, compact_int8, REMOVED, ())
    for role in ("controlled-selection", "controlled-guard", "controlled-report"):
        with pytest.raises(ValueError, match="training tiles"):
            calibration_plan(compact, compact_int8, REMOVED, controlled_roles[role])

    plan = calibration_plan(compact, compact_int8, REMOVED, train)
    plan_sha = digest(plan)
    with pytest.raises(ValueError, match="Calibration scope"):
        calibrate(compact, compact_int8, REMOVED, train, plan, expected_sha256="0" * 64)

    calibrated = calibrate(compact, compact_int8, REMOVED, train, plan, expected_sha256=plan_sha)
    scales = calibration_state(calibrated, compact_int8, REMOVED, plan)
    assert len(scales) == 64

    # Same-width different removed channel list must be rejected by calibration_state
    same_width_other_removed = (0, 1, 2)
    with pytest.raises(ValueError, match="Frozen calibration does not match"):
        calibration_state(calibrated, compact_int8, same_width_other_removed, plan)

    # Foreign dense plan rejected on compact model
    dense_plan = calibration_plan(dense, dense_int8, REMOVED, train)
    with pytest.raises(ValueError, match="Frozen calibration does not match"):
        calibration_state(calibrated, compact_int8, REMOVED, dense_plan)

    # Tampered scale changes calibration_state digest
    tampered = deepcopy(calibrated)
    tampered.get_submodule(LAYER).output_quant.scale.add_(0.05)
    assert calibration_state(tampered, compact_int8, REMOVED, plan) != scales


def test_small_class_counterexample_and_guard_validation(controlled_roles, recovered_seed64):
    models, calibration, _ = recovered_seed64
    compact_int8 = ARMS[3]
    plan, scales = calibration[compact_int8.name]
    guards = counterexample()
    assert set(guards) == set(HEADS)
    for row in guards.values():
        assert row["oa_drop"] < 0
        assert row["failed_recall_classes"] == [3]
        assert row["new_small_class_errors"] == {"3": 1}
        assert row["passes_metric_guards"] is False

    # qualify rejects missing head or non-boolean passes_metric_guards
    with pytest.raises(ValueError, match="independent guard"):
        qualify("s" * 64, {"fused": {"passes_metric_guards": True}})
    with pytest.raises(ValueError, match="independent guard"):
        qualify("s" * 64, {h: {"passes_metric_guards": 1} for h in HEADS})

    # evidence_scope rejects empty or non-guard cohort
    with pytest.raises(ValueError, match="guard cohort"):
        evidence_scope(models["compact-int8"], models["compact-fp32"], compact_int8, REMOVED,
                       plan, scales, torch.device("cpu"), {"device": "cpu"}, ())
    with pytest.raises(ValueError, match="guard cohort"):
        evidence_scope(models["compact-int8"], models["compact-fp32"], compact_int8, REMOVED,
                       plan, scales, torch.device("cpu"), {"device": "cpu"}, controlled_roles["controlled-report"])

    # complete_scan rejects empty tiles
    with pytest.raises(ValueError, match="at least one tile"):
        complete_scan(models["compact-fp32"], ())


def test_integer_lowering_and_dispatch_fallback_contracts(controlled_roles, recovered_seed64):
    models, calibration, _ = recovered_seed64
    _, _, dense_int8, compact_int8 = ARMS
    guard = controlled_roles["controlled-guard"]
    report = controlled_roles["controlled-report"]

    # Rejects FP32 arm and training mode
    with pytest.raises(ValueError, match="frozen recovered low-bit master"):
        integer_model(models["compact-fp32"], ARMS[1], REMOVED, torch.device("cpu"))
    training_copy = deepcopy(models["compact-int8"]).train()
    with pytest.raises(ValueError, match="frozen recovered low-bit master"):
        integer_model(training_copy, compact_int8, REMOVED, torch.device("cpu"))

    # CPU lowering produces real OneDNNPointConv for both 128 and 125 widths
    cpu_dense = integer_model(models["dense-int8"], dense_int8, REMOVED, torch.device("cpu"))
    cpu_compact = integer_model(models["compact-int8"], compact_int8, REMOVED, torch.device("cpu"))
    assert type(cpu_dense.get_submodule(LAYER)) is OneDNNPointConv
    assert type(cpu_compact.get_submodule(LAYER)) is OneDNNPointConv

    # When oneDNN disabled, raises NoIntegerBackend
    with patch.object(torch.backends.mkldnn, "is_available", return_value=False):
        with pytest.raises(NoIntegerBackend, match="onednn_unavailable"):
            integer_model(models["compact-int8"], compact_int8, REMOVED, torch.device("cpu"))

    # CUDA compact width (125 != 128) cleanly reports unqualified physical width
    with pytest.raises(NoIntegerBackend, match="cuda_physical_output_width_unqualified"):
        integer_model(models["compact-int8"], compact_int8, REMOVED, torch.device("cuda"))

    # CUDA dense when backend unavailable cleanly maps to integer_backend_unavailable
    with patch("compression.g4_compact_precision.require_cuda_pointwise",
               side_effect=CudaPointwiseUnavailable("unavailable")):
        with pytest.raises(NoIntegerBackend, match="integer_backend_unavailable"):
            integer_model(models["dense-int8"], dense_int8, REMOVED, torch.device("cuda"))

    # Dispatch fallback matrix
    baseline = deepcopy(models["compact-fp32"]).eval()
    expected_hash = hash_heads(complete_scan(baseline, report))
    plan, scales = calibration[compact_int8.name]
    scope = evidence_scope(models["compact-int8"], models["compact-fp32"], compact_int8, REMOVED,
                           plan, scales, torch.device("cpu"), {"device": "cpu"}, guard)

    # primary is None -> integer_backend_unavailable
    out, route = dispatch(None, baseline, report, None, scope, expected_proof_sha256=None)
    assert route == "integer_backend_unavailable"
    assert hash_heads(out) == expected_hash

    # Malformed proof payloads must fail closed as foreign_or_expired_proof (never crash)
    for bad_proof in (
        None,
        "not-a-dict",
        {"schema": SCHEMA, "scope_sha256": scope, "guards": ["fused", "graph", "cnn"]},
        {"schema": SCHEMA, "scope_sha256": scope, "guards": {h: {"passes_metric_guards": 1} for h in HEADS}},
        {"schema": SCHEMA, "scope_sha256": scope, "guards": {h: {"passes_metric_guards": float("nan")} for h in HEADS}},
    ):
        out, route = dispatch(cpu_compact, baseline, report, bad_proof, scope, expected_proof_sha256="0" * 64)
        assert route == "foreign_or_expired_proof"
        assert hash_heads(out) == expected_hash

    # Failing protection proof -> three_head_protection
    failing = qualify(scope, counterexample())
    out, route = dispatch(cpu_compact, baseline, report, failing, scope, expected_proof_sha256=digest(failing))
    assert route == "three_head_protection"
    assert hash_heads(out) == expected_hash

    # Passing proof + mid-scan CudaPointwiseExecutionError / OneDNNExecutionError -> whole-scan FP32 replay
    passing = qualify(scope, {h: {"passes_metric_guards": True} for h in HEADS})
    passing_sha = digest(passing)
    out, route = dispatch(cpu_compact, baseline, report, passing, scope, expected_proof_sha256=passing_sha)
    assert route == "integer"

    for err_cls in (OneDNNExecutionError, CudaPointwiseExecutionError):
        layer = cpu_compact.get_submodule(LAYER)
        orig, seen = layer.integer_conv, []

        def flaky(codes, _orig=orig, _seen=seen, _err=err_cls):
            _seen.append(1)
            if len(_seen) == 2:
                raise _err("injected mid-scan fault")
            return _orig(codes)

        with patch.object(layer, "integer_conv", side_effect=flaky):
            out, route = dispatch(cpu_compact, baseline, report, passing, scope, expected_proof_sha256=passing_sha)
        assert route == "integer_runtime_fault"
        assert len(seen) == 2
        assert hash_heads(out) == expected_hash


def test_end_to_end_cpu_factorial_and_negative_cases(controlled_roles, recovered_seed64):
    models, calibration, data = recovered_seed64
    assert data["budget"] == UPDATES
    assert set(models) == {arm.name for arm in ARMS}
    for arm in ARMS:
        assert data["arms"][arm.name]["pointwise_updates"] == UPDATES
        assert payload_size(models[arm.name], arm) > 0
    assert payload_size(models["compact-fp32"], ARMS[1]) < payload_size(models["dense-fp32"], ARMS[0])

    with deployment_arithmetic(None) as numeric:
        cpu, runtime = compare_device(models, calibration, controlled_roles, numeric)
        neg = negative_cases(models, calibration, controlled_roles, runtime)

    for arm in ARMS:
        row = cpu[arm.name]
        assert len(row["repeated"]) == 5
        if arm.low_bit:
            assert row["candidate_profile"]["integer_dispatches"]["onednn::qconv2d_pointwise"] == 3
            assert row["candidate_profile"]["integer_dispatches"]["aten::_int_mm"] == 0
        else:
            assert row["route"] == "fp32"
            assert sum(row["profile"]["integer_dispatches"].values()) == 0

    cand_did = interactions(cpu, "candidate_report_metrics")
    eff_did = interactions(cpu, "report_metrics")
    assert set(cand_did) == set(HEADS)
    assert set(eff_did) == set(HEADS)
    assert neg["tampered_scale"] is True
    assert neg["runtime_fault"]["reason"] == "integer_runtime_fault"
    assert neg["runtime_fault"]["integer_tiles_attempted"] == 2
    assert neg["runtime_fault"]["exact_matching_fp32"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for GPU factorial test")
def test_end_to_end_cuda_factorial_compact_fallback_and_dense_lowering(controlled_roles, recovered_seed64):
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not (gpu_uuid.startswith("GPU-") and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"):
        pytest.skip("Explicit physical GPU UUID and CUBLAS_WORKSPACE_CONFIG=:4096:8 required for deterministic CUDA")
    models, calibration, _ = recovered_seed64
    device = torch.device("cuda:0")
    with deployment_arithmetic(gpu_uuid) as arithmetic:
        cuda, _ = compare_device(models, calibration, controlled_roles, arithmetic)

    # Compact INT8 has physical width 125 != 128 -> must fall back bitwise-identically to compact-fp32
    assert cuda["compact-int8"]["backend_reason"] == "cuda_physical_output_width_unqualified"
    assert cuda["compact-int8"]["route"] == "integer_backend_unavailable"
    assert cuda["compact-int8"]["report_metrics"]["probability_sha256"] == (
        cuda["compact-fp32"]["report_metrics"]["probability_sha256"]
    )
    assert interactions(cuda, "candidate_report_metrics") is None
    assert set(interactions(cuda, "report_metrics")) == set(HEADS)

    # Dense INT8 executes native CUDA aten::_int_mm on qualified Ada/PyTorch 2.7.1+cu128
    if torch.cuda.get_device_capability(device) == (8, 9) and str(torch.__version__) == "2.7.1+cu128":
        assert cuda["dense-int8"]["backend_reason"] is None
        assert cuda["dense-int8"]["candidate_profile"]["integer_dispatches"]["aten::_int_mm"] == 3
        assert cuda["dense-int8"]["candidate_profile"]["integer_dispatches"]["onednn::qconv2d_pointwise"] == 0
        dense_lowered = integer_model(models["dense-int8"], ARMS[2], REMOVED, device)
        assert type(dense_lowered.get_submodule(LAYER)) is CudaInt8PointConv
    else:
        assert cuda["dense-int8"]["backend_reason"] == "integer_backend_unavailable"
        assert cuda["dense-int8"]["route"] == "integer_backend_unavailable"
