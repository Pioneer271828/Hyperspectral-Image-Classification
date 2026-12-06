"""Unit and integration tests for opt-in 16-aligned physical compaction (width=112) x CUDA INT8."""

from copy import deepcopy
import os
from unittest.mock import patch

import pytest
import torch

from compression.g4_compact_precision import (
    ARMS, CUDA_ALIGN, HEADS, LAYER, CompactCudaInt8PointConv, CudaPointwiseExecutionError,
    CudaPointwiseUnavailable, NoIntegerBackend, OneDNNPointConv,
    complete_scan, dispatch, evidence_scope, geometry, integer_model, qualify,
)
from compression.g4_compact_recovery import (
    ALIGN16_REMOVED, REMOVED, SEEDS, UPDATES,
    compact_initial, dense_initial, fixture, gradient_equivalence, recover_factorial, resolve_removed,
)
from compression.int8_cuda_pointwise import CudaInt8PointConv
from inference.wp11_frozen_deployment import deployment_arithmetic
from research_runtime import digest
from scripts.run_wp10_compact_factorial import (
    compare_device, counterexample, cuda_negative_cases, hash_heads, interactions, negative_cases, payload_size,
)


@pytest.fixture(scope="module")
def align16_roles():
    return fixture()


@pytest.fixture(scope="module")
def align16_recovered_seed64(tmp_path_factory, align16_roles):
    out = tmp_path_factory.mktemp("wp10_align16_seed64")
    models, calibration, data = recover_factorial(SEEDS[0], align16_roles, out, removed=ALIGN16_REMOVED)
    return models, calibration, data


def test_resolve_removed_profiles_and_validation():
    assert resolve_removed() == REMOVED == (2, 95, 126)
    assert resolve_removed(profile="default") == REMOVED
    assert resolve_removed(profile="align16") == ALIGN16_REMOVED
    assert len(ALIGN16_REMOVED) == 16 and (128 - len(ALIGN16_REMOVED)) == 112
    assert 112 % CUDA_ALIGN == 0
    assert resolve_removed("0, 1, 2, 3") == (0, 1, 2, 3)

    with pytest.raises(ValueError, match="not both"):
        resolve_removed(removed=(0, 1), profile="align16")
    with pytest.raises(ValueError, match="Unknown compaction profile"):
        resolve_removed(profile="align32")
    for bad in ("", "a,b", (), (1, 1), (-1, 2), (0, 128), tuple(range(128))):
        with pytest.raises(ValueError):
            resolve_removed(removed=bad)


def test_align16_width112_geometry_and_gradient_equivalence(align16_roles):
    dense = dense_initial(SEEDS[0])
    compact_125, _, _ = compact_initial(dense, REMOVED)
    compact_112, retained, axes = compact_initial(dense, ALIGN16_REMOVED)

    assert len(retained) == 112
    assert geometry(compact_112, ARMS[1], ALIGN16_REMOVED) == 112
    assert geometry(compact_112, ARMS[3], ALIGN16_REMOVED) == 112
    params_dense = sum(p.numel() for p in dense.parameters())
    params_125 = sum(p.numel() for p in compact_125.parameters())
    params_112 = sum(p.numel() for p in compact_112.parameters())
    assert params_112 < params_125 < params_dense

    eq = gradient_equivalence(dense, compact_112, retained, axes,
                              align16_roles["controlled-training"][0], removed=ALIGN16_REMOVED)
    assert max(eq["max_abs_probability"].values()) < 1e-5
    assert eq["max_abs_retained_gradient"] < 1e-4


def test_non_align16_widths_still_fail_closed_on_cuda(align16_roles, align16_recovered_seed64):
    dense = dense_initial(SEEDS[0])
    for n_drop in (3, 7, 8, 15):  # widths 125, 121, 120, 113 -> none divisible by 16
        dropped = tuple(range(n_drop))
        compact, _, _ = compact_initial(dense, dropped)
        train = align16_roles["controlled-training"]
        from compression.g4_compact_precision import calibrate, calibration_plan
        plan = calibration_plan(compact, ARMS[3], dropped, train)
        cal = calibrate(compact, ARMS[3], dropped, train, plan, expected_sha256=digest(plan))
        with pytest.raises(NoIntegerBackend, match="cuda_physical_output_width_unqualified"):
            integer_model(cal, ARMS[3], dropped, torch.device("cuda"))

    # Align16 (width=112) when CUDA backend is unavailable maps cleanly to integer_backend_unavailable
    models, _, _ = align16_recovered_seed64
    with patch("compression.g4_compact_precision.require_cuda_pointwise",
               side_effect=CudaPointwiseUnavailable("unavailable")):
        with pytest.raises(NoIntegerBackend, match="integer_backend_unavailable"):
            integer_model(models["compact-int8"], ARMS[3], ALIGN16_REMOVED, torch.device("cuda"))


def test_align16_cpu_factorial_and_negative_cases(align16_roles, align16_recovered_seed64):
    models, calibration, data = align16_recovered_seed64
    assert data["compact_width"] == 112
    assert data["removed"] == list(ALIGN16_REMOVED)
    assert data["budget"] == UPDATES

    b_dfp32 = payload_size(models["dense-fp32"], ARMS[0])
    b_cfp32 = payload_size(models["compact-fp32"], ARMS[1])
    b_di8 = payload_size(models["dense-int8"], ARMS[2])
    b_ci8 = payload_size(models["compact-int8"], ARMS[3])
    assert b_ci8 < b_di8 < b_dfp32
    assert b_ci8 < b_cfp32 < b_dfp32

    with deployment_arithmetic(None) as numeric:
        cpu, runtime = compare_device(models, calibration, align16_roles, numeric, removed=ALIGN16_REMOVED)
        neg = negative_cases(models, calibration, align16_roles, runtime, removed=ALIGN16_REMOVED)

    for arm in ARMS:
        row = cpu[arm.name]
        assert len(row["repeated"]) == 5
        if arm.low_bit:
            assert row["candidate_profile"]["integer_dispatches"]["onednn::qconv2d_pointwise"] == 3
            assert row["candidate_profile"]["integer_dispatches"]["aten::_int_mm"] == 0
        else:
            assert row["route"] == "fp32"
            assert sum(row["profile"]["integer_dispatches"].values()) == 0
    assert type(integer_model(models["compact-int8"], ARMS[3], ALIGN16_REMOVED, torch.device("cpu")).get_submodule(LAYER)) is OneDNNPointConv
    assert neg["runtime_fault"]["reason"] == "integer_runtime_fault"
    assert neg["runtime_fault"]["exact_matching_fp32"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for align16 CUDA INT8 test")
def test_align16_cuda_int8_dispatches_real_int_mm_cutlass_and_guards_faults(align16_roles, align16_recovered_seed64):
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not (gpu_uuid.startswith("GPU-") and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"):
        pytest.skip("Explicit physical GPU UUID and CUBLAS_WORKSPACE_CONFIG=:4096:8 required for deterministic CUDA")
    models, calibration, _ = align16_recovered_seed64
    device = torch.device("cuda:0")
    if not (torch.cuda.get_device_capability(device) == (8, 9) and str(torch.__version__) == "2.7.1+cu128"):
        pytest.skip("Qualified Ada RTX 4090 + PyTorch 2.7.1+cu128 required")

    with deployment_arithmetic(gpu_uuid) as arithmetic:
        cuda, cuda_runtime = compare_device(models, calibration, align16_roles, arithmetic, removed=ALIGN16_REMOVED)
        cuda_neg = cuda_negative_cases(align16_roles, cuda_runtime)

    # Both dense-int8 (128) and compact-int8 (112) must genuinely dispatch CUDA aten::_int_mm = 3
    for arm_name, expected_cls, expected_width in (
        ("dense-int8", CudaInt8PointConv, 128),
        ("compact-int8", CompactCudaInt8PointConv, 112),
    ):
        row = cuda[arm_name]
        assert row["backend_reason"] is None
        assert row["candidate_profile"]["integer_dispatches"]["aten::_int_mm"] == 3
        assert row["candidate_profile"]["integer_dispatches"]["onednn::qconv2d_pointwise"] == 0
        kernels = row["candidate_profile"]["gemm_cuda_kernel_names"]
        assert any(("s8" in k.lower() or "int8" in k.lower() or "gemm" in k.lower()) for k in kernels), kernels
        lowered = cuda_runtime[arm_name]["device_model"].get_submodule(LAYER)
        assert type(lowered) is expected_cls
        assert tuple(lowered.integer_weight.shape) == (expected_width, 64)

    # All 4 factorial arms have real CUDA candidate metrics -> interaction DiD is defined
    cand_did = interactions(cuda, "candidate_report_metrics")
    eff_did = interactions(cuda, "report_metrics")
    assert set(cand_did) == set(HEADS)
    assert set(eff_did) == set(HEADS)

    # CUDA negative cases: foreign/expired/wrong_pin/three_head_protection + mid-scan fault -> exact FP32 replay
    assert cuda_neg is not None
    assert cuda_neg["qualification_rejections"] == {
        "foreign": "foreign_or_expired_proof",
        "expired": "foreign_or_expired_proof",
        "wrong_pin": "foreign_or_expired_proof",
        "failed_small_class": "three_head_protection",
    }
    assert cuda_neg["runtime_fault"]["reason"] == "integer_runtime_fault"
    assert cuda_neg["runtime_fault"]["integer_tiles_attempted"] == 2
    assert cuda_neg["runtime_fault"]["exact_matching_fp32"] is True

    # Nonfinite input to CompactCudaInt8PointConv raises CudaPointwiseExecutionError
    compact_layer = cuda_runtime["compact-int8"]["device_model"].get_submodule(LAYER)
    bad_x = torch.zeros(1, 64, 4, 4, device=device, dtype=torch.float32)
    bad_x[0, 0, 0, 0] = float("nan")
    with pytest.raises(CudaPointwiseExecutionError):
        compact_layer(bad_x)
