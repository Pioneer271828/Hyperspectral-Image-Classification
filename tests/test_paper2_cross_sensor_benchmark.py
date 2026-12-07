"""Unit and synthetic end-to-end tests for Paper 2 cross-sensor & cross-scene UDA suite."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from evaluation.paper2_cross_sensor_adaptation import (
    ALL_UDA_METHODS,
    build_wavelength_projection_matrix,
    coral_loss,
    mk_mmd_loss,
    remap_labels,
    resample_cube_gaussian_srf,
)
from scripts import run_paper2_cross_sensor_benchmark as runner


def _synthetic_pair(h: int = 16, w: int = 16, k: int = 32, num_classes: int = 4):
    rng = np.random.default_rng(7)
    src_c = torch.tensor(rng.random((k, h, w), dtype=np.float32))
    tgt_c = torch.tensor(rng.random((k, h, w), dtype=np.float32) * 1.2 + 0.1)
    src_g = np.array([(i % num_classes) + 1 for i in range(h * w)], dtype=np.int64)
    tgt_g = np.array([((i + 1) % num_classes) + 1 for i in range(h * w)], dtype=np.int64)
    return {
        "task": "LK_to_HH",
        "meta": runner.TASK_META["LK_to_HH"],
        "class_names": [f"c{i}" for i in range(num_classes)],
        "num_classes": num_classes,
        "src_aligned_chw": src_c,
        "src_labels_flat": src_g,
        "src_hw": (h, w),
        "tgt_aligned_chw": tgt_c,
        "tgt_labels_flat": tgt_g,
        "tgt_hw": (h, w),
    }


def test_wavelength_projection_and_gaussian_srf_resampling():
    wl_src = np.linspace(400.0, 1000.0, 270, dtype=np.float32)
    wl_dst = np.linspace(410.0, 990.0, 135, dtype=np.float32)
    cube = np.ones((8, 8, 270), dtype=np.float32) * 0.5
    res = resample_cube_gaussian_srf(cube, wl_src, wl_dst, fwhm_nm=10.0)
    assert res.shape == (8, 8, 135)
    np.testing.assert_allclose(res, 0.5, atol=1e-5)

    proj = build_wavelength_projection_matrix(wl_src, num_anchors=64)
    assert proj.shape == (64, 270)
    torch.testing.assert_close(proj.sum(dim=1), torch.ones(64), atol=1e-5, rtol=1e-5)


def test_label_remapping_and_alignment_losses():
    gt = np.array([[0, 1, 2], [4, 8, 9]], dtype=np.int64)
    mapped = remap_labels(gt, {2: 1, 8: 2, 4: 3})
    assert mapped.tolist() == [[0, 0, 1], [3, 2, 0]]

    a = torch.randn(16, 32)
    b = torch.randn(16, 32) + 0.5
    assert coral_loss(a, b) > 0.0 and torch.isfinite(coral_loss(a, b))
    assert mk_mmd_loss(a, b) >= 0.0 and torch.isfinite(mk_mmd_loss(a, b))


@pytest.mark.parametrize("method", ALL_UDA_METHODS)
def test_all_six_uda_methods_run_zero_target_labels(method):
    pair = _synthetic_pair()
    rec = runner.run_single_uda(
        method,
        pair,
        seed=64,
        device=torch.device("cpu"),
        patch_size=5,
        epochs=2,
        batch_size=16,
        src_per_class=20,
        tgt_unlabeled_count=40,
        infer_batch_size=64,
    )
    assert rec["target_labels_used_in_train"] == 0
    assert rec["target_labels_used_in_selection"] == 0
    assert 0.0 <= rec["target"]["oa"] <= 1.0
    assert 0.0 <= rec["target"]["macro_f1"] <= 1.0
    assert len(rec["target"]["per_class_recall"]) == 4


def test_aggregate_benchmark_writes_summary_and_csv(tmp_path):
    pair = _synthetic_pair()
    for m in ("Source-Only", "WSP-CGA"):
        for sd in (64, 512):
            rec = runner.run_single_uda(
                m, pair, seed=sd, device=torch.device("cpu"),
                patch_size=5, epochs=1, batch_size=16, src_per_class=20, tgt_unlabeled_count=40,
            )
            p = tmp_path / "runs" / "LK_to_HH" / m / f"seed_{sd}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rec), encoding="utf-8")
    summary = runner.aggregate_benchmark(
        tmp_path, tasks=("LK_to_HH",), methods=("Source-Only", "WSP-CGA"), seeds=(64, 512)
    )
    assert "WSP-CGA" in summary["method_macro_summary"]
    assert (tmp_path / "paper2_cross_sensor_summary.json").exists()
    assert (tmp_path / "paper2_transfer_table.csv").exists()
