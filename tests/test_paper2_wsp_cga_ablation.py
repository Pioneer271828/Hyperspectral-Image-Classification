"""Unit and contract tests for Paper 2 WSP-CGA component ablation and gate sensitivity."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.run_paper2_wsp_cga_ablation import (
    ABLATION_VARIANTS,
    compute_gate_sensitivity_grid,
    compute_unlabeled_radiometric_stats,
    run_ablation_trial,
)


def _synthetic_pair(num_classes: int = 4, h: int = 20, w: int = 20, anchors: int = 16) -> dict:
    rng = np.random.RandomState(7)
    src = torch.zeros(anchors, h, w, dtype=torch.float32)
    tgt = torch.zeros(anchors, h, w, dtype=torch.float32)
    src_gt = np.zeros((h, w), dtype=np.int64)
    tgt_gt = np.zeros((h, w), dtype=np.int64)
    protos = rng.randn(num_classes, anchors).astype(np.float32)
    for r in range(2, h - 2):
        for c in range(2, w - 2):
            cls = ((r + c) % num_classes) + 1
            src_gt[r, c] = cls
            tgt_gt[r, c] = cls
            src[:, r, c] = torch.from_numpy(protos[cls - 1] + 0.1 * rng.randn(anchors).astype(np.float32))
            tgt[:, r, c] = torch.from_numpy(0.75 * protos[cls - 1] + 0.4 + 0.1 * rng.randn(anchors).astype(np.float32))
    return {
        "task": "SYN_ABL",
        "meta": {"pair_type": "synthetic_unit_test", "src": "Src", "tgt": "Tgt"},
        "class_names": [f"Class_{i}" for i in range(1, num_classes + 1)],
        "num_classes": num_classes,
        "src_aligned_chw": src,
        "src_labels_flat": src_gt.reshape(-1),
        "src_hw": (h, w),
        "tgt_aligned_chw": tgt,
        "tgt_labels_flat": tgt_gt.reshape(-1),
        "tgt_hw": (h, w),
    }


def test_unlabeled_radiometric_stats():
    pair = _synthetic_pair()
    dm, rs = compute_unlabeled_radiometric_stats(pair)
    assert dm > 0.0
    assert 0.1 < rs < 2.0


@pytest.mark.parametrize("variant", ABLATION_VARIANTS)
def test_all_ablation_variants_zero_target_labels(variant: str):
    pair = _synthetic_pair()
    rec = run_ablation_trial(
        variant,
        pair,
        seed=64,
        device=torch.device("cpu"),
        patch_size=5,
        epochs=2,
        batch_size=16,
        src_per_class=20,
        tgt_unlabeled_count=32,
        infer_batch_size=64,
    )
    assert rec["target_labels_used_in_train"] == 0
    assert rec["target_labels_used_in_selection"] == 0
    assert 0.0 <= rec["metrics"]["oa"] <= 1.0


def test_gate_sensitivity_grid_3x3():
    diag = {
        "LK_to_HH": (0.153, 0.835),
        "HH_to_LK": (0.184, 1.198),
        "PU_to_XZ": (1.247, 0.812),
        "XZ_to_PU": (1.536, 1.231),
        "LK270_to_HH135": (0.144, 0.868),
        "HH270_to_LK135": (0.174, 1.209),
    }
    force_a = {t: {"oa_mean": 40.0, "macro_f1_mean": 35.0} for t in diag}
    force_b = {t: {"oa_mean": 70.0, "macro_f1_mean": 53.0} for t in diag}
    grid = compute_gate_sensitivity_grid(diag, force_a, force_b, source_only_mean_oa=41.15)
    assert len(grid) == 9
    for row in grid:
        assert row["regime_a_tasks"] == 4
        assert row["regime_b_tasks"] == 2
        assert row["mean_oa_pct"] == 50.0
