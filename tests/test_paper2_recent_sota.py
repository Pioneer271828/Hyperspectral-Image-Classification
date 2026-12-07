"""Unit tests for Paper 2 recent UDA SOTA baselines (SHOT + CLDA)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.run_paper2_recent_sota import (
    RECENT_SOTA_METHODS,
    merge_8method_table,
    run_recent_sota_trial,
    shot_im_loss,
)


def _synthetic_pair(num_classes: int = 4, h: int = 20, w: int = 20, anchors: int = 16) -> dict:
    rng = np.random.RandomState(11)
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
            tgt[:, r, c] = torch.from_numpy(0.85 * protos[cls - 1] + 0.2 + 0.1 * rng.randn(anchors).astype(np.float32))
    return {
        "task": "LK_to_HH",
        "meta": {"pair_type": "real_cross_scene_same_sensor", "src": "Src", "tgt": "Tgt"},
        "class_names": [f"C{i}" for i in range(1, num_classes + 1)],
        "num_classes": num_classes,
        "src_aligned_chw": src,
        "src_labels_flat": src_gt.reshape(-1),
        "src_hw": (h, w),
        "tgt_aligned_chw": tgt,
        "tgt_labels_flat": tgt_gt.reshape(-1),
        "tgt_hw": (h, w),
    }


def test_shot_im_loss_finite():
    logits = torch.randn(16, 4, requires_grad=True)
    ec, neg_em = shot_im_loss(logits)
    loss = ec + neg_em
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None


@pytest.mark.parametrize("method", RECENT_SOTA_METHODS)
def test_recent_sota_zero_target_labels(method: str):
    pair = _synthetic_pair()
    rec = run_recent_sota_trial(
        method,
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
    assert 0.0 <= rec["target"]["oa"] <= 1.0


def test_merge_8method_table_writes_csv_and_json(tmp_path: Path):
    pair = _synthetic_pair()
    recs = [
        run_recent_sota_trial(m, pair, seed=64, device=torch.device("cpu"), patch_size=5, epochs=2, batch_size=16, src_per_class=20, tgt_unlabeled_count=32)
        for m in RECENT_SOTA_METHODS
    ]
    summary = merge_8method_table(recs, base_csv=None, out_dir=tmp_path, tasks=["LK_to_HH"])
    assert "SHOT" in summary["macro_summary"]
    assert "CLDA" in summary["macro_summary"]
    assert (tmp_path / "paper2_8method_comparison.csv").exists()
    assert (tmp_path / "paper2_8method_summary.json").exists()
