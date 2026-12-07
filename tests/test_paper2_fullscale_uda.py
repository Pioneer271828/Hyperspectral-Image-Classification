"""Unit and contract tests for the Paper 2 full-scale cross-sensor UDA + few-shot suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat
import torch

from evaluation.paper2_fullscale_uda import (
    ALL_UDA_METHODS,
    MultiScaleSpectralSpatialResAttnNet,
    build_hyrank_shared_mapping,
)
from scripts.run_paper2_fullscale_training import (
    _sample_fewshot_split,
    aggregate_fullscale_results,
    find_hyrank_files,
    run_single_fewshot,
    run_single_zero_shot,
    write_progress_atomic,
)


def _synthetic_pair(num_classes: int = 3, h: int = 24, w: int = 24, anchors: int = 16) -> dict:
    rng = np.random.RandomState(42)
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
            tgt[:, r, c] = torch.from_numpy(0.8 * protos[cls - 1] + 0.25 + 0.1 * rng.randn(anchors).astype(np.float32))
    return {
        "task": "SYN_EXACT",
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


def test_multiscale_resattn_backbone_forward_and_grad():
    net = MultiScaleSpectralSpatialResAttnNet(num_anchors=64, feat_dim=256, num_classes=4)
    x = torch.randn(4, 64, 11, 11)
    logits, feat = net(x)
    assert logits.shape == (4, 4)
    assert feat.shape == (4, 256)
    logits.sum().backward()
    assert net.classifier.weight.grad is not None


def test_hyrank_detection_and_shared_mapping(tmp_path: Path):
    import tifffile

    tif_dir = tmp_path / "tif_case"
    tif_dir.mkdir()
    tifffile.imwrite(str(tif_dir / "Dioni.tif"), np.zeros((8, 8, 12), dtype=np.int16))
    tifffile.imwrite(str(tif_dir / "Dioni_GT.tif"), np.array([[0, 1, 2], [3, 5, 0]], dtype=np.int8))
    tifffile.imwrite(str(tif_dir / "Loukia.tif"), np.zeros((8, 8, 12), dtype=np.int16))
    tifffile.imwrite(str(tif_dir / "Loukia_GT.tif"), np.array([[0, 1, 3], [4, 5, 0]], dtype=np.int8))
    assert find_hyrank_files(tif_dir) is not None

    mat_dir = tmp_path / "mat_case"
    mat_dir.mkdir()
    savemat(str(mat_dir / "Dioni.mat"), {"Dioni": np.zeros((8, 8, 12), dtype=np.float32)})
    savemat(str(mat_dir / "Dioni_gt_out68.mat"), {"Dioni_gt_out68": np.array([[0, 1, 2], [3, 5, 0]], dtype=np.int64)})
    savemat(str(mat_dir / "Loukia.mat"), {"Loukia": np.zeros((8, 8, 12), dtype=np.float32)})
    savemat(str(mat_dir / "Loukia_gt_out68.mat"), {"Loukia_gt_out68": np.array([[0, 1, 3], [4, 5, 0]], dtype=np.int64)})
    assert find_hyrank_files(mat_dir) is not None

    mapping, names = build_hyrank_shared_mapping(
        np.array([[0, 1, 2], [3, 5, 0]]), np.array([[0, 1, 3], [4, 5, 0]])
    )
    assert mapping == {1: 1, 3: 2, 5: 3}
    assert len(names) == 3


@pytest.mark.parametrize("method", ALL_UDA_METHODS)
def test_zero_shot_methods_use_zero_target_labels(method: str, tmp_path: Path):
    pair = _synthetic_pair()
    ckpt = tmp_path / f"{method}.pt" if method in ("Source-Only", "WSP-CGA") else None
    rec = run_single_zero_shot(
        method,
        pair,
        seed=64,
        device=torch.device("cpu"),
        patch_size=5,
        feat_dim=32,
        epochs=2,
        batch_size=16,
        src_per_class=20,
        tgt_unlabeled_count=32,
        ckpt_out=ckpt,
    )
    assert rec["target_labels_used_in_train"] == 0
    assert rec["target_labels_used_in_selection"] == 0
    assert 0.0 <= rec["metrics"]["oa"] <= 1.0
    if ckpt is not None:
        assert ckpt.exists()


def test_fewshot_strict_disjointness_and_calibration(tmp_path: Path):
    pair = _synthetic_pair()
    sup_idx, eval_idx = _sample_fewshot_split(pair["tgt_labels_flat"], num_classes=3, shots_per_class=5, seed=64)
    assert len(set(sup_idx.tolist()) & set(eval_idx.tolist())) == 0
    total_fg = int((pair["tgt_labels_flat"] > 0).sum())
    assert len(sup_idx) + len(eval_idx) == total_fg

    ckpt = tmp_path / "wsp.pt"
    run_single_zero_shot(
        "WSP-CGA",
        pair,
        seed=64,
        device=torch.device("cpu"),
        patch_size=5,
        feat_dim=32,
        epochs=2,
        batch_size=16,
        src_per_class=20,
        tgt_unlabeled_count=32,
        ckpt_out=ckpt,
    )
    rec = run_single_fewshot(
        "WSP-CGA+FS",
        pair,
        seed=64,
        shots_per_class=5,
        init_ckpt=ckpt,
        device=torch.device("cpu"),
        patch_size=5,
        fewshot_epochs=2,
        batch_size=16,
        src_per_class=20,
    )
    assert rec["regime"] == "5-shot"
    assert rec["target_labels_used_in_train"] == len(sup_idx)
    assert rec["metrics"]["n_samples"] == len(eval_idx)


def test_progress_atomic_and_aggregation(tmp_path: Path):
    write_progress_atomic(tmp_path, {"status": "running", "completed_runs": 1, "total_runs": 10})
    loaded = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert loaded["status"] == "running"

    run_file = tmp_path / "runs" / "HC_to_HH" / "0-shot" / "WSP-CGA" / "seed_64.json"
    run_file.parent.mkdir(parents=True, exist_ok=True)
    run_file.write_text(
        json.dumps(
            {
                "task": "HC_to_HH",
                "regime": "0-shot",
                "method": "WSP-CGA",
                "seed": 64,
                "metrics": {"oa": 0.82, "aa": 0.80, "kappa": 0.76, "macro_f1": 0.81},
            }
        ),
        encoding="utf-8",
    )
    summary = aggregate_fullscale_results(tmp_path)
    assert summary["completed_run_files"] == 1
    assert (tmp_path / "paper2_fullscale_summary.json").exists()
    assert (tmp_path / "paper2_fullscale_table.csv").exists()
