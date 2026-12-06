"""Unit and end-to-end synthetic protocol tests for Paper 1 external SOTA baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluation.sota_baselines import (
    ALL_SOTA_MODELS,
    FULL_SCENE_MODELS,
    PATCH_MODELS,
    build_sota_model,
    default_patch_size,
)
from scripts import run_paper1_sota_baselines as runner


def _synthetic_scene_bundle(h: int = 16, w: int = 16, c: int = 32, num_classes: int = 4, s: int = 16):
    rng = np.random.default_rng(123)
    cube = torch.tensor(rng.random((h, w, c), dtype=np.float32))
    labels = np.zeros(h * w, dtype=np.int64)
    # Assign 4 classes evenly across foreground pixels
    for idx in range(h * w):
        labels[idx] = (idx % num_classes) + 1
    train_idx, val_idx, test_idx = [], [], []
    for cls in range(1, num_classes + 1):
        ids = np.flatnonzero(labels == cls)
        train_idx.extend(ids[:8].tolist())
        val_idx.extend(ids[8:12].tolist())
        test_idx.extend(ids[12:].tolist())

    # Build simple superpixel assignment Q (H*W, S) and adjacency A (S, S)
    q = torch.zeros(h * w, s, dtype=torch.float32)
    for idx in range(h * w):
        r, col = divmod(idx, w)
        sp = (r // 4) * 4 + (col // 4)
        q[idx, sp] = 1.0
    a = torch.eye(s, dtype=torch.float32)
    for i in range(s - 1):
        a[i, i + 1] = 1.0
        a[i + 1, i] = 1.0

    return {
        "scene": "synthetic",
        "cube": cube,
        "labels_flat": labels,
        "num_classes": num_classes,
        "Q": q,
        "A": a,
        "train_idx": np.asarray(train_idx, dtype=np.int64),
        "val_idx": np.asarray(val_idx, dtype=np.int64),
        "test_idx": np.asarray(test_idx, dtype=np.int64),
        "split_seed": 64,
        "split_counts": [len(train_idx), len(val_idx), len(test_idx)],
    }


@pytest.mark.parametrize("model_name", ALL_SOTA_MODELS)
def test_all_six_sota_models_forward_shapes_and_finite_gradients(model_name):
    bundle = _synthetic_scene_bundle()
    c = bundle["cube"].shape[-1]
    num_classes = bundle["num_classes"]
    model = build_sota_model(
        model_name,
        in_channels=c,
        num_classes=num_classes,
        Q=bundle["Q"] if model_name == "WFCG" else None,
        A=bundle["A"] if model_name == "WFCG" else None,
    )
    if model_name in PATCH_MODELS:
        p = default_patch_size(model_name)
        x = torch.randn(4, c, p, p)
        out = model(x)
        assert out.shape == (4, num_classes)
    else:
        out = model(bundle["cube"])
        assert out.shape == (16 * 16, num_classes)
    assert torch.isfinite(out).all()
    loss = out.sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_wfcg_efficient_gat_matches_exact_concatenation():
    """Verify O(N^2) decomposed GAT score equals dense concatenation a^T [Wh_i || Wh_j]."""
    from evaluation.sota_baselines import _EfficientGATLayer

    torch.manual_seed(0)
    layer = _EfficientGATLayer(16, 8, dropout=0.0, alpha=0.2, concat=True)
    layer.eval()
    h = torch.randn(10, 16)
    adj = (torch.rand(10, 10) > 0.5) | torch.eye(10, dtype=torch.bool)
    out_fast = layer(h, adj)

    # Naive O(N^2 * F) reference
    wh = h @ layer.W
    n = wh.shape[0]
    a_cat = torch.cat([layer.a_src, layer.a_dst], dim=0)
    pairs = torch.cat([wh.repeat_interleave(n, dim=0), wh.repeat(n, 1)], dim=1).view(n, n, -1)
    e_ref = layer.leakyrelu((pairs @ a_cat).squeeze(-1)).masked_fill(~adj, -1e9)
    out_ref = torch.nn.functional.elu(torch.softmax(e_ref, dim=1) @ wh)
    torch.testing.assert_close(out_fast, out_ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("model_name", ["HybridSN", "WFCG", "SpectralFormer", "SSFTT", "GAHT", "MambaHSI"])
def test_end_to_end_train_eval_latency_and_pred_map_zero_query_leak(tmp_path, model_name):
    bundle = _synthetic_scene_bundle()
    ckpt_path = tmp_path / f"{model_name}.pt"
    map_path = tmp_path / f"{model_name}_map.npy"
    rec, state = runner.train_and_evaluate_single(
        model_name,
        bundle,
        seed=64,
        device=torch.device("cpu"),
        epochs_patch=2,
        epochs_full=2,
        batch_size_override=16,
        infer_batch_size=32,
        save_ckpt_path=ckpt_path,
    )
    assert rec["query_labels_read"] == 0
    assert rec["params"] > 0 and rec["checkpoint_bytes"] > 0
    assert 0.0 <= rec["val"]["oa"] <= 1.0 and 0.0 <= rec["test"]["oa"] <= 1.0
    assert len(rec["test"]["per_class"]) == bundle["num_classes"]

    lat = runner.benchmark_inference_and_pred_map(
        model_name,
        bundle,
        state,
        device=torch.device("cpu"),
        infer_batch_size=32,
        warmup=1,
        repeats=2,
        save_map_path=map_path,
    )
    assert lat["labeled_pixels_latency_ms_median"] >= 0.0
    assert lat["full_scene_latency_ms_median"] >= 0.0
    pred_map = np.load(map_path)
    assert pred_map.shape == (16, 16) and pred_map.dtype == np.uint8
    assert pred_map.min() >= 1 and pred_map.max() <= bundle["num_classes"]


def test_aggregate_results_produces_tables(tmp_path):
    bundle = _synthetic_scene_bundle()
    for m in ("HybridSN", "MambaHSI"):
        for s in ("paviaU",):
            for sd in (64, 512):
                rec, state = runner.train_and_evaluate_single(
                    m,
                    dict(bundle, scene=s),
                    seed=sd,
                    device=torch.device("cpu"),
                    epochs_patch=1,
                    epochs_full=1,
                    batch_size_override=16,
                    infer_batch_size=32,
                    save_ckpt_path=tmp_path / "checkpoints" / m / s / f"seed_{sd}.pt",
                )
                p = tmp_path / "runs" / m / s / f"seed_{sd}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(rec), encoding="utf-8")
            lat = runner.benchmark_inference_and_pred_map(
                m, dict(bundle, scene=s), state, device=torch.device("cpu"), infer_batch_size=32, warmup=1, repeats=2
            )
            lp = tmp_path / "latency" / m / f"{s}.json"
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(json.dumps(lat), encoding="utf-8")

    summary = runner.aggregate_results(tmp_path, models=("HybridSN", "MambaHSI"), scenes=("paviaU",), seeds=(64, 512))
    assert "HybridSN" in summary["per_model"] and "MambaHSI" in summary["per_model"]
    assert (tmp_path / "sota_table_main.csv").exists()
    assert (tmp_path / "sota_per_class.csv").exists()
