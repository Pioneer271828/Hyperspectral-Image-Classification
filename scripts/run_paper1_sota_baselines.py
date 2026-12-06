"""Same-protocol external SOTA baselines runner for Paper 1 (6 models x 3 scenes x 3 seeds + RTX 4090 latency)."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from joint_baseline import COUNTS, NAMES, validate_split
from loadData.dataset_registry import inspect_dataset
from evaluation.sota_baselines import (
    ALL_SOTA_MODELS,
    FULL_SCENE_MODELS,
    MODEL_PROVENANCE,
    PATCH_MODELS,
    build_sota_model,
    default_patch_size,
)


DEFAULT_SEEDS = (64, 512, 2048)
DEFAULT_PREPARED_DIR = "/home/lbx/hsi-pioneer271828/runs/base97a-honghu-issue97-20261103-prepared01"
DEFAULT_DATA_ROOT = "/home/lbx/hsi-pioneer271828/datasets/snapshots/joint-honghu-20261103-issue97/dataset"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_classification_metrics(
    preds: np.ndarray, targets: np.ndarray, num_classes: int
) -> Dict[str, Any]:
    """Compute OA, AA, Cohen's Kappa, and per-class recall on 0-indexed labels."""
    preds = np.asarray(preds, dtype=np.int64).reshape(-1)
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    if preds.shape != targets.shape or preds.size == 0:
        raise ValueError("Predictions and targets must be nonempty and match in shape")
    cm = np.bincount(targets * num_classes + preds, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    total = int(cm.sum())
    correct = int(np.trace(cm))
    oa = float(correct / total)
    support = cm.sum(axis=1)
    if np.any(support == 0):
        raise ValueError("Missing class support during classification metric evaluation")
    per_class = (np.diag(cm) / support).astype(np.float64)
    aa = float(per_class.mean())
    row_marginals = cm.sum(axis=1).astype(np.float64)
    col_marginals = cm.sum(axis=0).astype(np.float64)
    pe = float(np.dot(row_marginals, col_marginals) / (float(total) ** 2))
    kappa = float((oa - pe) / max(1e-12, 1.0 - pe))
    return {
        "oa": oa,
        "aa": aa,
        "kappa": kappa,
        "per_class": [float(v) for v in per_class.tolist()],
        "n_samples": total,
    }


def extract_patches_from_padded(
    padded_chw: torch.Tensor,
    flat_indices: torch.Tensor,
    width: int,
    patch_size: int,
) -> torch.Tensor:
    """Fast vectorized patch gathering from reflection-padded (C, H+2r, W+2r) tensor."""
    r = patch_size // 2
    rows = torch.div(flat_indices, width, rounding_mode="floor")
    cols = flat_indices % width
    offsets = torch.arange(patch_size, device=padded_chw.device)
    rr = rows[:, None, None] + offsets[None, :, None]
    cc = cols[:, None, None] + offsets[None, None, :]
    # padded_chw[:, rr, cc] -> (C, B, P, P) -> (B, C, P, P)
    return padded_chw[:, rr, cc].permute(1, 0, 2, 3).contiguous()


def load_scene_bundle(
    scene: str, prepared_dir: Path, data_root: Path
) -> Dict[str, Any]:
    """Load frozen Paper 1 1% split + normalized cube + superpixel graph (Q, A)."""
    if scene not in NAMES:
        raise ValueError(f"Unknown scene {scene!r}; expected one of {NAMES}")
    _, labels = inspect_dataset(data_root, scene)
    split_path = prepared_dir / f"{scene}-split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    validate_split(split, labels)
    counts = [sum(v[j] for v in split["counts"].values()) for j in range(3)]
    if counts != COUNTS[scene]:
        raise ValueError(f"Split counts mismatch for {scene}: {counts} != {COUNTS[scene]}")

    item = torch.load(prepared_dir / f"{scene}-prepared.pt", map_location="cpu", weights_only=True)
    cube = item["net_input"].float()  # (H, W, C)
    h, w, c = cube.shape
    flat_labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if flat_labels.size != h * w:
        raise ValueError(f"Label size mismatch for {scene}")
    return {
        "scene": scene,
        "cube": cube,
        "labels_flat": flat_labels,
        "num_classes": int(item["class_num"]),
        "Q": item["Q"],
        "A": item["A"],
        "train_idx": np.asarray(split["indices"]["train"], dtype=np.int64),
        "val_idx": np.asarray(split["indices"]["val"], dtype=np.int64),
        "test_idx": np.asarray(split["indices"]["test"], dtype=np.int64),
        "split_seed": int(split["seed"]),
        "split_counts": counts,
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def predict_patch_indices(
    model: nn.Module,
    padded_chw: torch.Tensor,
    indices: np.ndarray,
    width: int,
    patch_size: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, float]:
    """Predict class indices for given flat pixel indices; returns (preds, avg_loss_placeholder)."""
    model.eval()
    idx_tensor = torch.as_tensor(indices, dtype=torch.long, device=device)
    preds = []
    for start in range(0, idx_tensor.numel(), batch_size):
        batch_idx = idx_tensor[start : start + batch_size]
        patches = extract_patches_from_padded(padded_chw, batch_idx, width, patch_size)
        logits = model(patches)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0), 0.0


@torch.no_grad()
def eval_patch_split(
    model: nn.Module,
    padded_chw: torch.Tensor,
    indices: np.ndarray,
    targets_0: np.ndarray,
    width: int,
    patch_size: int,
    batch_size: int,
    device: torch.device,
    num_classes: int,
) -> Tuple[Dict[str, Any], float]:
    model.eval()
    idx_tensor = torch.as_tensor(indices, dtype=torch.long, device=device)
    tgt_tensor = torch.as_tensor(targets_0, dtype=torch.long, device=device)
    preds = []
    loss_sum = 0.0
    n_total = 0
    for start in range(0, idx_tensor.numel(), batch_size):
        batch_idx = idx_tensor[start : start + batch_size]
        batch_y = tgt_tensor[start : start + batch_size]
        patches = extract_patches_from_padded(padded_chw, batch_idx, width, patch_size)
        logits = model(patches)
        loss = F.cross_entropy(logits, batch_y, reduction="sum")
        loss_sum += float(loss.item())
        n_total += int(batch_y.numel())
        preds.append(logits.argmax(dim=1).cpu().numpy())
    pred_arr = np.concatenate(preds, axis=0)
    return compute_classification_metrics(pred_arr, targets_0, num_classes), loss_sum / max(1, n_total)


def train_and_evaluate_single(
    model_name: str,
    bundle: Dict[str, Any],
    seed: int,
    device: torch.device,
    *,
    epochs_patch: int = 100,
    epochs_full: int = 300,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size_override: Optional[int] = None,
    infer_batch_size: int = 2048,
    save_ckpt_path: Optional[Path] = None,
    use_bf16: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Train one (model, scene, seed) strictly with validation-only selection, then score test once."""
    set_seed(seed)
    cube = bundle["cube"]  # (H, W, C)
    h, w, c = cube.shape
    num_classes = bundle["num_classes"]
    labels_flat = bundle["labels_flat"]

    train_idx = bundle["train_idx"]
    val_idx = bundle["val_idx"]
    test_idx = bundle["test_idx"]
    y_train = labels_flat[train_idx] - 1
    y_val = labels_flat[val_idx] - 1
    y_test = labels_flat[test_idx] - 1

    is_patch = model_name in PATCH_MODELS
    patch_size = default_patch_size(model_name)

    model = build_sota_model(
        model_name,
        in_channels=c,
        num_classes=num_classes,
        patch_size=patch_size if is_patch else None,
        Q=bundle["Q"] if model_name == "WFCG" else None,
        A=bundle["A"] if model_name == "WFCG" else None,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    epochs = epochs_patch if is_patch else epochs_full
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    best_val_oa = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_metrics: Optional[Dict[str, Any]] = None

    started = time.perf_counter()

    if is_patch:
        r = patch_size // 2
        cube_chw = cube.permute(2, 0, 1).unsqueeze(0).to(device)  # (1, C, H, W)
        padded_chw = F.pad(cube_chw, (r, r, r, r), mode="reflect").squeeze(0).contiguous()
        bs = batch_size_override or (128 if len(train_idx) >= 2000 else 64)
        train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
        train_y_t = torch.as_tensor(y_train, dtype=torch.long, device=device)
        val_interval = 2 if epochs >= 20 else 1

        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(train_idx_t.numel(), device=device)
            for start in range(0, perm.numel(), bs):
                sel = perm[start : start + bs]
                patches = extract_patches_from_padded(padded_chw, train_idx_t[sel], w, patch_size)
                optimizer.zero_grad(set_to_none=True)
                logits = model(patches)
                loss = F.cross_entropy(logits, train_y_t[sel])
                loss.backward()
                optimizer.step()
            scheduler.step()

            if epoch % val_interval == 0 or epoch == epochs:
                val_m, val_loss = eval_patch_split(
                    model, padded_chw, val_idx, y_val, w, patch_size, infer_batch_size, device, num_classes
                )
                if (val_m["oa"] > best_val_oa) or (
                    val_m["oa"] == best_val_oa and val_loss < best_val_loss
                ):
                    best_val_oa = val_m["oa"]
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_val_metrics = val_m
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        _sync(device)
        train_wall = time.perf_counter() - started
        model.load_state_dict(best_state, strict=True)
        test_metrics, test_loss = eval_patch_split(
            model, padded_chw, test_idx, y_test, w, patch_size, infer_batch_size, device, num_classes
        )
    else:
        cube_dev = cube.to(device)
        train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
        val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
        test_idx_t = torch.as_tensor(test_idx, dtype=torch.long, device=device)
        train_y_t = torch.as_tensor(y_train, dtype=torch.long, device=device)
        val_y_t = torch.as_tensor(y_val, dtype=torch.long, device=device)
        val_interval = 5 if epochs >= 20 else 1
        amp_on = bool(use_bf16 and device.type == "cuda")

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                logits = model(cube_dev)
                loss = F.cross_entropy(logits[train_idx_t], train_y_t)
            loss.backward()
            optimizer.step()
            scheduler.step()

            if epoch % val_interval == 0 or epoch == epochs:
                model.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                    v_logits = model(cube_dev)[val_idx_t].float()
                    val_loss = float(F.cross_entropy(v_logits, val_y_t).item())
                    v_preds = v_logits.argmax(dim=1).cpu().numpy()
                val_m = compute_classification_metrics(v_preds, y_val, num_classes)
                if (val_m["oa"] > best_val_oa) or (
                    val_m["oa"] == best_val_oa and val_loss < best_val_loss
                ):
                    best_val_oa = val_m["oa"]
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_val_metrics = val_m
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        _sync(device)
        train_wall = time.perf_counter() - started
        model.load_state_dict(best_state, strict=True)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            t_logits = model(cube_dev)[test_idx_t].float()
            test_loss = float(F.cross_entropy(t_logits, torch.as_tensor(y_test, dtype=torch.long, device=device)).item())
            t_preds = t_logits.argmax(dim=1).cpu().numpy()
        test_metrics = compute_classification_metrics(t_preds, y_test, num_classes)

    ckpt_bytes = 0
    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt_path)
        ckpt_bytes = int(save_ckpt_path.stat().st_size)

    result = {
        "model": model_name,
        "scene": bundle["scene"],
        "seed": int(seed),
        "split_seed": int(bundle["split_seed"]),
        "split_counts": list(bundle["split_counts"]),
        "query_labels_read": 0,
        "selection_criterion": "val_oa_then_min_val_loss",
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "train_wall_seconds": round(train_wall, 3),
        "params": int(param_count),
        "params_k": round(param_count / 1e3, 3),
        "params_m": round(param_count / 1e6, 6),
        "checkpoint_bytes": ckpt_bytes,
        "checkpoint_mb": round(ckpt_bytes / (1024 * 1024), 4),
        "val_loss": round(best_val_loss, 6),
        "val": best_val_metrics,
        "test_loss": round(test_loss, 6),
        "test": test_metrics,
        "provenance": MODEL_PROVENANCE[model_name],
    }
    return result, best_state


@torch.no_grad()
def benchmark_inference_and_pred_map(
    model_name: str,
    bundle: Dict[str, Any],
    state_dict: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    infer_batch_size: int = 2048,
    warmup: int = 3,
    repeats: int = 10,
    save_map_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Measure real GPU full-scene & labeled-pixel latency (ms) and save full-scene pred map."""
    cube = bundle["cube"]
    h, w, c = cube.shape
    num_classes = bundle["num_classes"]
    is_patch = model_name in PATCH_MODELS
    patch_size = default_patch_size(model_name)

    model = build_sota_model(
        model_name,
        in_channels=c,
        num_classes=num_classes,
        patch_size=patch_size if is_patch else None,
        Q=bundle["Q"] if model_name == "WFCG" else None,
        A=bundle["A"] if model_name == "WFCG" else None,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    labeled_idx = np.flatnonzero(bundle["labels_flat"] > 0).astype(np.int64)
    all_idx = np.arange(h * w, dtype=np.int64)

    if is_patch:
        r = patch_size // 2
        cube_chw = cube.permute(2, 0, 1).unsqueeze(0).to(device)
        padded_chw = F.pad(cube_chw, (r, r, r, r), mode="reflect").squeeze(0).contiguous()

        def run_indices(idx_np: np.ndarray) -> np.ndarray:
            idx_t = torch.as_tensor(idx_np, dtype=torch.long, device=device)
            outs = []
            for s in range(0, idx_t.numel(), infer_batch_size):
                p = extract_patches_from_padded(padded_chw, idx_t[s : s + infer_batch_size], w, patch_size)
                outs.append(model(p).argmax(dim=1))
            return torch.cat(outs, dim=0).cpu().numpy()

        # Labeled pixels latency
        for _ in range(warmup):
            _ = run_indices(labeled_idx)
        _sync(device)
        lbl_times = []
        for _ in range(repeats):
            _sync(device)
            t0 = time.perf_counter()
            _ = run_indices(labeled_idx)
            _sync(device)
            lbl_times.append((time.perf_counter() - t0) * 1000.0)

        # Full-scene (H*W) tiled latency + prediction map
        for _ in range(max(1, warmup // 2)):
            _ = run_indices(all_idx)
        _sync(device)
        full_times = []
        pred_full = None
        for _ in range(max(3, repeats // 2)):
            _sync(device)
            t0 = time.perf_counter()
            pred_full = run_indices(all_idx)
            _sync(device)
            full_times.append((time.perf_counter() - t0) * 1000.0)
        pred_map = (pred_full.reshape(h, w) + 1).astype(np.uint8)
    else:
        cube_dev = cube.to(device)
        for _ in range(max(5, warmup)):
            _ = model(cube_dev)
        _sync(device)
        full_times = []
        pred_full = None
        for _ in range(max(20, repeats)):
            _sync(device)
            t0 = time.perf_counter()
            logits = model(cube_dev)
            _sync(device)
            full_times.append((time.perf_counter() - t0) * 1000.0)
            if pred_full is None:
                pred_full = logits.argmax(dim=1).cpu().numpy()
        lbl_times = list(full_times)
        pred_map = (pred_full.reshape(h, w) + 1).astype(np.uint8)

    if save_map_path is not None:
        save_map_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_map_path, pred_map)

    return {
        "model": model_name,
        "scene": bundle["scene"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "paradigm": MODEL_PROVENANCE[model_name]["paradigm"],
        "patch_size": int(patch_size),
        "infer_batch_size": int(infer_batch_size) if is_patch else None,
        "n_labeled_pixels": int(labeled_idx.size),
        "n_full_scene_pixels": int(h * w),
        "labeled_pixels_latency_ms_median": round(float(np.median(lbl_times)), 3),
        "labeled_pixels_latency_ms_mean": round(float(np.mean(lbl_times)), 3),
        "full_scene_latency_ms_median": round(float(np.median(full_times)), 3),
        "full_scene_latency_ms_mean": round(float(np.mean(full_times)), 3),
        "pred_map_path": str(save_map_path) if save_map_path is not None else None,
    }


def aggregate_results(
    out_dir: Path,
    models: Sequence[str] = ALL_SOTA_MODELS,
    scenes: Sequence[str] = NAMES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Dict[str, Any]:
    """Aggregate all per-run JSONs and latency JSONs into summary JSON and CSV tables."""
    summary: Dict[str, Any] = {
        "protocol": "paper1_same_split_1pct_sota_v1",
        "models": list(models),
        "scenes": list(scenes),
        "seeds": list(seeds),
        "per_model": {},
    }
    main_rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []

    for m in models:
        m_entry: Dict[str, Any] = {"provenance": MODEL_PROVENANCE[m], "scenes": {}}
        scene_test_oas = []
        scene_val_oas = []
        for s in scenes:
            seed_recs = []
            for sd in seeds:
                p = out_dir / "runs" / m / s / f"seed_{sd}.json"
                if not p.exists():
                    raise FileNotFoundError(f"Missing run record: {p}")
                seed_recs.append(json.loads(p.read_text(encoding="utf-8")))
            lat_path = out_dir / "latency" / m / f"{s}.json"
            lat = json.loads(lat_path.read_text(encoding="utf-8")) if lat_path.exists() else {}

            def _mean_std(vals: List[float]) -> Tuple[float, float]:
                return float(np.mean(vals)), float(np.std(vals, ddof=0))

            val_oa_m, val_oa_s = _mean_std([r["val"]["oa"] for r in seed_recs])
            val_aa_m, val_aa_s = _mean_std([r["val"]["aa"] for r in seed_recs])
            val_kp_m, val_kp_s = _mean_std([r["val"]["kappa"] for r in seed_recs])
            tst_oa_m, tst_oa_s = _mean_std([r["test"]["oa"] for r in seed_recs])
            tst_aa_m, tst_aa_s = _mean_std([r["test"]["aa"] for r in seed_recs])
            tst_kp_m, tst_kp_s = _mean_std([r["test"]["kappa"] for r in seed_recs])

            scene_val_oas.append(val_oa_m)
            scene_test_oas.append(tst_oa_m)

            pc_arr = np.asarray([r["test"]["per_class"] for r in seed_recs], dtype=np.float64)
            pc_mean = pc_arr.mean(axis=0).tolist()
            pc_std = pc_arr.std(axis=0, ddof=0).tolist()

            best_rec = max(seed_recs, key=lambda r: (r["val"]["oa"], -r["val_loss"]))
            params = seed_recs[0]["params"]
            ckpt_mb = float(np.mean([r["checkpoint_mb"] for r in seed_recs]))

            m_entry["scenes"][s] = {
                "val_oa_mean": round(val_oa_m, 6),
                "val_oa_std": round(val_oa_s, 6),
                "val_aa_mean": round(val_aa_m, 6),
                "val_aa_std": round(val_aa_s, 6),
                "val_kappa_mean": round(val_kp_m, 6),
                "val_kappa_std": round(val_kp_s, 6),
                "test_oa_mean": round(tst_oa_m, 6),
                "test_oa_std": round(tst_oa_s, 6),
                "test_aa_mean": round(tst_aa_m, 6),
                "test_aa_std": round(tst_aa_s, 6),
                "test_kappa_mean": round(tst_kp_m, 6),
                "test_kappa_std": round(tst_kp_s, 6),
                "per_class_mean": [round(v, 6) for v in pc_mean],
                "per_class_std": [round(v, 6) for v in pc_std],
                "best_val_seed": int(best_rec["seed"]),
                "params": int(params),
                "params_k": round(params / 1e3, 3),
                "params_m": round(params / 1e6, 6),
                "checkpoint_mb": round(ckpt_mb, 4),
                "latency": lat,
                "seeds": [
                    {
                        "seed": r["seed"],
                        "best_epoch": r["best_epoch"],
                        "val_oa": r["val"]["oa"],
                        "test_oa": r["test"]["oa"],
                        "test_aa": r["test"]["aa"],
                        "test_kappa": r["test"]["kappa"],
                        "train_wall_seconds": r["train_wall_seconds"],
                    }
                    for r in seed_recs
                ],
            }

            main_rows.append(
                {
                    "model": m,
                    "venue": MODEL_PROVENANCE[m]["venue"],
                    "paradigm": MODEL_PROVENANCE[m]["paradigm"],
                    "scene": s,
                    "val_oa_mean": round(val_oa_m * 100.0, 2),
                    "val_oa_std": round(val_oa_s * 100.0, 2),
                    "test_oa_mean": round(tst_oa_m * 100.0, 2),
                    "test_oa_std": round(tst_oa_s * 100.0, 2),
                    "test_aa_mean": round(tst_aa_m * 100.0, 2),
                    "test_aa_std": round(tst_aa_s * 100.0, 2),
                    "test_kappa_mean": round(tst_kp_m * 100.0, 2),
                    "test_kappa_std": round(tst_kp_s * 100.0, 2),
                    "params_k": round(params / 1e3, 2),
                    "checkpoint_mb": round(ckpt_mb, 3),
                    "labeled_latency_ms": lat.get("labeled_pixels_latency_ms_median"),
                    "full_scene_latency_ms": lat.get("full_scene_latency_ms_median"),
                    "best_val_seed": int(best_rec["seed"]),
                }
            )
            for cls_i, (cm_v, cs_v) in enumerate(zip(pc_mean, pc_std), start=1):
                per_class_rows.append(
                    {
                        "model": m,
                        "scene": s,
                        "class_id": cls_i,
                        "test_recall_mean": round(cm_v * 100.0, 2),
                        "test_recall_std": round(cs_v * 100.0, 2),
                    }
                )

        m_entry["equal_scene_macro_val_oa"] = round(float(np.mean(scene_val_oas)), 6)
        m_entry["equal_scene_macro_test_oa"] = round(float(np.mean(scene_test_oas)), 6)
        summary["per_model"][m] = m_entry

    (out_dir / "sota_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "sota_table_main.csv").open("w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(main_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(main_rows)
    with (out_dir / "sota_per_class.csv").open("w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(per_class_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prepared-dir", default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--models", nargs="+", choices=ALL_SOTA_MODELS, default=list(ALL_SOTA_MODELS))
    parser.add_argument("--scenes", nargs="+", choices=NAMES, default=list(NAMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs-patch", type=int, default=100)
    parser.add_argument("--epochs-full", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--infer-batch-size", type=int, default=2048)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        summary = aggregate_results(out_dir, models=args.models, scenes=args.scenes, seeds=args.seeds)
        print(json.dumps({m: summary["per_model"][m]["equal_scene_macro_test_oa"] for m in args.models}, indent=2))
        return

    device = torch.device(args.device)
    prepared_dir = Path(args.prepared_dir).resolve()
    data_root = Path(args.data_root).resolve()

    for scene in args.scenes:
        bundle = load_scene_bundle(scene, prepared_dir, data_root)
        for model_name in args.models:
            best_seed = None
            best_val_oa = -1.0
            best_val_loss = float("inf")
            best_ckpt_path: Optional[Path] = None

            for seed in args.seeds:
                run_json = out_dir / "runs" / model_name / scene / f"seed_{seed}.json"
                ckpt_path = out_dir / "checkpoints" / model_name / scene / f"seed_{seed}.pt"
                if args.resume and run_json.exists() and ckpt_path.exists():
                    rec = json.loads(run_json.read_text(encoding="utf-8"))
                    print(
                        f"[SKIP] {model_name}/{scene}/s{seed} val_oa={rec['val']['oa']*100:.2f}% test_oa={rec['test']['oa']*100:.2f}%",
                        flush=True,
                    )
                else:
                    rec, _ = train_and_evaluate_single(
                        model_name,
                        bundle,
                        seed,
                        device,
                        epochs_patch=args.epochs_patch,
                        epochs_full=args.epochs_full,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        infer_batch_size=args.infer_batch_size,
                        save_ckpt_path=ckpt_path,
                        use_bf16=args.bf16,
                    )
                    run_json.parent.mkdir(parents=True, exist_ok=True)
                    run_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    print(
                        f"[DONE] {model_name}/{scene}/s{seed} ep={rec['best_epoch']}/{rec['epochs']} "
                        f"val_oa={rec['val']['oa']*100:.2f}% test_oa={rec['test']['oa']*100:.2f}% "
                        f"aa={rec['test']['aa']*100:.2f}% kappa={rec['test']['kappa']*100:.2f}% "
                        f"time={rec['train_wall_seconds']:.1f}s",
                        flush=True,
                    )
                if (rec["val"]["oa"] > best_val_oa) or (
                    rec["val"]["oa"] == best_val_oa and rec["val_loss"] < best_val_loss
                ):
                    best_val_oa = rec["val"]["oa"]
                    best_val_loss = rec["val_loss"]
                    best_seed = seed
                    best_ckpt_path = ckpt_path

            # Benchmark real GPU latency & export best-seed full-scene prediction map
            lat_json = out_dir / "latency" / model_name / f"{scene}.json"
            map_path = out_dir / "pred_maps" / f"{scene}_{model_name}_best_s{best_seed}.npy"
            if not (args.resume and lat_json.exists() and map_path.exists()):
                assert best_ckpt_path is not None
                state = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
                lat = benchmark_inference_and_pred_map(
                    model_name,
                    bundle,
                    state,
                    device,
                    infer_batch_size=args.infer_batch_size,
                    save_map_path=map_path,
                )
                lat["best_val_seed"] = int(best_seed)
                lat_json.parent.mkdir(parents=True, exist_ok=True)
                lat_json.write_text(json.dumps(lat, indent=2), encoding="utf-8")
                print(
                    f"[LAT]  {model_name}/{scene} labeled={lat['labeled_pixels_latency_ms_median']:.2f}ms "
                    f"full_scene={lat['full_scene_latency_ms_median']:.2f}ms map={map_path.name}",
                    flush=True,
                )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Auto-aggregate if all requested models & scenes & seeds exist
    if set(args.models) == set(ALL_SOTA_MODELS) and set(args.scenes) == set(NAMES):
        aggregate_results(out_dir, models=ALL_SOTA_MODELS, scenes=NAMES, seeds=args.seeds)


if __name__ == "__main__":
    main()
