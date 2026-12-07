"""WP09 real unknown-class holdout open-set evaluation on HSI spatial tiles.

Strictly isolates held-out unknown classes from source training, min/max
normalization fitting, validation selection, prototype estimation, and threshold
calibration. Unlabeled background pixels (label == 0) are never treated as
unknown classes and are excluded from both known and unknown denominators.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from evaluation.classification_metrics import classification_metrics
from evaluation.open_set import OpenSetScorer, calibrate, evaluate as evaluate_open_set
from loadData.coordinate_observation import coordinate_observation
from loadData.data_read import readWavelengths
from loadData.dataset_registry import DATASETS, inspect_dataset
from loadData.spatial_protocol import forward_partition
from loadData.spatial_tiles import make_tile_plan, tile_slice, validate_tile_plan
from model.checkpoint_io import load_model_checkpoint, save_model_checkpoint
from model.research_config import ResearchConfig, digest
from research_runtime import hash_file, write_json
from scipy.io import loadmat
from train_vca_multidataset import supervised_loss


HEADS = ("fused", "graph", "cnn")
METHODS = ("msp", "energy", "prototype_squared_distance")
DEFAULT_SEEDS = (64, 512, 2048)

SCENE_CLASS_NAMES: Dict[str, Dict[int, str]] = {
    "paviaU": {
        1: "Asphalt",
        2: "Meadows",
        3: "Gravel",
        4: "Trees",
        5: "Painted metal sheets",
        6: "Bare Soil",
        7: "Bitumen",
        8: "Self-Blocking Bricks",
        9: "Shadows",
    },
    "xuzhou": {
        1: "Bareland-1",
        2: "Lakes",
        3: "Coals",
        4: "Cement",
        5: "Crops-1",
        6: "Trees",
        7: "Bareland-2",
        8: "Crops-2",
        9: "Red-tiles",
    },
    "whu-honghu": {
        1: "Red roof",
        2: "Road",
        3: "Bare soil",
        4: "Cotton",
        5: "Cotton firewood",
        6: "Rape",
        7: "Chinese cabbage",
        8: "Pakchoi",
        9: "Cabbage",
        10: "Tuber mustard",
        11: "Brassica parachinensis",
        12: "Brassica chinensis",
        13: "Small Brassica chinensis",
        14: "Lactuca sativa",
        15: "Celtuce",
        16: "Film covered lettuce",
        17: "Romaine lettuce",
        18: "Carrot",
        19: "White radish",
        20: "Garlic sprout",
        21: "Broad bean",
        22: "Tree",
    },
}

# Candidate real held-out unknown classes (tried in priority order if tile geometry requires).
DEFAULT_OPENSET_CANDIDATES: Dict[str, Tuple[Tuple[int, ...], ...]] = {
    "paviaU": ((5, 7), (7, 9), (3, 5), (5,)),
    "xuzhou": ((2, 3), (3, 9), (2, 9), (3,)),
    "whu-honghu": ((1, 2, 18, 22), (5, 10, 15, 22), (15, 16, 17, 22), (18, 22)),
}


@dataclass(frozen=True)
class OpenSetTileSplit:
    """Immutable spatial tile partition with strict unknown-class quarantine."""

    dataset: str
    shape: Tuple[int, int]
    tile_size: int
    gap: int
    split_seed: int
    known_classes: Tuple[int, ...]
    unknown_classes: Tuple[int, ...]
    plan: Dict[str, Any]
    train_tile_ids: Tuple[int, ...]
    cal_tile_ids: Tuple[int, ...]
    eval_tile_ids: Tuple[int, ...]
    split_hash: str


def _tile_histogram(labels: np.ndarray, tile: Dict[str, Any], num_classes: int) -> np.ndarray:
    local = np.asarray(labels[tile_slice(tile)], dtype=np.int64).ravel()
    return np.bincount(local, minlength=num_classes + 1)


def build_openset_tile_split(
    dataset: str,
    labels: np.ndarray,
    unknown_classes: Sequence[int],
    *,
    tile_size: int = 32,
    gap: int = 2,
    split_seed: int = 2026,
    max_pixels_per_split: int = 195_000,
) -> OpenSetTileSplit:
    """Partition spatial tiles so unknown classes never enter train or calibration."""
    if labels.ndim != 2:
        raise ValueError("Expected 2D ground-truth map")
    all_classes = sorted(int(c) for c in np.unique(labels) if int(c) > 0)
    unk = tuple(sorted({int(c) for c in unknown_classes}))
    if not unk or any(c <= 0 or c not in all_classes for c in unk):
        raise ValueError("Unknown classes must be nonempty positive foreground classes")
    known = tuple(c for c in all_classes if c not in unk)
    if len(known) < 2:
        raise ValueError("At least two known classes are required")

    max_cls = max(all_classes)
    plan = make_tile_plan(tuple(int(v) for v in labels.shape), tile_size=tile_size, gap=gap, seed=split_seed)
    tiles = plan["tiles"]
    hists = [_tile_histogram(labels, tile, max_cls) for tile in tiles]

    pure_known: List[int] = []
    unknown_tiles: List[int] = []
    for tid, hist in enumerate(hists):
        unk_cnt = sum(int(hist[u]) for u in unk)
        known_cnt = sum(int(hist[k]) for k in known)
        if unk_cnt > 0:
            unknown_tiles.append(tid)
        elif known_cnt > 0:
            pure_known.append(tid)

    if not unknown_tiles:
        raise ValueError("No tiles contain declared unknown classes")

    rng = np.random.default_rng(split_seed)
    shuffled = [pure_known[i] for i in rng.permutation(len(pure_known))]

    # Map each pure-known tile to its known class counts and total tile pixels.
    def _known_sum(tid: int) -> int:
        return sum(int(hists[tid][k]) for k in known)

    def _tile_pixels(tid: int) -> int:
        y0, y1, x0, x1 = tiles[tid]["box"]
        return int((y1 - y0) * (x1 - x0))

    eval_ids: List[int] = list(unknown_tiles)
    cal_ids: List[int] = []
    train_ids: List[int] = []
    assigned = set(eval_ids)

    # Order known classes rarest-first in pure-known pool for greedy coverage.
    class_freq = {k: sum(1 for tid in shuffled if hists[tid][k] > 0) for k in known}
    rare_order = sorted(known, key=lambda k: (class_freq[k], k))

    def _has_class(tids: Sequence[int], cls_id: int) -> bool:
        return any(hists[tid][cls_id] > 0 for tid in tids)

    def _take_first_with_class(cls_id: int) -> Optional[int]:
        for tid in shuffled:
            if tid not in assigned and hists[tid][cls_id] > 0:
                assigned.add(tid)
                return tid
        return None

    # Guarantee cal, eval, and train each cover every known class.
    for cls_id in rare_order:
        if not _has_class(cal_ids, cls_id):
            picked = _take_first_with_class(cls_id)
            if picked is None:
                raise ValueError(f"Pure-known tiles cannot cover known class {cls_id} in calibration")
            cal_ids.append(picked)
        if not _has_class(eval_ids, cls_id):
            picked = _take_first_with_class(cls_id)
            if picked is None:
                raise ValueError(f"Pure-known tiles cannot cover known class {cls_id} in evaluation")
            eval_ids.append(picked)
        if not _has_class(train_ids, cls_id):
            picked = _take_first_with_class(cls_id)
            if picked is None:
                raise ValueError(f"Pure-known tiles cannot cover known class {cls_id} in training")
            train_ids.append(picked)

    # Distribute remaining pure-known tiles (~55% train, ~20% cal, ~25% eval) respecting pixel bound.
    remaining = [tid for tid in shuffled if tid not in assigned]
    train_px = sum(_known_sum(tid) for tid in train_ids)
    cal_px = sum(_known_sum(tid) for tid in cal_ids)
    eval_total_px = sum(_tile_pixels(tid) for tid in eval_ids)

    for idx, tid in enumerate(remaining):
        mod = idx % 20
        k_cnt = _known_sum(tid)
        t_px = _tile_pixels(tid)
        if mod < 11 and train_px + k_cnt <= max_pixels_per_split:
            train_ids.append(tid)
            train_px += k_cnt
        elif mod < 15 and cal_px + k_cnt <= max_pixels_per_split:
            cal_ids.append(tid)
            cal_px += k_cnt
        elif eval_total_px + t_px <= max_pixels_per_split:
            eval_ids.append(tid)
            eval_total_px += t_px
        elif train_px + k_cnt <= max_pixels_per_split:
            train_ids.append(tid)
            train_px += k_cnt
        elif cal_px + k_cnt <= max_pixels_per_split:
            cal_ids.append(tid)
            cal_px += k_cnt
        elif eval_total_px + t_px <= max_pixels_per_split:
            eval_ids.append(tid)
            eval_total_px += t_px

    split_dict = {
        "dataset": dataset,
        "shape": [int(labels.shape[0]), int(labels.shape[1])],
        "tile_size": tile_size,
        "gap": gap,
        "split_seed": split_seed,
        "known_classes": list(known),
        "unknown_classes": list(unk),
        "plan_hash": plan["plan_hash"],
        "train_tile_ids": sorted(train_ids),
        "cal_tile_ids": sorted(cal_ids),
        "eval_tile_ids": sorted(eval_ids),
    }
    split = OpenSetTileSplit(
        dataset=dataset,
        shape=(int(labels.shape[0]), int(labels.shape[1])),
        tile_size=tile_size,
        gap=gap,
        split_seed=split_seed,
        known_classes=known,
        unknown_classes=unk,
        plan=plan,
        train_tile_ids=tuple(sorted(train_ids)),
        cal_tile_ids=tuple(sorted(cal_ids)),
        eval_tile_ids=tuple(sorted(eval_ids)),
        split_hash=digest(split_dict),
    )
    verify_openset_split(labels, split, max_pixels_per_split=max_pixels_per_split)
    return split


def select_feasible_openset_split(
    dataset: str,
    labels: np.ndarray,
    candidates: Optional[Sequence[Sequence[int]]] = None,
    *,
    tile_sizes: Sequence[int] = (32, 24, 16),
    gap: int = 2,
    split_seed: int = 2026,
    max_pixels_per_split: int = 195_000,
) -> OpenSetTileSplit:
    """Deterministically select the first feasible holdout split from candidate sets."""
    cand_list = candidates or DEFAULT_OPENSET_CANDIDATES[dataset]
    errors: List[str] = []
    for unk in cand_list:
        for tsize in tile_sizes:
            try:
                return build_openset_tile_split(
                    dataset,
                    labels,
                    unk,
                    tile_size=tsize,
                    gap=gap,
                    split_seed=split_seed,
                    max_pixels_per_split=max_pixels_per_split,
                )
            except ValueError as exc:
                errors.append(f"unk={list(unk)} tile={tsize}: {exc}")
    raise ValueError(f"No feasible open-set split for {dataset}: " + "; ".join(errors))


def verify_openset_split(
    labels: np.ndarray,
    split: OpenSetTileSplit,
    *,
    max_pixels_per_split: int = 200_000,
) -> Dict[str, Any]:
    """Assert zero unknown leakage into train/cal, spatial disjointness, and full support."""
    validate_tile_plan(split.plan)
    if tuple(labels.shape) != split.shape:
        raise ValueError("Label map shape differs from split")
    t_set, c_set, e_set = set(split.train_tile_ids), set(split.cal_tile_ids), set(split.eval_tile_ids)
    if (t_set & c_set) or (t_set & e_set) or (c_set & e_set):
        raise ValueError("Train, calibration, and evaluation tile sets must be disjoint")
    if 0 in split.known_classes or 0 in split.unknown_classes:
        raise ValueError("Zero unlabeled background cannot be declared known or unknown")
    if set(split.known_classes) & set(split.unknown_classes):
        raise ValueError("Known and unknown classes must be disjoint")

    tiles = split.plan["tiles"]
    for name, ids in (("train", split.train_tile_ids), ("cal", split.cal_tile_ids)):
        for tid in ids:
            local = np.asarray(labels[tile_slice(tiles[tid])])
            if np.isin(local, split.unknown_classes).any():
                raise ValueError(f"Unknown-class pixel leaked into {name} tile {tid}")

    counts: Dict[str, Dict[int, int]] = {}
    tile_pixels: Dict[str, int] = {}
    for name, ids in (("train", split.train_tile_ids), ("cal", split.cal_tile_ids), ("eval", split.eval_tile_ids)):
        all_vals = np.concatenate([np.asarray(labels[tile_slice(tiles[tid])]).ravel() for tid in ids])
        tile_pixels[name] = int(all_vals.size)
        counts[name] = {c: int((all_vals == c).sum()) for c in (0, *split.known_classes, *split.unknown_classes)}

    for name in ("train", "cal"):
        if any(counts[name][u] != 0 for u in split.unknown_classes):
            raise ValueError(f"Nonzero unknown count in {name}")
        if any(counts[name][k] <= 0 for k in split.known_classes):
            raise ValueError(f"Missing known class in {name}")
        known_n = sum(counts[name][k] for k in split.known_classes)
        if known_n > max_pixels_per_split:
            raise ValueError(f"{name} known count {known_n} exceeds {max_pixels_per_split}")

    if any(counts["eval"][k] <= 0 for k in split.known_classes):
        raise ValueError("Evaluation split missing a known class")
    if any(counts["eval"][u] <= 0 for u in split.unknown_classes):
        raise ValueError("Evaluation split missing an unknown class")
    if tile_pixels["eval"] > max_pixels_per_split:
        raise ValueError(f"Evaluation total tile pixels {tile_pixels['eval']} exceeds {max_pixels_per_split}")

    return {
        "dataset": split.dataset,
        "tile_size": split.tile_size,
        "gap": split.gap,
        "known_classes": list(split.known_classes),
        "unknown_classes": list(split.unknown_classes),
        "tile_counts": {k: len(v) for k, v in (("train", split.train_tile_ids), ("cal", split.cal_tile_ids), ("eval", split.eval_tile_ids))},
        "eval_total_pixels": tile_pixels["eval"],
        "eval_unlabeled_zero": counts["eval"][0],
        "counts": counts,
        "split_hash": split.split_hash,
    }


def fit_openset_statistics(cube: np.ndarray, split: OpenSetTileSplit) -> Dict[str, Any]:
    """Fit per-band min/max ONLY on unknown-free training tiles."""
    if cube.ndim != 3 or tuple(int(v) for v in cube.shape[:2]) != split.shape:
        raise ValueError("Cube shape mismatch")
    tiles = split.plan["tiles"]
    low = high = None
    for tid in split.train_tile_ids:
        values = np.asarray(cube[tile_slice(tiles[tid])], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite training observation")
        a, b = values.min(axis=(0, 1)), values.max(axis=(0, 1))
        low = a if low is None else np.minimum(low, a)
        high = b if high is None else np.maximum(high, b)
    stats = {
        "schema_version": 1,
        "split_hash": split.split_hash,
        "fit_partition": "train",
        "minimum": low.tolist(),
        "maximum": high.tolist(),
    }
    stats["statistics_hash"] = digest(stats)
    return stats


def observe_openset_tile(
    cube: np.ndarray,
    split: OpenSetTileSplit,
    stats: Dict[str, Any],
    tile_id: int,
    partition: str,
    *,
    coordinate_mode: str = "relative",
):
    """Build normalized PartitionObservation for a single tile without target leakage."""
    from loadData.spatial_protocol import PartitionObservation

    tile = split.plan["tiles"][tile_id]
    lo = np.asarray(stats["minimum"], dtype=np.float32)
    hi = np.asarray(stats["maximum"], dtype=np.float32)
    values = np.array(cube[tile_slice(tile)], dtype=np.float32, copy=True)
    values = (values - lo) / np.where(hi > lo, hi - lo, np.float32(1.0))
    y0, y1, x0, x1 = tile["box"]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    coordinates = np.stack(
        (yy / max(split.shape[0] - 1, 1), xx / max(split.shape[1] - 1, 1)),
        axis=-1,
    ).astype(np.float32)
    ids = yy * split.shape[1] + xx
    for arr in (values, coordinates, ids):
        arr.setflags(write=False)
    obs = PartitionObservation(partition, values, coordinates, ids, split.plan["plan_hash"])
    return coordinate_observation(obs, coordinate_mode)


def _known_column_map(known_classes: Tuple[int, ...]) -> Dict[int, int]:
    return {cid: idx for idx, cid in enumerate(known_classes)}


def _build_research_config(
    dataset: str,
    seed: int,
    device: str,
    *,
    epochs: int = 120,
    steps_per_epoch: int = 4,
    val_interval: int = 10,
    lr: float = 3e-4,
    head_lr: float = 1.5e-3,
) -> ResearchConfig:
    return ResearchConfig.from_dict(
        {
            "name": f"wp09_openset_{dataset}_s{seed}",
            "device": device,
            "model": {
                "graph_mode": "learned",
                "latent_channels": 128,
                "adapter_embed_dim": 64,
                "norm_type": "group_norm",
                "region_residual_mode": "none",
                "alph": 0.8,
            },
            "loss": {
                "cnn_loss_weight": 1.0,
                "graph_branch_loss_weight": 1.0,
                "balanced": True,
            },
            "training": {
                "epochs": epochs,
                "steps_per_epoch": steps_per_epoch,
                "val_interval": val_interval,
                "seed": seed,
                "lr": lr,
                "head_lr": head_lr,
                "weight_decay": 1e-3,
                "primary_checkpoint": "macro_oa",
                "eval_checkpoint": "primary",
            },
            "data": {"datasets": [dataset]},
        }
    )


@torch.no_grad()
def _eval_known_tiles(
    model,
    cube: np.ndarray,
    labels: np.ndarray,
    split: OpenSetTileSplit,
    stats: Dict[str, Any],
    tile_ids: Tuple[int, ...],
    wave: np.ndarray,
    scale: int,
) -> Dict[str, Any]:
    """Evaluate closed-set known metrics on pure-known validation tiles."""
    model.eval()
    col_map = _known_column_map(split.known_classes)
    num_known = len(split.known_classes)
    confusion = np.zeros((num_known, num_known), dtype=np.int64)
    nll = 0.0
    tiles = split.plan["tiles"]
    for tid in tile_ids:
        obs = observe_openset_tile(cube, split, stats, tid, "val")
        probs = forward_partition(model, split.dataset, obs, wave, scale)[0].cpu().numpy()
        local = np.asarray(labels[tile_slice(tiles[tid])], dtype=np.int64).ravel()
        valid = local > 0
        if not valid.any():
            continue
        truth = np.array([col_map[int(v)] for v in local[valid]], dtype=np.int64)
        pred = probs[valid].argmax(axis=1)
        confusion += np.bincount(truth * num_known + pred, minlength=num_known * num_known).reshape(
            num_known, num_known
        )
        nll -= float(np.log(np.maximum(probs[valid, truth], 1e-8)).sum())
    support = confusion.sum(axis=1)
    total = int(support.sum())
    oa = float(np.trace(confusion) / max(1, total))
    aa = float(np.mean(np.diag(confusion)[support > 0] / support[support > 0]))
    return {"oa": oa, "aa": aa, "nll": nll / max(1, total), "count": total}


def train_openset_source(
    cube: np.ndarray,
    labels: np.ndarray,
    wave: np.ndarray,
    split: OpenSetTileSplit,
    stats: Dict[str, Any],
    *,
    seed: int,
    device: str,
    out_dir: Path,
    epochs: int = 120,
    steps_per_epoch: int = 4,
    val_interval: int = 10,
    lr: float = 3e-4,
    head_lr: float = 1.5e-3,
) -> Tuple[Path, Dict[str, Any]]:
    """Train source model strictly on unknown-free train tiles; select on cal tiles."""
    verify_openset_split(labels, split)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model.pt"
    receipt_path = out_dir / "source_receipt.json"
    if ckpt_path.exists() and receipt_path.exists():
        return ckpt_path, json.loads(receipt_path.read_text(encoding="utf-8"))

    cfg = _build_research_config(
        split.dataset,
        seed,
        device,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        val_interval=val_interval,
        lr=lr,
        head_lr=head_lr,
    )
    num_known = len(split.known_classes)
    col_map = _known_column_map(split.known_classes)
    scale = cfg.data.pavia_superpixel_scale if split.dataset == "paviaU" else cfg.data.superpixel_scale
    tiles = split.plan["tiles"]
    train_tiles = [
        tid for tid in split.train_tile_ids
        if np.isin(labels[tile_slice(tiles[tid])], split.known_classes).any()
    ]

    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = cfg.build_model({split.dataset: num_known}).to(device)
    model.backbone.adapter.cache_attention = False
    heads = list(model.heads.parameters()) + list(model.hgnn_heads.parameters()) + list(model.cnn_heads.parameters())
    optimizer = torch.optim.Adam(
        [{"params": model.backbone.parameters(), "lr": cfg.training.lr}, {"params": heads, "lr": cfg.training.head_lr}],
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)
    rng = np.random.default_rng(seed)

    best_oa = -1.0
    best_step = 0
    updates = 0
    history = []
    l_cfg = cfg.loss
    g_weights = {
        "compactness": l_cfg.graph_compactness_weight,
        "entropy": l_cfg.graph_entropy_weight,
        "balance": l_cfg.graph_balance_weight,
    }

    for epoch in range(epochs + 1):
        for _ in range(steps_per_epoch):
            tid = train_tiles[int(rng.integers(len(train_tiles)))]
            obs = observe_openset_tile(cube, split, stats, tid, "train")
            model.train()
            optimizer.zero_grad()
            outputs = forward_partition(model, split.dataset, obs, wave, scale)
            local = np.asarray(labels[tile_slice(tiles[tid])], dtype=np.int64).ravel()
            if np.isin(local, split.unknown_classes).any():
                raise AssertionError("Unknown pixel reached training step")
            mapped = np.array([col_map.get(int(v), -1) for v in local], dtype=np.int64)
            valid = torch.as_tensor(mapped >= 0, device=device)
            mask = valid[:, None].expand(-1, num_known)
            idx_t = torch.as_tensor(np.maximum(mapped, 0), device=device, dtype=torch.long)
            onehot = torch.nn.functional.one_hot(idx_t, num_known).float() * mask
            loss = supervised_loss(
                outputs,
                {"train_gt_onehot": onehot, "train_label_mask": mask.float()},
                "train",
                class_balance=l_cfg.balanced,
                cnn_loss_weight=l_cfg.cnn_loss_weight,
                graph_branch_loss_weight=l_cfg.graph_branch_loss_weight,
                graph_loss_weights=g_weights,
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss in open-set source training")
            loss.backward()
            optimizer.step()
            updates += 1

        if epoch % val_interval == 0 or epoch == epochs:
            val = _eval_known_tiles(model, cube, labels, split, stats, split.cal_tile_ids, wave, scale)
            scheduler.step(val["nll"])
            history.append({"epoch": epoch, "updates": updates, **val})
            if val["oa"] > best_oa:
                best_oa = val["oa"]
                best_step = updates
                model.training_config = {
                    "split_hash": split.split_hash,
                    "statistics_hash": stats["statistics_hash"],
                    "known_classes": list(split.known_classes),
                    "unknown_classes": list(split.unknown_classes),
                    "selected_step": best_step,
                    "superpixel_scale": scale,
                }
                save_model_checkpoint(model, ckpt_path)

    receipt = {
        "dataset": split.dataset,
        "seed": seed,
        "updates": updates,
        "selected_step": best_step,
        "best_cal_oa": best_oa,
        "split_hash": split.split_hash,
        "statistics_hash": stats["statistics_hash"],
        "checkpoint_sha256": hash_file(ckpt_path),
        "unknown_training_excluded": True,
        "eval_tiles_accessed": 0,
        "history": history,
    }
    write_json(receipt_path, receipt)
    return ckpt_path, receipt


@torch.no_grad()
def extract_split_representations(
    model,
    cube: np.ndarray,
    labels: np.ndarray,
    wave: np.ndarray,
    split: OpenSetTileSplit,
    stats: Dict[str, Any],
    tile_ids: Tuple[int, ...],
    *,
    partition: str,
    scale: int,
    known_only: bool,
) -> Dict[str, Any]:
    """Extract penultimate 64-d features and raw logits on a disjoint tile partition."""
    model.eval()
    model.backbone.adapter.cache_attention = False
    model.backbone.adapter.clear_attention_cache()
    device = next(model.parameters()).device
    wave_t = torch.as_tensor(wave, device=device)
    tiles = split.plan["tiles"]

    feats: Dict[str, List[np.ndarray]] = {h: [] for h in HEADS}
    logits: Dict[str, List[np.ndarray]] = {h: [] for h in HEADS}
    lbls: List[np.ndarray] = []
    sids: List[str] = []

    for tid in tile_ids:
        obs = observe_openset_tile(cube, split, stats, tid, partition)
        x_t = torch.tensor(np.concatenate((obs.spectral, obs.coordinates), axis=-1), device=device)
        f_tup = model.backbone.forward_features(
            x_t, wavelengths=wave_t, dataset_name=split.dataset, superpixel_scale=scale
        )
        z_tup = model.predict_features(split.dataset, *f_tup, return_logits=True)
        local = np.asarray(labels[tile_slice(tiles[tid])], dtype=np.int64).ravel()
        gids = obs.global_ids.ravel()
        sel = np.isin(local, split.known_classes) if known_only else np.ones(local.shape, dtype=bool)
        if not sel.any():
            continue
        for h, f_mat, z_mat in zip(HEADS, f_tup, z_tup, strict=True):
            feats[h].append(f_mat.cpu().numpy()[sel])
            logits[h].append(z_mat.cpu().numpy()[sel])
        lbls.append(local[sel])
        for gid in gids[sel]:
            r, c = divmod(int(gid), split.shape[1])
            sids.append(f"{split.dataset}:{r}:{c}")

    out: Dict[str, Any] = {
        "labels": np.concatenate(lbls, axis=0),
        "sample_ids": sids,
    }
    for h in HEADS:
        out[f"features_{h}"] = np.concatenate(feats[h], axis=0)
        out[f"logits_{h}"] = np.concatenate(logits[h], axis=0)
    return out


def evaluate_openset_checkpoint(
    ckpt_path: Path,
    cube: np.ndarray,
    labels: np.ndarray,
    wave: np.ndarray,
    split: OpenSetTileSplit,
    stats: Dict[str, Any],
    *,
    device: str = "cpu",
    known_coverage: float = 0.95,
    temperature: float = 1.0,
) -> Dict[str, Any]:
    """Run MSP, Energy, and Prototype scoring using frozen source calibration."""
    verify_openset_split(labels, split)
    model = load_model_checkpoint(ckpt_path, device)
    model_sha = hash_file(ckpt_path)
    scale = int(model.training_config.get("superpixel_scale", 50 if split.dataset == "paviaU" else 100))

    src = extract_split_representations(
        model, cube, labels, wave, split, stats, split.train_tile_ids, partition="train", scale=scale, known_only=True
    )
    cal = extract_split_representations(
        model, cube, labels, wave, split, stats, split.cal_tile_ids, partition="val", scale=scale, known_only=True
    )
    evl = extract_split_representations(
        model, cube, labels, wave, split, stats, split.eval_tile_ids, partition="test", scale=scale, known_only=False
    )

    class_names = SCENE_CLASS_NAMES.get(split.dataset, {})
    known_meta = [{"id": cid, "name": class_names.get(cid, f"class-{cid}")} for cid in split.known_classes]
    unknown_meta = [{"id": cid, "name": class_names.get(cid, f"class-{cid}")} for cid in split.unknown_classes]
    src_prov = digest({"split_hash": split.split_hash, "role": "source_train"})
    cal_prov = digest({"split_hash": split.split_hash, "role": "source_validation"})

    eval_labels = evl["labels"]
    known_mask = np.isin(eval_labels, split.known_classes)
    unknown_mask = np.isin(eval_labels, split.unknown_classes)
    expected_zero = int((eval_labels == 0).sum())
    if int((known_mask | unknown_mask | (eval_labels == 0)).sum()) != len(eval_labels):
        raise ValueError("Unexpected semantic label outside known/unknown/zero")

    rows: List[Dict[str, Any]] = []
    known_arr = np.asarray(split.known_classes, dtype=np.int64)

    for head in HEADS:
        # Closed-set baseline on known eval pixels before any open-set rejection.
        closed_logits = evl[f"logits_{head}"][known_mask]
        closed_pred = known_arr[closed_logits.argmax(axis=1)]
        closed_truth = eval_labels[known_mask]
        closed_m = classification_metrics(closed_truth, closed_pred, list(split.known_classes))
        closed_correct = closed_pred == closed_truth

        for method in METHODS:
            proto = method == "prototype_squared_distance"
            kind = "features" if proto else "raw_logits"
            key = f"{'features' if proto else 'logits'}_{head}"
            extras = (
                {
                    "source_features": src[key],
                    "source_labels": src["labels"],
                    "source_ids": src["sample_ids"],
                    "source_role": "source_train",
                    "source_provenance": src_prov,
                }
                if proto
                else {}
            )
            scorer = OpenSetScorer.freeze(
                method,
                known_meta,
                unknown_meta,
                model_sha256=model_sha,
                representation=f"M8/{head}/64",
                temperature=1 if proto else temperature,
                **extras,
            )
            cal_obj, cal_sha = calibrate(
                scorer,
                cal[key],
                cal["labels"],
                cal["sample_ids"],
                input_kind=kind,
                role="source_validation",
                provenance_sha256=cal_prov,
                known_coverage=known_coverage,
            )
            report = evaluate_open_set(
                scorer,
                cal_obj,
                cal_sha,
                evl[key],
                eval_labels,
                evl["sample_ids"],
                input_kind=kind,
            )
            if report["unlabeled_excluded"] != expected_zero:
                raise AssertionError("Unlabeled zero background count mismatch")

            scores, _ = scorer.score(evl[key], input_kind=kind)
            rejected_known = scores[known_mask] > cal_obj["threshold"]
            known_frr = float(np.mean(rejected_known))
            correct_frr = float(np.mean(rejected_known[closed_correct])) if closed_correct.any() else 0.0

            osstar = float(report["osstar_class_macro_recall"])
            open_f1 = float(report["known_macro_f1"])
            ur = float(report["unknown_sample_recall"])
            hos = float(report["hos"])
            auroc = float(report["detection"]["auroc"])
            fpr95 = float(report["detection"]["fpr95"])

            rows.append(
                {
                    "dataset": split.dataset,
                    "head": head,
                    "method": method,
                    "known_coverage_target": known_coverage,
                    "empirical_cal_coverage": float(cal_obj["empirical_known_coverage"]),
                    "threshold": float(cal_obj["threshold"]),
                    "known_macro_f1_pct": 100.0 * open_f1,
                    "osstar_pct": 100.0 * osstar,
                    "unknown_recall_pct": 100.0 * ur,
                    "hos_pct": 100.0 * hos,
                    "auroc_pct": 100.0 * auroc,
                    "fpr95_pct": 100.0 * fpr95,
                    "closed_oa_pct": 100.0 * float(closed_m["oa"]),
                    "closed_aa_pct": 100.0 * float(closed_m["aa"]),
                    "closed_macro_f1_pct": 100.0 * float(closed_m["macro_f1"]),
                    "closed_kappa_pct": 100.0 * float(closed_m["kappa"]) if closed_m["kappa"] is not None else 0.0,
                    "known_false_rejection_pct": 100.0 * known_frr,
                    "correct_known_rejection_pct": 100.0 * correct_frr,
                    "osstar_drop_pp": 100.0 * (float(closed_m["aa"]) - osstar),
                    "macro_f1_drop_pp": 100.0 * (float(closed_m["macro_f1"]) - open_f1),
                    "known_eval_count": int(known_mask.sum()),
                    "unknown_eval_count": int(unknown_mask.sum()),
                    "unlabeled_zero_excluded": expected_zero,
                    "unknown_per_class": report["unknown_per_class"],
                    "known_per_class": report["known_per_class"],
                }
            )

    return {
        "dataset": split.dataset,
        "checkpoint_sha256": model_sha,
        "split_hash": split.split_hash,
        "statistics_hash": stats["statistics_hash"],
        "known_classes": list(split.known_classes),
        "unknown_classes": list(split.unknown_classes),
        "rows": rows,
    }


def aggregate_openset_rows(per_seed_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate 3-seed open-set & closed-set stability metrics per dataset/head/method."""
    metric_keys = (
        "known_macro_f1_pct",
        "osstar_pct",
        "unknown_recall_pct",
        "hos_pct",
        "auroc_pct",
        "fpr95_pct",
        "closed_oa_pct",
        "closed_aa_pct",
        "closed_macro_f1_pct",
        "known_false_rejection_pct",
        "osstar_drop_pp",
        "macro_f1_drop_pp",
    )
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for row in per_seed_rows:
        grouped.setdefault((row["dataset"], row["head"], row["method"]), []).append(row)

    summary: List[Dict[str, Any]] = []
    for (ds, head, method), items in sorted(grouped.items()):
        entry: Dict[str, Any] = {
            "dataset": ds,
            "head": head,
            "method": method,
            "n_seeds": len(items),
            "known_eval_count": items[0]["known_eval_count"],
            "unknown_eval_count": items[0]["unknown_eval_count"],
            "unlabeled_zero_excluded": items[0]["unlabeled_zero_excluded"],
        }
        for key in metric_keys:
            vals = np.asarray([float(it[key]) for it in items], dtype=np.float64)
            entry[f"{key}_mean"] = float(vals.mean())
            entry[f"{key}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary.append(entry)
    return summary


def load_real_scene(data_root: Path, dataset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read-only loader for real HSI cubes, ground truth, and physical wavelengths."""
    rec, labels = inspect_dataset(data_root, dataset)
    _, key, _, _ = DATASETS[dataset]
    img_path = Path(data_root) / rec["image_path"]
    cube = loadmat(img_path, variable_names=[key])[key] if key else np.load(img_path, mmap_mode="r", allow_pickle=False)
    wave, _ = readWavelengths(dataset, int(cube.shape[2]))
    return np.asarray(cube), np.asarray(labels, dtype=np.int64), np.asarray(wave, dtype=np.float32)
