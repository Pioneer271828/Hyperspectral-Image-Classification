"""WP09 real cross-scene TTA stream order and forgetting evaluation.

Implements strict predict-then-adapt evaluation with zero target labels across
real multi-sensor HSI streams (PaviaU, Xuzhou, WHU-Hi-HongHu) sharing four
land-cover classes. Evaluates Frozen, Stat(AdaBN), Affine, and Adapter under
per-scene reset vs continual cross-scene streams in forward and reverse orders.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from evaluate_tta import HEADS, MODES, _Session, _fingerprint, _observation
from evaluation.classification_metrics import classification_metrics
from evaluation.wp09_real_openset import DEFAULT_SEEDS, load_real_scene
from loadData.coordinate_observation import coordinate_observation
from loadData.spatial_protocol import forward_partition
from loadData.spatial_tiles import make_tile_plan, tile_slice, validate_tile_plan
from model.checkpoint_io import load_model_checkpoint, save_model_checkpoint
from model.research_config import ResearchConfig, digest
from research_runtime import hash_file, write_json
from train_vca_multidataset import supervised_loss


TASK_NAME = "shared_landcover"
SCENES_FORWARD = ("paviaU", "xuzhou", "whu-honghu")
SHARED_CLASSES: Tuple[Tuple[int, str], ...] = (
    (1, "Trees"),
    (2, "Bare Soil"),
    (3, "Impervious Built-up"),
    (4, "Meadows/Crops"),
)
SHARED_CLASS_IDS: Tuple[int, ...] = tuple(cid for cid, _ in SHARED_CLASSES)

SCENE_TO_SHARED: Dict[str, Dict[int, int]] = {
    "paviaU": {4: 1, 6: 2, 1: 3, 7: 3, 8: 3, 2: 4},
    "xuzhou": {6: 1, 1: 2, 7: 2, 4: 3, 9: 3, 5: 4, 8: 4},
    "whu-honghu": {22: 1, 3: 2, 1: 3, 2: 3, **{c: 4 for c in range(4, 22)}},
}


@dataclass(frozen=True)
class TTASceneSplit:
    """Spatially disjoint train/val/test tile split for a shared-class TTA scene."""

    dataset: str
    shape: Tuple[int, int]
    tile_size: int
    gap: int
    split_seed: int
    class_ids: Tuple[int, ...]
    plan: Dict[str, Any]
    train_tile_ids: Tuple[int, ...]
    val_tile_ids: Tuple[int, ...]
    test_tile_ids: Tuple[int, ...]
    stream_tile_ids: Tuple[int, ...]
    split_hash: str


def remap_shared_labels(labels: np.ndarray, dataset: str) -> np.ndarray:
    """Map raw scene labels to shared 1..4 taxonomy (0 = unlabeled/unmapped)."""
    if dataset not in SCENE_TO_SHARED:
        raise ValueError(f"Unsupported TTA dataset: {dataset}")
    mapping = SCENE_TO_SHARED[dataset]
    out = np.zeros(labels.shape, dtype=np.int64)
    for src_id, dst_id in mapping.items():
        out[labels == src_id] = dst_id
    return out


def build_tta_scene_split(
    dataset: str,
    shared_labels: np.ndarray,
    *,
    tile_size: int = 32,
    gap: int = 2,
    split_seed: int = 2026,
    max_stream_tiles: int = 24,
) -> TTASceneSplit:
    """Build spatially disjoint train/val/test tiles covering all shared classes."""
    if shared_labels.ndim != 2:
        raise ValueError("Expected 2D shared label map")
    plan = make_tile_plan(tuple(int(v) for v in shared_labels.shape), tile_size=tile_size, gap=gap, seed=split_seed)
    tiles = plan["tiles"]
    max_cls = max(SHARED_CLASS_IDS)
    hists = [
        np.bincount(np.asarray(shared_labels[tile_slice(t)], dtype=np.int64).ravel(), minlength=max_cls + 1)
        for t in tiles
    ]
    nonempty = [tid for tid, h in enumerate(hists) if int(sum(h[c] for c in SHARED_CLASS_IDS)) > 0]
    rng = np.random.default_rng(split_seed)
    shuffled = [nonempty[i] for i in rng.permutation(len(nonempty))]

    train_ids: List[int] = []
    val_ids: List[int] = []
    test_ids: List[int] = []
    assigned = set()

    rare_order = sorted(
        SHARED_CLASS_IDS,
        key=lambda c: (sum(1 for tid in shuffled if hists[tid][c] > 0), c),
    )

    def _has(tids: Sequence[int], cls_id: int) -> bool:
        return any(hists[tid][cls_id] > 0 for tid in tids)

    def _take(cls_id: int) -> int:
        for tid in shuffled:
            if tid not in assigned and hists[tid][cls_id] > 0:
                assigned.add(tid)
                return tid
        raise ValueError(f"{dataset} cannot cover shared class {cls_id} across disjoint tiles")

    for cid in rare_order:
        if not _has(val_ids, cid):
            val_ids.append(_take(cid))
        if not _has(test_ids, cid):
            test_ids.append(_take(cid))
        if not _has(train_ids, cid):
            train_ids.append(_take(cid))

    remaining = [tid for tid in shuffled if tid not in assigned]
    for idx, tid in enumerate(remaining):
        mod = idx % 10
        if mod < 6:
            train_ids.append(tid)
        elif mod < 8:
            val_ids.append(tid)
        else:
            test_ids.append(tid)

    # Order test tiles deterministically and cap stream length equally per scene
    # while still covering every shared class in the stream subset.
    ordered_test = [tid for tid in shuffled if tid in set(test_ids)]
    if len(ordered_test) <= max_stream_tiles:
        stream_ids = ordered_test
    else:
        chosen: List[int] = []
        chosen_set = set()
        for cid in rare_order:
            if not _has(chosen, cid):
                for tid in ordered_test:
                    if tid not in chosen_set and hists[tid][cid] > 0:
                        chosen.append(tid)
                        chosen_set.add(tid)
                        break
        for tid in ordered_test:
            if len(chosen) >= max_stream_tiles:
                break
            if tid not in chosen_set:
                chosen.append(tid)
                chosen_set.add(tid)
        stream_ids = chosen

    split_meta = {
        "dataset": dataset,
        "shape": [int(shared_labels.shape[0]), int(shared_labels.shape[1])],
        "tile_size": tile_size,
        "gap": gap,
        "split_seed": split_seed,
        "plan_hash": plan["plan_hash"],
        "train_tile_ids": sorted(train_ids),
        "val_tile_ids": sorted(val_ids),
        "test_tile_ids": sorted(test_ids),
        "stream_tile_ids": list(stream_ids),
    }
    split = TTASceneSplit(
        dataset=dataset,
        shape=(int(shared_labels.shape[0]), int(shared_labels.shape[1])),
        tile_size=tile_size,
        gap=gap,
        split_seed=split_seed,
        class_ids=SHARED_CLASS_IDS,
        plan=plan,
        train_tile_ids=tuple(sorted(train_ids)),
        val_tile_ids=tuple(sorted(val_ids)),
        test_tile_ids=tuple(sorted(test_ids)),
        stream_tile_ids=tuple(stream_ids),
        split_hash=digest(split_meta),
    )
    verify_tta_scene_split(shared_labels, split)
    return split


def verify_tta_scene_split(shared_labels: np.ndarray, split: TTASceneSplit) -> Dict[str, Any]:
    """Verify spatial disjointness and full shared-class support."""
    validate_tile_plan(split.plan)
    tr, va, te = set(split.train_tile_ids), set(split.val_tile_ids), set(split.test_tile_ids)
    if (tr & va) or (tr & te) or (va & te):
        raise ValueError(f"{split.dataset}: train/val/test tile splits overlap")
    if not set(split.stream_tile_ids) <= te:
        raise ValueError(f"{split.dataset}: stream tiles must be a subset of held-out test tiles")
    tiles = split.plan["tiles"]
    counts = {}
    for name, ids in (("train", split.train_tile_ids), ("val", split.val_tile_ids),
                      ("test", split.test_tile_ids), ("stream", split.stream_tile_ids)):
        vals = np.concatenate([np.asarray(shared_labels[tile_slice(tiles[tid])]).ravel() for tid in ids])
        counts[name] = {c: int((vals == c).sum()) for c in (0, *SHARED_CLASS_IDS)}
        if any(counts[name][c] <= 0 for c in SHARED_CLASS_IDS):
            raise ValueError(f"{split.dataset} {name} split missing a shared class: {counts[name]}")
    return {
        "dataset": split.dataset,
        "tile_counts": {"train": len(tr), "val": len(va), "test": len(te), "stream": len(split.stream_tile_ids)},
        "counts": counts,
        "split_hash": split.split_hash,
    }


def fit_tta_statistics(cube: np.ndarray, split: TTASceneSplit) -> Dict[str, Any]:
    """Fit per-band min/max ONLY on train tiles of a scene."""
    tiles = split.plan["tiles"]
    low = high = None
    for tid in split.train_tile_ids:
        vals = np.asarray(cube[tile_slice(tiles[tid])], dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError("Nonfinite training pixels")
        a, b = vals.min(axis=(0, 1)), vals.max(axis=(0, 1))
        low = a if low is None else np.minimum(low, a)
        high = b if high is None else np.maximum(high, b)
    stats = {
        "schema_version": 1,
        "dataset": split.dataset,
        "split_hash": split.split_hash,
        "fit_partition": "train",
        "minimum": low.tolist(),
        "maximum": high.tolist(),
    }
    stats["statistics_hash"] = digest(stats)
    return stats


def make_tta_frame(
    cube: np.ndarray,
    wave: np.ndarray,
    split: TTASceneSplit,
    stats: Dict[str, Any],
    tile_id: int,
    *,
    coordinate_mode: str = "relative",
) -> Dict[str, np.ndarray]:
    """Create label-free FP32 frame payload strictly matching evaluate_tta._observation."""
    from loadData.spatial_protocol import PartitionObservation

    tile = split.plan["tiles"][tile_id]
    lo = np.asarray(stats["minimum"], dtype=np.float32)
    hi = np.asarray(stats["maximum"], dtype=np.float32)
    spectral = np.array(cube[tile_slice(tile)], dtype=np.float32, copy=True)
    spectral = ((spectral - lo) / np.where(hi > lo, hi - lo, np.float32(1.0))).astype(np.float32)
    y0, y1, x0, x1 = tile["box"]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    coords = np.stack(
        (yy / max(split.shape[0] - 1, 1), xx / max(split.shape[1] - 1, 1)),
        axis=-1,
    ).astype(np.float32)
    ids = yy * split.shape[1] + xx
    obs = coordinate_observation(
        PartitionObservation("test", spectral, coords, ids, split.plan["plan_hash"]),
        coordinate_mode,
    )
    return {
        "spectral": np.array(obs.spectral, dtype=np.float32, copy=True),
        "coordinates": np.array(obs.coordinates, dtype=np.float32, copy=True),
        "wavelengths_nm": np.array(wave, dtype=np.float32, copy=True),
    }


def _build_tta_source_config(
    seed: int,
    device: str,
    *,
    epochs: int = 120,
    steps_per_epoch: int = 6,
    val_interval: int = 10,
) -> ResearchConfig:
    return ResearchConfig.from_dict(
        {
            "name": f"wp09_tta_shared_source_s{seed}",
            "device": device,
            "model": {
                "graph_mode": "learned",
                "latent_channels": 128,
                "adapter_embed_dim": 64,
                "norm_type": "domain_bn",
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
                "lr": 5e-5,
                "head_lr": 5e-4,
                "weight_decay": 1e-3,
                "primary_checkpoint": "macro_oa",
                "eval_checkpoint": "primary",
            },
            "data": {"datasets": [TASK_NAME]},
        }
    )


@torch.no_grad()
def _eval_tta_val(
    model,
    scene_packs: Dict[str, Dict[str, Any]],
    scale: int,
    device: str,
) -> Dict[str, Any]:
    model.eval()
    per_scene_oa = {}
    total_nll = 0.0
    total_count = 0
    for ds, pack in scene_packs.items():
        split: TTASceneSplit = pack["split"]
        labels = pack["shared_labels"]
        tiles = split.plan["tiles"]
        correct = 0
        count = 0
        for tid in split.val_tile_ids:
            frame = make_tta_frame(pack["cube"], pack["wave"], split, pack["stats"], tid)
            x_t, w_t = _observation(frame, device)
            probs = model(TASK_NAME, x_t, wavelengths=w_t, superpixel_scale=scale, wavelength_unit="nm")[0].cpu().numpy()
            local = np.asarray(labels[tile_slice(tiles[tid])], dtype=np.int64).ravel()
            valid = local > 0
            if not valid.any():
                continue
            truth = local[valid] - 1
            pred = probs[valid].argmax(axis=1)
            correct += int((pred == truth).sum())
            count += int(valid.sum())
            total_nll -= float(np.log(np.maximum(probs[valid, truth], 1e-8)).sum())
            total_count += int(valid.sum())
        per_scene_oa[ds] = correct / max(1, count)
    return {
        "macro_oa": float(np.mean(list(per_scene_oa.values()))),
        "per_scene_oa": per_scene_oa,
        "nll": total_nll / max(1, total_count),
    }


def train_tta_source(
    scene_packs: Dict[str, Dict[str, Any]],
    *,
    seed: int,
    device: str,
    out_dir: Path,
    epochs: int = 120,
    steps_per_epoch: int = 6,
    val_interval: int = 10,
    scale: int = 50,
) -> Tuple[Path, Dict[str, Any]]:
    """Train a shared-class BatchNorm source model strictly on train tiles."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model.pt"
    receipt_path = out_dir / "source_receipt.json"
    if ckpt_path.exists() and receipt_path.exists():
        return ckpt_path, json.loads(receipt_path.read_text(encoding="utf-8"))

    cfg = _build_tta_source_config(
        seed, device, epochs=epochs, steps_per_epoch=steps_per_epoch, val_interval=val_interval
    )
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = cfg.build_model({TASK_NAME: len(SHARED_CLASS_IDS)}).to(device)
    model.backbone.adapter.cache_attention = False

    heads = list(model.heads.parameters()) + list(model.hgnn_heads.parameters()) + list(model.cnn_heads.parameters())
    optimizer = torch.optim.Adam(
        [{"params": model.backbone.parameters(), "lr": cfg.training.lr}, {"params": heads, "lr": cfg.training.head_lr}],
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)
    rng = np.random.default_rng(seed)

    scenes = sorted(scene_packs.keys())
    train_pools = {
        ds: [
            tid for tid in scene_packs[ds]["split"].train_tile_ids
            if (scene_packs[ds]["shared_labels"][tile_slice(scene_packs[ds]["split"].plan["tiles"][tid])] > 0).any()
        ]
        for ds in scenes
    }

    best_macro_oa = -1.0
    best_step = 0
    updates = 0
    history = []
    l_cfg = cfg.loss
    g_weights = {
        "compactness": l_cfg.graph_compactness_weight,
        "entropy": l_cfg.graph_entropy_weight,
        "balance": l_cfg.graph_balance_weight,
    }
    num_classes = len(SHARED_CLASS_IDS)

    for epoch in range(epochs + 1):
        for step_idx in range(steps_per_epoch):
            ds = scenes[(updates) % len(scenes)]
            pack = scene_packs[ds]
            split: TTASceneSplit = pack["split"]
            tid = train_pools[ds][int(rng.integers(len(train_pools[ds])))]
            frame = make_tta_frame(pack["cube"], pack["wave"], split, pack["stats"], tid)
            x_t, w_t = _observation(frame, device)
            model.train()
            optimizer.zero_grad()
            outputs = model(TASK_NAME, x_t, wavelengths=w_t, superpixel_scale=scale, wavelength_unit="nm", return_graph_info=True)
            local = np.asarray(pack["shared_labels"][tile_slice(split.plan["tiles"][tid])], dtype=np.int64).ravel()
            local_t = torch.as_tensor(local, device=device, dtype=torch.long)
            mask = (local_t > 0)[:, None].expand(-1, num_classes)
            onehot = torch.nn.functional.one_hot((local_t - 1).clamp_min(0), num_classes).float() * mask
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
                raise ValueError("Nonfinite training loss in TTA source training")
            loss.backward()
            optimizer.step()
            updates += 1

        if epoch % val_interval == 0 or epoch == epochs:
            val = _eval_tta_val(model, scene_packs, scale, device)
            scheduler.step(val["nll"])
            history.append({"epoch": epoch, "updates": updates, **val})
            if val["macro_oa"] > best_macro_oa:
                best_macro_oa = val["macro_oa"]
                best_step = updates
                model.training_config = {
                    "task": TASK_NAME,
                    "class_ids": list(SHARED_CLASS_IDS),
                    "scenes": scenes,
                    "split_hashes": {ds: scene_packs[ds]["split"].split_hash for ds in scenes},
                    "statistics_hashes": {ds: scene_packs[ds]["stats"]["statistics_hash"] for ds in scenes},
                    "selected_step": best_step,
                    "superpixel_scale": scale,
                }
                save_model_checkpoint(model, ckpt_path)

    receipt = {
        "seed": seed,
        "scenes": scenes,
        "updates": updates,
        "selected_step": best_step,
        "best_val_macro_oa": best_macro_oa,
        "checkpoint_sha256": hash_file(ckpt_path),
        "test_tiles_accessed": 0,
        "history": history,
    }
    write_json(receipt_path, receipt)
    return ckpt_path, receipt


def _score_predictions(
    truth_list: Sequence[np.ndarray],
    prob_list: Sequence[np.ndarray],
) -> Dict[str, Any]:
    truth = np.concatenate(truth_list, axis=0)
    probs = np.concatenate(prob_list, axis=0)
    pred = np.asarray(SHARED_CLASS_IDS, dtype=np.int64)[probs.argmax(axis=1)]
    return classification_metrics(truth, pred, list(SHARED_CLASS_IDS))


@torch.inference_mode()
def _replay_anchors(
    session: _Session,
    anchors_by_scene: Dict[str, List[Tuple[str, Dict[str, np.ndarray], np.ndarray]]],
    device: torch.device,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Zero-update frozen replay across anchor tiles of each scene."""
    state_before = session.state()
    results: Dict[str, Dict[str, Dict[str, Any]]] = {h: {} for h in HEADS}
    for scene, items in anchors_by_scene.items():
        truths = [y for _, _, y in items]
        probs_by_head: Dict[str, List[np.ndarray]] = {h: [] for h in HEADS}
        for _, frame, _ in items:
            inputs = _observation(frame, device)
            outs = tuple(out.detach().cpu().numpy().copy() for out in session.forward(inputs))
            for h, p in zip(HEADS, outs, strict=True):
                probs_by_head[h].append(p)
        for h in HEADS:
            results[h][scene] = _score_predictions(truths, probs_by_head[h])
    if session.state() != state_before:
        raise AssertionError("Zero-update anchor replay mutated session state")
    return results


def run_tta_stream_with_anchors(
    source,
    stream: Sequence[Tuple[str, str, Dict[str, np.ndarray], np.ndarray]],
    anchors_by_scene: Dict[str, List[Tuple[str, Dict[str, np.ndarray], np.ndarray]]],
    *,
    task: str = TASK_NAME,
    mode: str,
    reset: str,
    scale: int = 50,
    lr: float = 0.01,
    rank: int = 4,
    seed: int = 21,
    on_prediction: Optional[Callable[[str, str, Tuple[np.ndarray, ...]], None]] = None,
) -> Dict[str, Any]:
    """Run strict predict-then-adapt stream and zero-update anchor replay.

    `stream` items are `(scene, frame_id, label_free_frame, eval_only_truth)`.
    Only `label_free_frame` (`spectral, coordinates, wavelengths_nm`) enters
    `_observation` and `session.adapt`. `eval_only_truth` is never passed to
    the session and is scored offline strictly against pre-update predictions.
    """
    if mode not in MODES or reset not in ("episodic", "continual"):
        raise ValueError("Unsupported TTA mode or reset")
    base_state = _fingerprint(source)
    device = next(source.parameters()).device

    session = _Session(source, task, mode, lr, rank, seed, scale)
    initial_anchors = _replay_anchors(session, anchors_by_scene, device)
    post_scene_anchors: Dict[str, Dict[str, Dict[str, Any]]] = {h: {} for h in HEADS}

    online_probs: Dict[str, Dict[str, List[np.ndarray]]] = {h: {} for h in HEADS}
    online_truths: Dict[str, List[np.ndarray]] = {}
    frame_events: List[Dict[str, Any]] = []
    previous_scene: Optional[str] = None
    seen_ids = set()

    for scene, frame_id, frame, truth in stream:
        if frame_id in seen_ids:
            raise ValueError("Duplicate frame_id in TTA stream")
        seen_ids.add(frame_id)
        if set(frame) != {"spectral", "coordinates", "wavelengths_nm"}:
            raise ValueError("Frame must contain only label-free observation arrays")

        scene_changed = previous_scene is not None and previous_scene != scene
        if scene_changed:
            # Capture anchor metrics for the scene just completed before any reset or next scene.
            snap = _replay_anchors(session, {previous_scene: anchors_by_scene[previous_scene]}, device)
            for h in HEADS:
                post_scene_anchors[h][previous_scene] = snap[h][previous_scene]
            if reset == "episodic":
                session = _Session(source, task, mode, lr, rank, seed, scale)

        reset_now = previous_scene is None or (reset == "episodic" and scene_changed)
        previous_scene = scene

        inputs = _observation(frame, device)
        before = session.state()
        with torch.inference_mode():
            pre_probs = tuple(out.detach().cpu().numpy().copy() for out in session.forward(inputs))
        if not all(np.isfinite(p).all() for p in pre_probs) or session.state() != before:
            raise AssertionError("Pre-update prediction altered state or produced nonfinite probabilities")

        online_truths.setdefault(scene, []).append(truth)
        for h, p in zip(HEADS, pre_probs, strict=True):
            online_probs[h].setdefault(scene, []).append(p)
        if on_prediction is not None:
            on_prediction(scene, frame_id, tuple(p.copy() for p in pre_probs))

        entropy = session.adapt(inputs)
        after = session.state()
        changed = sorted(k for k in before if before[k] != after[k])
        if set(changed) - session.allowed:
            raise AssertionError("TTA mutated state outside explicit allowlist")

        frame_events.append(
            {
                "scene": scene,
                "frame_id": frame_id,
                "reset": reset_now,
                "entropy": entropy,
                "optimizer_updates": int(entropy is not None),
                "statistics_updates": int(mode == "statistics"),
                "changed_count": len(changed),
            }
        )

    if previous_scene is not None:
        snap = _replay_anchors(session, {previous_scene: anchors_by_scene[previous_scene]}, device)
        for h in HEADS:
            post_scene_anchors[h][previous_scene] = snap[h][previous_scene]

    final_anchors = _replay_anchors(session, anchors_by_scene, device)
    if _fingerprint(source) != base_state:
        raise AssertionError("Source model weights mutated during TTA stream")

    online_metrics: Dict[str, Dict[str, Any]] = {}
    for h in HEADS:
        by_scene = {sc: _score_predictions(online_truths[sc], online_probs[h][sc]) for sc in online_truths}
        all_t = [t for sc in online_truths for t in online_truths[sc]]
        all_p = [p for sc in online_truths for p in online_probs[h][sc]]
        overall = _score_predictions(all_t, all_p)
        online_metrics[h] = {"overall": overall, "by_scene": by_scene}

    scene_order = []
    for ev in frame_events:
        if not scene_order or scene_order[-1] != ev["scene"]:
            scene_order.append(ev["scene"])

    return {
        "mode": mode,
        "reset": "scene_reset" if reset == "episodic" else "continual",
        "scene_order": scene_order,
        "frames": len(frame_events),
        "optimizer_updates": sum(e["optimizer_updates"] for e in frame_events),
        "statistics_updates": sum(e["statistics_updates"] for e in frame_events),
        "target_labels_accessed_during_adapt": False,
        "source_weights_unchanged": True,
        "online": online_metrics,
        "anchors": {
            h: {
                "initial": initial_anchors[h],
                "post_scene": post_scene_anchors[h],
                "final": final_anchors[h],
            }
            for h in HEADS
        },
    }


def _worst_recall_drop_pp(cur_metrics: Dict[str, Any], ref_metrics: Dict[str, Any]) -> float:
    drops = []
    for cur_row, ref_row in zip(cur_metrics["per_class"], ref_metrics["per_class"], strict=True):
        if cur_row["recall"] is not None and ref_row["recall"] is not None:
            drops.append((ref_row["recall"] - cur_row["recall"]) * 100.0)
    return float(max(0.0, max(drops))) if drops else 0.0


def evaluate_tta_checkpoint(
    ckpt_path: Path,
    scene_packs: Dict[str, Dict[str, Any]],
    *,
    seed: int,
    device: str = "cpu",
    lr: float = 0.01,
    rank: int = 4,
    scale: int = 50,
) -> List[Dict[str, Any]]:
    """Evaluate all 4 arms x 2 reset modes x 2 orders on one trained source checkpoint."""
    source = load_model_checkpoint(ckpt_path, device).eval()
    scenes = tuple(sc for sc in SCENES_FORWARD if sc in scene_packs)
    if len(scenes) < 2:
        raise ValueError("Cross-scene TTA evaluation requires at least two scenes")
    forward_stream: List[Tuple[str, str, Dict[str, np.ndarray], np.ndarray]] = []
    anchors_by_scene: Dict[str, List[Tuple[str, Dict[str, np.ndarray], np.ndarray]]] = {}

    for ds in scenes:
        pack = scene_packs[ds]
        split: TTASceneSplit = pack["split"]
        tiles = split.plan["tiles"]
        labels = pack["shared_labels"]

        anchors = []
        for tid in split.test_tile_ids:
            frame = make_tta_frame(pack["cube"], pack["wave"], split, pack["stats"], tid)
            truth = np.asarray(labels[tile_slice(tiles[tid])], dtype=np.int64).ravel()
            anchors.append((f"{ds}_tile_{tid}", frame, truth))
        anchors_by_scene[ds] = anchors

        for tid in split.stream_tile_ids:
            frame = make_tta_frame(pack["cube"], pack["wave"], split, pack["stats"], tid)
            truth = np.asarray(labels[tile_slice(tiles[tid])], dtype=np.int64).ravel()
            forward_stream.append((ds, f"{ds}_tile_{tid}", frame, truth))

    reverse_stream = list(reversed(forward_stream))
    streams = {"forward": forward_stream, "reverse": reverse_stream}

    runs: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for reset_arg in ("episodic", "continual"):
        for order_name, stream in streams.items():
            for mode in MODES:
                runs[(mode, reset_arg, order_name)] = run_tta_stream_with_anchors(
                    source,
                    stream,
                    anchors_by_scene,
                    task=TASK_NAME,
                    mode=mode,
                    reset=reset_arg,
                    scale=scale,
                    lr=lr,
                    rank=rank,
                    seed=seed,
                )

    rows: List[Dict[str, Any]] = []
    for (mode, reset_arg, order_name), res in runs.items():
        frozen = runs[("frozen", reset_arg, order_name)]
        reset_label = res["reset"]
        order_scenes = res["scene_order"]
        earlier_scenes = order_scenes[:-1]

        for head in HEADS:
            on_cur = res["online"][head]["overall"]
            on_frz = frozen["online"][head]["overall"]
            init_a = res["anchors"][head]["initial"]
            post_a = res["anchors"][head]["post_scene"]
            fin_a = res["anchors"][head]["final"]

            per_scene_online_drops = [
                _worst_recall_drop_pp(res["online"][head]["by_scene"][sc], frozen["online"][head]["by_scene"][sc])
                for sc in order_scenes
            ]
            anchor_forgetting_by_scene = {
                sc: (init_a[sc]["oa"] - fin_a[sc]["oa"]) * 100.0 for sc in scenes
            }
            ctta_forgetting_by_scene = {
                sc: (post_a[sc]["oa"] - fin_a[sc]["oa"]) * 100.0 for sc in scenes
            }
            anchor_class_drops = [
                _worst_recall_drop_pp(fin_a[sc], init_a[sc]) for sc in scenes
            ]

            flat_per_scene: Dict[str, float] = {}
            for sc in scenes:
                tag = sc.replace("-", "_")
                flat_per_scene[f"online_oa_{tag}_pct"] = 100.0 * float(res["online"][head]["by_scene"][sc]["oa"])
                flat_per_scene[f"anchor_forgetting_{tag}_pp"] = float(anchor_forgetting_by_scene[sc])
                flat_per_scene[f"ctta_forgetting_{tag}_pp"] = float(ctta_forgetting_by_scene[sc])

            rows.append(
                {
                    "seed": seed,
                    "arm": mode,
                    "reset": reset_label,
                    "order": order_name,
                    "head": head,
                    "scene_order": "->".join(order_scenes),
                    "online_oa_pct": 100.0 * float(on_cur["oa"]),
                    "online_aa_pct": 100.0 * float(on_cur["aa"]),
                    "online_macro_f1_pct": 100.0 * float(on_cur["macro_f1"]),
                    "delta_oa_vs_frozen_pp": 100.0 * (float(on_cur["oa"]) - float(on_frz["oa"])),
                    "worst_per_class_drop_online_pp": _worst_recall_drop_pp(on_cur, on_frz),
                    "worst_per_class_drop_by_scene_max_pp": float(max(per_scene_online_drops)),
                    "anchor_init_macro_oa_pct": 100.0 * float(np.mean([init_a[sc]["oa"] for sc in scenes])),
                    "anchor_final_macro_oa_pct": 100.0 * float(np.mean([fin_a[sc]["oa"] for sc in scenes])),
                    "anchor_mean_forgetting_pp": float(np.mean(list(anchor_forgetting_by_scene.values()))),
                    "anchor_earlier_scenes_forgetting_pp": float(
                        np.mean([anchor_forgetting_by_scene[sc] for sc in earlier_scenes])
                    ),
                    "ctta_earlier_scenes_forgetting_pp": float(
                        np.mean([ctta_forgetting_by_scene[sc] for sc in earlier_scenes])
                    ),
                    "anchor_worst_per_class_drop_pp": float(max(anchor_class_drops)),
                    **flat_per_scene,
                    "anchor_forgetting_by_scene_pp": anchor_forgetting_by_scene,
                    "ctta_forgetting_by_scene_pp": ctta_forgetting_by_scene,
                    "per_scene_online_oa_pct": {
                        sc: 100.0 * float(res["online"][head]["by_scene"][sc]["oa"]) for sc in scenes
                    },
                    "optimizer_updates": res["optimizer_updates"],
                    "statistics_updates": res["statistics_updates"],
                }
            )
    return rows


def aggregate_tta_rows(per_seed_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate 3-seed TTA metrics per reset/order/arm/head."""
    if not per_seed_rows:
        return []
    base_keys = (
        "online_oa_pct",
        "online_aa_pct",
        "online_macro_f1_pct",
        "delta_oa_vs_frozen_pp",
        "worst_per_class_drop_online_pp",
        "worst_per_class_drop_by_scene_max_pp",
        "anchor_init_macro_oa_pct",
        "anchor_final_macro_oa_pct",
        "anchor_mean_forgetting_pp",
        "anchor_earlier_scenes_forgetting_pp",
        "ctta_earlier_scenes_forgetting_pp",
        "anchor_worst_per_class_drop_pp",
    )
    extra_keys = tuple(
        k
        for k, v in per_seed_rows[0].items()
        if isinstance(v, (int, float))
        and (k.startswith("online_oa_") or k.startswith("anchor_forgetting_") or k.startswith("ctta_forgetting_"))
    )
    metric_keys = base_keys + extra_keys
    grouped: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    for row in per_seed_rows:
        grouped.setdefault((row["head"], row["reset"], row["order"], row["arm"]), []).append(row)

    summary: List[Dict[str, Any]] = []
    for (head, reset, order, arm), items in sorted(grouped.items()):
        entry: Dict[str, Any] = {
            "head": head,
            "reset": reset,
            "order": order,
            "arm": arm,
            "n_seeds": len(items),
            "scene_order": items[0]["scene_order"],
        }
        for key in metric_keys:
            vals = np.asarray([float(it[key]) for it in items], dtype=np.float64)
            entry[f"{key}_mean"] = float(vals.mean())
            entry[f"{key}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary.append(entry)
    return summary


def prepare_tta_scene_packs(
    data_root: Path,
    *,
    tile_size: int = 32,
    gap: int = 2,
    split_seed: int = 2026,
    max_stream_tiles: int = 24,
) -> Dict[str, Dict[str, Any]]:
    """Load real scenes, remap shared classes, and fit train-only stats."""
    packs: Dict[str, Dict[str, Any]] = {}
    for ds in SCENES_FORWARD:
        cube, raw_labels, wave = load_real_scene(data_root, ds)
        shared = remap_shared_labels(raw_labels, ds)
        split = build_tta_scene_split(
            ds,
            shared,
            tile_size=tile_size,
            gap=gap,
            split_seed=split_seed,
            max_stream_tiles=max_stream_tiles,
        )
        stats = fit_tta_statistics(cube, split)
        packs[ds] = {
            "cube": cube,
            "raw_labels": raw_labels,
            "shared_labels": shared,
            "wave": wave,
            "split": split,
            "stats": stats,
        }
    return packs
