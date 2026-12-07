"""Full-scale cross-sensor & cross-scene UDA + Few-Shot Calibration trainer for Paper 2.

Features:
- MultiScaleSpectralSpatialResAttnNet (patch=11, feat_dim=256, SE attention, 120 epochs cosine LR)
- Strict 1-to-1 semantically pure shared-class benchmarks:
  * WHU-Hi-HanChuan (274b) <-> WHU-Hi-HongHu (270b) [4 exact classes]
  * WHU-Hi-HanChuan (274b) <-> WHU-Hi-LongKou (270b) [3 exact classes]
  * WHU-Hi-LongKou (270b) <-> WHU-Hi-HongHu (270b) [3 exact classes]
  * HyRANK Dioni (176b) <-> Loukia (176b) [12 exact classes, auto-enabled if --hyrank-dir has .mat files]
- 0-shot UDA (6 methods) + 5-shot & 10-shot target calibration curves (Source-Only+FT vs WSP-CGA+FS)
- Resume-safe per-run JSONs + atomic live `progress.json` for hourly monitoring.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.paper2_fullscale_uda import (
    ALL_UDA_METHODS,
    DomainDiscriminator,
    FEWSHOT_METHODS,
    HC_HH_EXACT_CLASS_NAMES,
    HC_LK_EXACT_CLASS_NAMES,
    HC_TO_HC_HH,
    HC_TO_HC_LK,
    HH_TO_HC_HH,
    HH_TO_LK_HH,
    LK_HH_EXACT_CLASS_NAMES,
    LK_TO_HC_LK,
    LK_TO_LK_HH,
    METHOD_PROVENANCE,
    MultiScaleSpectralSpatialResAttnNet,
    TargetSpectralCalibrator,
    augment_patch_batch,
    build_hyrank_shared_mapping,
    build_wavelength_projection_matrix,
    coral_loss,
    grad_reverse,
    mk_mmd_loss,
    normalize_spectral_patch,
    remap_labels,
    wsp_cga_losses,
)
from loadData.data_read import readWavelengths
from scripts.run_paper2_cross_sensor_benchmark import compute_metrics, set_seed


DEFAULT_SEEDS = (64, 512, 2048)
DEFAULT_WHU_TASKS = (
    "HC_to_HH",
    "HH_to_HC",
    "HC_to_LK",
    "LK_to_HC",
    "LK_to_HH_exact",
    "HH_to_LK_exact",
)
HYRANK_TASKS = ("Dioni_to_Loukia", "Loukia_to_Dioni")

TASK_META: Dict[str, Dict[str, str]] = {
    "HC_to_HH": {"pair_type": "real_cross_sensor_274b_270b", "src": "WHU-Hi-HanChuan (274b)", "tgt": "WHU-Hi-HongHu (270b)"},
    "HH_to_HC": {"pair_type": "real_cross_sensor_270b_274b", "src": "WHU-Hi-HongHu (270b)", "tgt": "WHU-Hi-HanChuan (274b)"},
    "HC_to_LK": {"pair_type": "real_cross_sensor_274b_270b", "src": "WHU-Hi-HanChuan (274b)", "tgt": "WHU-Hi-LongKou (270b)"},
    "LK_to_HC": {"pair_type": "real_cross_sensor_270b_274b", "src": "WHU-Hi-LongKou (270b)", "tgt": "WHU-Hi-HanChuan (274b)"},
    "LK_to_HH_exact": {"pair_type": "real_cross_scene_exact_270b", "src": "WHU-Hi-LongKou (270b)", "tgt": "WHU-Hi-HongHu (270b)"},
    "HH_to_LK_exact": {"pair_type": "real_cross_scene_exact_270b", "src": "WHU-Hi-HongHu (270b)", "tgt": "WHU-Hi-LongKou (270b)"},
    "Dioni_to_Loukia": {"pair_type": "real_satellite_hyrank_176b", "src": "HyRANK-Dioni (176b)", "tgt": "HyRANK-Loukia (176b)"},
    "Loukia_to_Dioni": {"pair_type": "real_satellite_hyrank_176b", "src": "HyRANK-Loukia (176b)", "tgt": "HyRANK-Dioni (176b)"},
}

DEFAULT_PATHS = {
    "hanchuan_img": "/home/lbx/hsi-pioneer271828/datasets/public-cross-sensor/WHU-Hi-HanChuan/WHU_Hi_HanChuan.mat",
    "hanchuan_gt": "/home/lbx/hsi-pioneer271828/datasets/public-cross-sensor/WHU-Hi-HanChuan/WHU_Hi_HanChuan_gt.mat",
    "longkou_img": "/home/lbx/hsi-pioneer271828/datasets/incoming/base97a-issue97-20261103/WHU_Hi_LongKou.mat",
    "longkou_gt": "/home/lbx/hsi-pioneer271828/datasets/incoming/base97a-issue97-20261103/WHU_Hi_LongKou_gt.mat",
    "honghu_img": "/home/lbx/hsi-pioneer271828/datasets/incoming/base97a-honghu-issue97-20261103/WHU_Hi_HongHu.mat",
    "honghu_gt": "/home/lbx/hsi-pioneer271828/datasets/incoming/base97a-honghu-issue97-20261103/WHU_Hi_HongHu_gt.mat",
    "hyrank_dir": "/home/lbx/hsi-pioneer271828/datasets/public-cross-sensor/HyRANK",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_progress_atomic(out_dir: Path, payload: Dict[str, Any], filename: str = "progress.json") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{filename}.tmp"
    dst = out_dir / filename
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, dst)


def _find_first_mat_array(mat_dict: Dict[str, Any], ndim: int) -> np.ndarray:
    for k, v in mat_dict.items():
        if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == ndim:
            return v
    raise KeyError(f"No {ndim}D ndarray found in mat keys: {[k for k in mat_dict if not k.startswith('__')]}")


def find_hyrank_files(hyrank_dir: Path) -> Optional[Dict[str, Path]]:
    if not hyrank_dir.exists():
        return None
    for ext in ("*.tif", "*.tiff", "*.mat"):
        files = sorted(hyrank_dir.rglob(ext))
        d_img = next((p for p in files if "dioni" in p.name.lower() and "gt" not in p.name.lower()), None)
        d_gt = next((p for p in files if "dioni" in p.name.lower() and "gt" in p.name.lower()), None)
        l_img = next((p for p in files if "loukia" in p.name.lower() and "gt" not in p.name.lower()), None)
        l_gt = next((p for p in files if "loukia" in p.name.lower() and "gt" in p.name.lower()), None)
        if d_img and d_gt and l_img and l_gt:
            return {"dioni_img": d_img, "dioni_gt": d_gt, "loukia_img": l_img, "loukia_gt": l_gt}
    return None


def _load_hyrank_array(path: Path, ndim: int) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        arr = np.asarray(tifffile.imread(str(path)))
        if ndim == 3 and arr.ndim == 3 and arr.shape[0] < arr.shape[1] and arr.shape[0] < arr.shape[2]:
            # Convert (C, H, W) to (H, W, C) if stored band-first
            arr = np.transpose(arr, (1, 2, 0))
        return arr
    return _find_first_mat_array(loadmat(str(path)), ndim)


def _project_cube_to_anchors(
    cube_hwc: np.ndarray,
    wl_nm: np.ndarray,
    num_anchors: int = 64,
    anchor_min_nm: float = 420.0,
    anchor_max_nm: float = 980.0,
) -> torch.Tensor:
    """Project (H, W, C) cube onto physical wavelength RBF grid -> (K, H, W) float32."""
    sigma_nm = max(10.0, (anchor_max_nm - anchor_min_nm) / max(1, num_anchors) * 1.4)
    proj = build_wavelength_projection_matrix(
        wl_nm,
        anchor_min_nm=anchor_min_nm,
        anchor_max_nm=anchor_max_nm,
        num_anchors=num_anchors,
        sigma_nm=sigma_nm,
    )
    h, w, c = cube_hwc.shape
    flat = torch.from_numpy(cube_hwc.reshape(h * w, c).astype(np.float32))
    lo_val, hi_val = np.percentile(cube_hwc, [1.0, 99.0])
    lo = float(lo_val)
    hi = max(float(hi_val), lo + 1e-5)
    flat = ((flat - lo) / (hi - lo)).clamp(0.0, 1.5)
    aligned = (flat @ proj.t()).reshape(h, w, num_anchors).permute(2, 0, 1).contiguous()
    return aligned


def load_fullscale_pair(
    task: str,
    paths: Dict[str, str] = DEFAULT_PATHS,
    num_anchors: int = 64,
) -> Dict[str, Any]:
    """Load real source & target cubes with strict 1-to-1 shared classes."""
    if task in ("HC_to_HH", "HH_to_HC"):
        hc_c = np.asarray(loadmat(paths["hanchuan_img"])["WHU_Hi_HanChuan"], dtype=np.float32)
        hc_g = remap_labels(np.asarray(loadmat(paths["hanchuan_gt"])["WHU_Hi_HanChuan_gt"]), HC_TO_HC_HH)
        hh_c = np.asarray(loadmat(paths["honghu_img"])["WHU_Hi_HongHu"], dtype=np.float32)
        hh_g = remap_labels(np.asarray(loadmat(paths["honghu_gt"])["WHU_Hi_HongHu_gt"]), HH_TO_HC_HH)
        wl_hc, _ = readWavelengths("whu-hanchuan", hc_c.shape[2])
        wl_hh, _ = readWavelengths("whu-honghu", hh_c.shape[2])
        if task == "HC_to_HH":
            src_c, src_g, src_wl, tgt_c, tgt_g, tgt_wl = hc_c, hc_g, wl_hc, hh_c, hh_g, wl_hh
        else:
            src_c, src_g, src_wl, tgt_c, tgt_g, tgt_wl = hh_c, hh_g, wl_hh, hc_c, hc_g, wl_hc
        class_names = HC_HH_EXACT_CLASS_NAMES
        a_min, a_max = 420.0, 980.0
    elif task in ("HC_to_LK", "LK_to_HC"):
        hc_c = np.asarray(loadmat(paths["hanchuan_img"])["WHU_Hi_HanChuan"], dtype=np.float32)
        hc_g = remap_labels(np.asarray(loadmat(paths["hanchuan_gt"])["WHU_Hi_HanChuan_gt"]), HC_TO_HC_LK)
        lk_c = np.asarray(loadmat(paths["longkou_img"])["WHU_Hi_LongKou"], dtype=np.float32)
        lk_g = remap_labels(np.asarray(loadmat(paths["longkou_gt"])["WHU_Hi_LongKou_gt"]), LK_TO_HC_LK)
        wl_hc, _ = readWavelengths("whu-hanchuan", hc_c.shape[2])
        wl_lk, _ = readWavelengths("whu-longkou", lk_c.shape[2])
        if task == "HC_to_LK":
            src_c, src_g, src_wl, tgt_c, tgt_g, tgt_wl = hc_c, hc_g, wl_hc, lk_c, lk_g, wl_lk
        else:
            src_c, src_g, src_wl, tgt_c, tgt_g, tgt_wl = lk_c, lk_g, wl_lk, hc_c, hc_g, wl_hc
        class_names = HC_LK_EXACT_CLASS_NAMES
        a_min, a_max = 420.0, 980.0
    elif task in ("LK_to_HH_exact", "HH_to_LK_exact"):
        lk_c = np.asarray(loadmat(paths["longkou_img"])["WHU_Hi_LongKou"], dtype=np.float32)
        lk_g = remap_labels(np.asarray(loadmat(paths["longkou_gt"])["WHU_Hi_LongKou_gt"]), LK_TO_LK_HH)
        hh_c = np.asarray(loadmat(paths["honghu_img"])["WHU_Hi_HongHu"], dtype=np.float32)
        hh_g = remap_labels(np.asarray(loadmat(paths["honghu_gt"])["WHU_Hi_HongHu_gt"]), HH_TO_LK_HH)
        wl_270, _ = readWavelengths("whu-honghu", 270)
        if task == "LK_to_HH_exact":
            src_c, src_g, src_wl, tgt_c, tgt_g, tgt_wl = lk_c, lk_g, wl_270, hh_c, hh_g, wl_270
        else:
            src_c, src_g, src_wl, tgt_c, tgt_g, tgt_wl = hh_c, hh_g, wl_270, lk_c, lk_g, wl_270
        class_names = LK_HH_EXACT_CLASS_NAMES
        a_min, a_max = 420.0, 980.0
    elif task in HYRANK_TASKS:
        files = find_hyrank_files(Path(paths["hyrank_dir"]))
        if files is None:
            raise FileNotFoundError(f"HyRANK .tif/.mat files not found under {paths['hyrank_dir']}")
        d_c = np.asarray(_load_hyrank_array(files["dioni_img"], 3), dtype=np.float32)
        d_raw = np.asarray(_load_hyrank_array(files["dioni_gt"], 2), dtype=np.int64)
        l_c = np.asarray(_load_hyrank_array(files["loukia_img"], 3), dtype=np.float32)
        l_raw = np.asarray(_load_hyrank_array(files["loukia_gt"], 2), dtype=np.int64)
        mapping, class_names = build_hyrank_shared_mapping(d_raw, l_raw)
        d_g = remap_labels(d_raw, mapping)
        l_g = remap_labels(l_raw, mapping)
        wl_hyp = np.linspace(400.0, 2500.0, d_c.shape[2], dtype=np.float32)
        if task == "Dioni_to_Loukia":
            src_c, src_g, src_wl, tgt_c, tgt_g, tgt_wl = d_c, d_g, wl_hyp, l_c, l_g, wl_hyp
        else:
            src_c, src_g, src_wl, tgt_c, tgt_g, tgt_wl = l_c, l_g, wl_hyp, d_c, d_g, wl_hyp
        a_min, a_max = 420.0, 2400.0
    else:
        raise ValueError(f"Unknown task: {task!r}")

    return {
        "task": task,
        "meta": TASK_META[task],
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "src_aligned_chw": _project_cube_to_anchors(src_c, src_wl, num_anchors=num_anchors, anchor_min_nm=a_min, anchor_max_nm=a_max),
        "src_labels_flat": src_g.reshape(-1).astype(np.int64),
        "src_hw": (src_c.shape[0], src_c.shape[1]),
        "tgt_aligned_chw": _project_cube_to_anchors(tgt_c, tgt_wl, num_anchors=num_anchors, anchor_min_nm=a_min, anchor_max_nm=a_max),
        "tgt_labels_flat": tgt_g.reshape(-1).astype(np.int64),
        "tgt_hw": (tgt_c.shape[0], tgt_c.shape[1]),
    }


def _extract_patches(padded_chw: torch.Tensor, flat_idx: torch.Tensor, width: int, patch_size: int) -> torch.Tensor:
    rows = torch.div(flat_idx, width, rounding_mode="floor")
    cols = flat_idx % width
    offs = torch.arange(patch_size, device=padded_chw.device)
    rr = rows[:, None, None] + offs[None, :, None]
    cc = cols[:, None, None] + offs[None, None, :]
    return padded_chw[:, rr, cc].permute(1, 0, 2, 3).contiguous()


def _sample_indices(
    src_labels: np.ndarray,
    tgt_labels: np.ndarray,
    num_classes: int,
    seed: int,
    src_per_class: int,
    tgt_unlabeled_count: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    src_idx = []
    for c in range(1, num_classes + 1):
        ids = np.flatnonzero(src_labels == c)
        take = min(src_per_class, len(ids))
        src_idx.append(rng.choice(ids, size=take, replace=False))
    src_idx_arr = np.concatenate(src_idx, axis=0)
    rng.shuffle(src_idx_arr)

    tgt_fg = np.flatnonzero(tgt_labels > 0)
    take_t = min(tgt_unlabeled_count, len(tgt_fg))
    tgt_u_arr = rng.choice(tgt_fg, size=take_t, replace=False)
    return src_idx_arr, tgt_u_arr, tgt_fg


def _sample_fewshot_split(
    tgt_labels: np.ndarray,
    num_classes: int,
    shots_per_class: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample k-shot labeled target pixels per class and return STRICTLY DISJOINT eval pixels."""
    rng = np.random.RandomState(seed + 10007 * shots_per_class)
    support_list: List[np.ndarray] = []
    support_mask = np.zeros(tgt_labels.shape[0], dtype=bool)
    for c in range(1, num_classes + 1):
        ids = np.flatnonzero(tgt_labels == c)
        take = min(shots_per_class, max(1, len(ids) // 4))
        chosen = rng.choice(ids, size=take, replace=False)
        support_list.append(chosen)
        support_mask[chosen] = True
    support_idx = np.concatenate(support_list, axis=0)
    rng.shuffle(support_idx)
    eval_idx = np.flatnonzero((tgt_labels > 0) & (~support_mask))
    return support_idx, eval_idx


def _evaluate_model(
    model: nn.Module,
    cal: Optional[nn.Module],
    tgt_pad: torch.Tensor,
    eval_idx_np: np.ndarray,
    eval_y_np: np.ndarray,
    tgt_w: int,
    patch_size: int,
    num_classes: int,
    use_spec_norm: bool,
    device: torch.device,
    infer_batch_size: int = 512,
) -> Dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    if cal is not None:
        cal.eval()
    preds_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(eval_idx_np), infer_batch_size):
            idx_b = torch.as_tensor(eval_idx_np[i : i + infer_batch_size], dtype=torch.long, device=device)
            xt = _extract_patches(tgt_pad, idx_b, tgt_w, patch_size)
            if use_spec_norm:
                xt = normalize_spectral_patch(xt)
            if cal is not None:
                xt = cal(xt)
            logits, _ = model(xt)
            preds_chunks.append(logits.argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds_chunks, axis=0)
    return compute_metrics(preds, eval_y_np, num_classes)


def run_single_zero_shot(
    method: str,
    pair: Dict[str, Any],
    seed: int,
    device: torch.device,
    *,
    patch_size: int = 11,
    feat_dim: int = 256,
    epochs: int = 120,
    batch_size: int = 128,
    lr: float = 1e-3,
    src_per_class: int = 4000,
    tgt_unlabeled_count: int = 10000,
    ckpt_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run one strictly unsupervised 0-shot UDA trial (target_labels_used_in_train = 0)."""
    set_seed(seed)
    num_classes = pair["num_classes"]
    num_anchors = int(pair["src_aligned_chw"].shape[0])
    _, src_w = pair["src_hw"]
    _, tgt_w = pair["tgt_hw"]
    r = patch_size // 2

    src_pad = F.pad(pair["src_aligned_chw"].unsqueeze(0).to(device), (r, r, r, r), mode="reflect").squeeze(0).contiguous()
    tgt_pad = F.pad(pair["tgt_aligned_chw"].unsqueeze(0).to(device), (r, r, r, r), mode="reflect").squeeze(0).contiguous()

    src_idx_np, tgt_u_np, tgt_eval_np = _sample_indices(
        pair["src_labels_flat"], pair["tgt_labels_flat"], num_classes, seed, src_per_class, tgt_unlabeled_count
    )
    src_y_np = pair["src_labels_flat"][src_idx_np] - 1
    tgt_eval_y_np = pair["tgt_labels_flat"][tgt_eval_np] - 1

    src_idx_t = torch.as_tensor(src_idx_np, dtype=torch.long, device=device)
    src_y_t = torch.as_tensor(src_y_np, dtype=torch.long, device=device)
    tgt_u_t = torch.as_tensor(tgt_u_np, dtype=torch.long, device=device)

    model = MultiScaleSpectralSpatialResAttnNet(num_anchors=num_anchors, feat_dim=feat_dim, num_classes=num_classes).to(device)
    disc = DomainDiscriminator(feat_dim=feat_dim, hidden=feat_dim).to(device) if method == "DANN" else None
    cal: Optional[TargetSpectralCalibrator] = None

    use_spec_norm = False
    src_proto = torch.zeros(num_classes, feat_dim, device=device)
    n_src = src_idx_t.numel()
    n_tgt = tgt_u_t.numel()
    steps_per_epoch = max(1, math.ceil(n_src / batch_size))
    t0 = time.perf_counter()

    if method == "WSP-CGA":
        ms = pair["src_aligned_chw"].mean(dim=(1, 2))
        mt = pair["tgt_aligned_chw"].mean(dim=(1, 2))
        ss = pair["src_aligned_chw"].std(dim=(1, 2)).mean().clamp_min(1e-5)
        st = pair["tgt_aligned_chw"].std(dim=(1, 2)).mean().clamp_min(1e-5)
        unlabeled_mean_shift = float((ms - mt).abs().mean() / ss)
        unlabeled_std_ratio = float(st / ss)
        severe_shift = (unlabeled_mean_shift > 0.50) or (unlabeled_std_ratio < 0.95)

        if severe_shift:
            use_spec_norm = True
            cal = TargetSpectralCalibrator(num_anchors=num_anchors).to(device)
            opt = torch.optim.AdamW(list(model.parameters()) + list(cal.parameters()), lr=lr, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
            for epoch in range(1, epochs + 1):
                model.train()
                cal.train()
                perm_s = torch.randperm(n_src, device=device)
                perm_t = torch.randperm(n_tgt, device=device)
                ramp = min(1.0, max(0.0, (epoch - 5) / max(1.0, 0.35 * epochs)))
                for step in range(steps_per_epoch):
                    s_slice = perm_s[step * batch_size : (step + 1) * batch_size]
                    t_start = (step * batch_size) % n_tgt
                    t_slice = perm_t[t_start : t_start + s_slice.numel()]
                    if t_slice.numel() < 4:
                        t_slice = perm_t[: min(batch_size, n_tgt)]

                    xs = augment_patch_batch(normalize_spectral_patch(_extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size)))
                    ys = src_y_t[s_slice]
                    xt = cal(augment_patch_batch(normalize_spectral_patch(_extract_patches(tgt_pad, tgt_u_t[t_slice], tgt_w, patch_size))))

                    opt.zero_grad(set_to_none=True)
                    logits_s, feat_s = model(xs)
                    loss_ce = F.cross_entropy(logits_s, ys, label_smoothing=0.05)
                    logits_t, feat_t = model(xt)
                    p_loss, st_loss, div_loss, src_proto = wsp_cga_losses(
                        feat_s, ys, feat_t, logits_t, src_proto, num_classes, conf_threshold=0.78
                    )
                    loss = (
                        loss_ce
                        + ramp * (0.25 * p_loss + 0.10 * coral_loss(feat_s, feat_t) + 0.20 * st_loss + 0.05 * div_loss)
                        + 0.02 * cal.reg_loss()
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(model.parameters()) + list(cal.parameters()), 5.0)
                    opt.step()
                sch.step()
        else:
            # Regime B: source-anchored training + BN-frozen high-confidence refinement
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
            for _ in range(1, epochs + 1):
                model.train()
                perm_s = torch.randperm(n_src, device=device)
                for step in range(steps_per_epoch):
                    s_slice = perm_s[step * batch_size : (step + 1) * batch_size]
                    xs = augment_patch_batch(_extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size))
                    ys = src_y_t[s_slice]
                    opt.zero_grad(set_to_none=True)
                    logits_s, _ = model(xs)
                    loss = F.cross_entropy(logits_s, ys, label_smoothing=0.05)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                sch.step()

            opt_ft = torch.optim.AdamW(model.parameters(), lr=lr * 0.15, weight_decay=1e-4)
            refine_epochs = max(5, epochs // 6)
            for _ in range(refine_epochs):
                model.train()
                for m in model.modules():
                    if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                        m.eval()
                perm_s = torch.randperm(n_src, device=device)
                perm_t = torch.randperm(n_tgt, device=device)
                for step in range(steps_per_epoch):
                    s_slice = perm_s[step * batch_size : (step + 1) * batch_size]
                    t_start = (step * batch_size) % n_tgt
                    t_slice = perm_t[t_start : t_start + s_slice.numel()]
                    if t_slice.numel() < 4:
                        t_slice = perm_t[: min(batch_size, n_tgt)]
                    xs = augment_patch_batch(_extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size))
                    ys = src_y_t[s_slice]
                    xt = augment_patch_batch(_extract_patches(tgt_pad, tgt_u_t[t_slice], tgt_w, patch_size))
                    opt_ft.zero_grad(set_to_none=True)
                    logits_s, feat_s = model(xs)
                    logits_t, feat_t = model(xt)
                    loss_ce = F.cross_entropy(logits_s, ys, label_smoothing=0.05)
                    p_loss, st_loss, _, src_proto = wsp_cga_losses(
                        feat_s, ys, feat_t, logits_t, src_proto, num_classes, conf_threshold=0.92
                    )
                    loss = loss_ce + 0.05 * p_loss + 0.05 * st_loss
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt_ft.step()
    else:
        params = list(model.parameters()) + (list(disc.parameters()) if disc is not None else [])
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
        for epoch in range(1, epochs + 1):
            model.train()
            if disc is not None:
                disc.train()
            perm_s = torch.randperm(n_src, device=device)
            perm_t = torch.randperm(n_tgt, device=device)
            p_prog = float(epoch - 1) / max(1.0, float(epochs))
            grl_lambda = float(2.0 / (1.0 + math.exp(-10.0 * p_prog)) - 1.0)
            for step in range(steps_per_epoch):
                s_slice = perm_s[step * batch_size : (step + 1) * batch_size]
                t_start = (step * batch_size) % n_tgt
                t_slice = perm_t[t_start : t_start + s_slice.numel()]
                if t_slice.numel() < 4:
                    t_slice = perm_t[: min(batch_size, n_tgt)]
                xs = augment_patch_batch(_extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size))
                ys = src_y_t[s_slice]
                opt.zero_grad(set_to_none=True)
                logits_s, feat_s = model(xs)
                loss = F.cross_entropy(logits_s, ys, label_smoothing=0.05)

                if method in ("Deep-CORAL", "DAN-MMD", "DANN"):
                    xt = augment_patch_batch(_extract_patches(tgt_pad, tgt_u_t[t_slice], tgt_w, patch_size))
                    _, feat_t = model(xt)
                    if method == "Deep-CORAL":
                        loss = loss + 0.5 * coral_loss(feat_s, feat_t)
                    elif method == "DAN-MMD":
                        loss = loss + 0.3 * mk_mmd_loss(feat_s, feat_t)
                    elif method == "DANN" and disc is not None:
                        d_s = disc(grad_reverse(feat_s, grl_lambda))
                        d_t = disc(grad_reverse(feat_t, grl_lambda))
                        loss_d = 0.5 * (
                            F.binary_cross_entropy_with_logits(d_s, torch.zeros_like(d_s))
                            + F.binary_cross_entropy_with_logits(d_t, torch.ones_like(d_t))
                        )
                        loss = loss + 0.3 * loss_d

                loss.backward()
                nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
            sch.step()

        if method == "AdaBN":
            model.train()
            with torch.no_grad():
                for _ in range(3):
                    perm_t = torch.randperm(n_tgt, device=device)
                    for i in range(0, n_tgt, batch_size):
                        xt = _extract_patches(tgt_pad, tgt_u_t[perm_t[i : i + batch_size]], tgt_w, patch_size)
                        if xt.shape[0] >= 2:
                            model(xt)

    elapsed = time.perf_counter() - t0
    metrics = _evaluate_model(
        model, cal, tgt_pad, tgt_eval_np, tgt_eval_y_np, tgt_w, patch_size, num_classes, use_spec_norm, device
    )

    if ckpt_out is not None:
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "cal": cal.state_dict() if cal is not None else None,
                "use_spec_norm": use_spec_norm,
                "num_anchors": num_anchors,
                "feat_dim": feat_dim,
                "num_classes": num_classes,
            },
            ckpt_out,
        )

    return {
        "task": pair["task"],
        "regime": "0-shot",
        "shots_per_class": 0,
        "method": method,
        "venue": METHOD_PROVENANCE[method]["venue"],
        "seed": seed,
        "pair_type": pair["meta"]["pair_type"],
        "src_domain": pair["meta"]["src"],
        "tgt_domain": pair["meta"]["tgt"],
        "num_classes": num_classes,
        "class_names": pair["class_names"],
        "target_labels_used_in_train": 0,
        "target_labels_used_in_selection": 0,
        "train_time_sec": round(elapsed, 2),
        "metrics": metrics,
    }


def run_single_fewshot(
    method: str,
    pair: Dict[str, Any],
    seed: int,
    shots_per_class: int,
    init_ckpt: Path,
    device: torch.device,
    *,
    patch_size: int = 11,
    fewshot_epochs: int = 40,
    batch_size: int = 64,
    lr: float = 3e-4,
    src_per_class: int = 1000,
) -> Dict[str, Any]:
    """Calibrate a 0-shot checkpoint using k-shot target pixels per class + source replay."""
    set_seed(seed + shots_per_class * 101)
    ckpt = torch.load(init_ckpt, map_location=device)
    num_classes = int(ckpt["num_classes"])
    num_anchors = int(ckpt["num_anchors"])
    feat_dim = int(ckpt["feat_dim"])
    use_spec_norm = bool(ckpt["use_spec_norm"])

    model = MultiScaleSpectralSpatialResAttnNet(num_anchors=num_anchors, feat_dim=feat_dim, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model"])
    cal: Optional[TargetSpectralCalibrator] = None
    if ckpt["cal"] is not None:
        cal = TargetSpectralCalibrator(num_anchors=num_anchors).to(device)
        cal.load_state_dict(ckpt["cal"])

    _, src_w = pair["src_hw"]
    _, tgt_w = pair["tgt_hw"]
    r = patch_size // 2
    src_pad = F.pad(pair["src_aligned_chw"].unsqueeze(0).to(device), (r, r, r, r), mode="reflect").squeeze(0).contiguous()
    tgt_pad = F.pad(pair["tgt_aligned_chw"].unsqueeze(0).to(device), (r, r, r, r), mode="reflect").squeeze(0).contiguous()

    support_idx_np, eval_idx_np = _sample_fewshot_split(pair["tgt_labels_flat"], num_classes, shots_per_class, seed)
    support_y_np = pair["tgt_labels_flat"][support_idx_np] - 1
    eval_y_np = pair["tgt_labels_flat"][eval_idx_np] - 1

    src_idx_np, _, _ = _sample_indices(pair["src_labels_flat"], pair["tgt_labels_flat"], num_classes, seed, src_per_class, 256)
    src_y_np = pair["src_labels_flat"][src_idx_np] - 1

    sup_idx_t = torch.as_tensor(support_idx_np, dtype=torch.long, device=device)
    sup_y_t = torch.as_tensor(support_y_np, dtype=torch.long, device=device)
    src_idx_t = torch.as_tensor(src_idx_np, dtype=torch.long, device=device)
    src_y_t = torch.as_tensor(src_y_np, dtype=torch.long, device=device)

    params = list(model.parameters()) + (list(cal.parameters()) if cal is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, fewshot_epochs), eta_min=1e-5)

    t0 = time.perf_counter()
    n_sup = sup_idx_t.numel()
    n_src = src_idx_t.numel()
    steps = max(4, math.ceil(n_sup / min(batch_size, n_sup)))
    for _ in range(fewshot_epochs):
        model.train()
        if cal is not None:
            cal.train()
        perm_src = torch.randperm(n_src, device=device)
        for s in range(steps):
            # Target k-shot batch (full support set when small, else mini-batch)
            xt_raw = _extract_patches(tgt_pad, sup_idx_t, tgt_w, patch_size)
            xt = augment_patch_batch(normalize_spectral_patch(xt_raw) if use_spec_norm else xt_raw)
            if cal is not None:
                xt = cal(xt)

            # Source replay batch prevents overfitting to tiny k-shot target set
            s_start = (s * batch_size) % n_src
            s_slice = perm_src[s_start : s_start + min(batch_size, n_src)]
            xs_raw = _extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size)
            xs = augment_patch_batch(normalize_spectral_patch(xs_raw) if use_spec_norm else xs_raw)

            opt.zero_grad(set_to_none=True)
            logits_t, feat_t = model(xt)
            logits_s, feat_s = model(xs)
            loss_t = F.cross_entropy(logits_t, sup_y_t, label_smoothing=0.05)
            loss_s = F.cross_entropy(logits_s, src_y_t[s_slice], label_smoothing=0.05)
            loss = loss_t + 0.35 * loss_s
            if method == "WSP-CGA+FS":
                loss = loss + 0.15 * coral_loss(feat_s, feat_t)
                if cal is not None:
                    loss = loss + 0.01 * cal.reg_loss()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sch.step()

    elapsed = time.perf_counter() - t0
    metrics = _evaluate_model(
        model, cal, tgt_pad, eval_idx_np, eval_y_np, tgt_w, patch_size, num_classes, use_spec_norm, device
    )
    return {
        "task": pair["task"],
        "regime": f"{shots_per_class}-shot",
        "shots_per_class": shots_per_class,
        "method": method,
        "venue": "Few-Shot Calibration" if method == "Source-Only+FT" else "Proposed (Paper 2 Few-Shot)",
        "seed": seed,
        "pair_type": pair["meta"]["pair_type"],
        "src_domain": pair["meta"]["src"],
        "tgt_domain": pair["meta"]["tgt"],
        "num_classes": num_classes,
        "class_names": pair["class_names"],
        "target_labels_used_in_train": int(n_sup),
        "target_labels_used_in_selection": 0,
        "train_time_sec": round(elapsed, 2),
        "metrics": metrics,
    }


def aggregate_fullscale_results(out_dir: Path) -> Dict[str, Any]:
    runs_root = out_dir / "runs"
    records: List[Dict[str, Any]] = []
    if runs_root.exists():
        for p in sorted(runs_root.rglob("seed_*.json")):
            records.append(json.loads(p.read_text(encoding="utf-8")))

    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["task"], r["regime"], r["method"]), []).append(r)

    rows: List[Dict[str, Any]] = []
    summary_tree: Dict[str, Any] = {}
    for (task, regime, method), recs in sorted(grouped.items()):
        oas = [100.0 * r["metrics"]["oa"] for r in recs]
        aas = [100.0 * r["metrics"]["aa"] for r in recs]
        kappas = [100.0 * r["metrics"]["kappa"] for r in recs]
        f1s = [100.0 * r["metrics"]["macro_f1"] for r in recs]
        entry = {
            "task": task,
            "regime": regime,
            "method": method,
            "n_seeds": len(recs),
            "oa_mean": round(float(np.mean(oas)), 2),
            "oa_std": round(float(np.std(oas, ddof=0)), 2),
            "aa_mean": round(float(np.mean(aas)), 2),
            "aa_std": round(float(np.std(aas, ddof=0)), 2),
            "kappa_mean": round(float(np.mean(kappas)), 2),
            "kappa_std": round(float(np.std(kappas, ddof=0)), 2),
            "macro_f1_mean": round(float(np.mean(f1s)), 2),
            "macro_f1_std": round(float(np.std(f1s, ddof=0)), 2),
        }
        rows.append(entry)
        summary_tree.setdefault(task, {}).setdefault(regime, {})[method] = entry

    # Macro summary per (regime, method)
    macro: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        macro.setdefault(row["regime"], {}).setdefault(row["method"], []).append(row)
    macro_summary: Dict[str, Dict[str, Any]] = {}
    for regime, by_m in macro.items():
        macro_summary[regime] = {}
        for m, mrows in by_m.items():
            macro_summary[regime][m] = {
                "tasks_completed": len(mrows),
                "mean_oa_pct": round(float(np.mean([x["oa_mean"] for x in mrows])), 2),
                "mean_aa_pct": round(float(np.mean([x["aa_mean"] for x in mrows])), 2),
                "mean_macro_f1_pct": round(float(np.mean([x["macro_f1_mean"] for x in mrows])), 2),
            }

    payload = {
        "protocol": "paper2_fullscale_cross_sensor_uda_and_fewshot_v1",
        "updated_at": _now_iso(),
        "completed_run_files": len(records),
        "macro_summary": macro_summary,
        "results": summary_tree,
    }
    (out_dir / "paper2_fullscale_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if rows:
        with (out_dir / "paper2_fullscale_table.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paper 2 Full-Scale Cross-Sensor UDA + Few-Shot Training")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--hyrank-dir", type=Path, default=Path(DEFAULT_PATHS["hyrank_dir"]))
    p.add_argument("--tasks", nargs="+", default=None, help="Explicit task list; default auto-selects WHU-Hi + HyRANK if present")
    p.add_argument("--methods", nargs="+", default=list(ALL_UDA_METHODS))
    p.add_argument("--fewshot-shots", nargs="*", type=int, default=[5, 10])
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--patch-size", type=int, default=11)
    p.add_argument("--feat-dim", type=int, default=256)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--fewshot-epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--src-per-class", type=int, default=4000)
    p.add_argument("--tgt-unlabeled-count", type=int, default=10000)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-label", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    p.add_argument("--progress-name", type=str, default="progress.json")
    p.add_argument("--resume", action="store_true", help="Skip already-completed run JSONs (enabled by default)")
    p.add_argument("--aggregate-only", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        summary = aggregate_fullscale_results(args.out_dir)
        print(json.dumps(summary["macro_summary"], indent=2), flush=True)
        return 0

    paths = dict(DEFAULT_PATHS)
    paths["hyrank_dir"] = str(args.hyrank_dir)
    hyrank_present = find_hyrank_files(args.hyrank_dir) is not None

    if args.tasks is not None:
        tasks = list(args.tasks)
    else:
        tasks = list(DEFAULT_WHU_TASKS) + (list(HYRANK_TASKS) if hyrank_present else [])

    # Build ordered job queue: per task -> 0-shot UDA -> few-shot (5-shot, 10-shot)
    queue: List[Tuple[str, str, str, int, int]] = []
    for task in tasks:
        for method in args.methods:
            for seed in args.seeds:
                queue.append((task, "0-shot", method, 0, seed))
        for shots in args.fewshot_shots:
            for fs_method in FEWSHOT_METHODS:
                for seed in args.seeds:
                    queue.append((task, f"{shots}-shot", fs_method, shots, seed))

    total_runs = len(queue)
    started_at = _now_iso()
    t_start = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    progress: Dict[str, Any] = {
        "status": "running",
        "pid": os.getpid(),
        "gpu": args.gpu_label,
        "device": str(device),
        "hyrank_detected": hyrank_present,
        "active_tasks": tasks,
        "started_at": started_at,
        "updated_at": started_at,
        "elapsed_sec": 0.0,
        "eta_sec": None,
        "completed_runs": 0,
        "skipped_existing": 0,
        "total_runs": total_runs,
        "pct_complete": 0.0,
        "current_run": None,
        "last_completed_run": None,
    }
    write_progress_atomic(args.out_dir, progress, args.progress_name)

    completed = 0
    executed_this_session = 0
    pair_cache: Dict[str, Dict[str, Any]] = {}

    try:
        for task, regime, method, shots, seed in queue:
            run_file = args.out_dir / "runs" / task / regime / method / f"seed_{seed}.json"
            if run_file.exists():
                completed += 1
                progress["completed_runs"] = completed
                progress["skipped_existing"] += 1
                progress["pct_complete"] = round(100.0 * completed / max(1, total_runs), 2)
                continue

            if task not in pair_cache:
                pair_cache.clear()  # keep peak RAM low
                print(f"[LOAD] Loading real domain pair: {task}", flush=True)
                pair_cache[task] = load_fullscale_pair(task, paths=paths)

            pair = pair_cache[task]
            progress["current_run"] = f"{task}/{regime}/{method}/seed_{seed}"
            progress["updated_at"] = _now_iso()
            write_progress_atomic(args.out_dir, progress, args.progress_name)

            if regime == "0-shot":
                ckpt_path = (
                    args.out_dir / "checkpoints" / task / method / f"seed_{seed}.pt"
                    if method in ("Source-Only", "WSP-CGA")
                    else None
                )
                rec = run_single_zero_shot(
                    method,
                    pair,
                    seed,
                    device,
                    patch_size=args.patch_size,
                    feat_dim=args.feat_dim,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    src_per_class=args.src_per_class,
                    tgt_unlabeled_count=args.tgt_unlabeled_count,
                    ckpt_out=ckpt_path,
                )
            else:
                base_method = "Source-Only" if method == "Source-Only+FT" else "WSP-CGA"
                init_ckpt = args.out_dir / "checkpoints" / task / base_method / f"seed_{seed}.pt"
                rec = run_single_fewshot(
                    method,
                    pair,
                    seed,
                    shots,
                    init_ckpt,
                    device,
                    patch_size=args.patch_size,
                    fewshot_epochs=args.fewshot_epochs,
                )

            run_file.parent.mkdir(parents=True, exist_ok=True)
            run_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            if device.type == "cuda":
                torch.cuda.empty_cache()

            completed += 1
            executed_this_session += 1
            elapsed = time.perf_counter() - t_start
            avg_sec = elapsed / max(1, executed_this_session)
            eta = avg_sec * (total_runs - completed)
            m = rec["metrics"]
            print(
                f"[DONE {completed}/{total_runs}] {task}/{regime}/{method}/s{seed} "
                f"oa={100*m['oa']:.2f}% aa={100*m['aa']:.2f}% f1={100*m['macro_f1']:.2f}% "
                f"kappa={100*m['kappa']:.2f}% time={rec['train_time_sec']:.1f}s",
                flush=True,
            )
            progress.update(
                {
                    "updated_at": _now_iso(),
                    "elapsed_sec": round(elapsed, 1),
                    "eta_sec": round(eta, 1),
                    "completed_runs": completed,
                    "pct_complete": round(100.0 * completed / max(1, total_runs), 2),
                    "last_completed_run": {
                        "id": f"{task}/{regime}/{method}/seed_{seed}",
                        "oa_pct": round(100.0 * m["oa"], 2),
                        "aa_pct": round(100.0 * m["aa"], 2),
                        "macro_f1_pct": round(100.0 * m["macro_f1"], 2),
                        "kappa_pct": round(100.0 * m["kappa"], 2),
                        "train_time_sec": rec["train_time_sec"],
                    },
                }
            )
            write_progress_atomic(args.out_dir, progress, args.progress_name)

            # Periodically refresh live summary table
            if completed % 6 == 0 or completed == total_runs:
                aggregate_fullscale_results(args.out_dir)

        summary = aggregate_fullscale_results(args.out_dir)
        progress.update(
            {
                "status": "completed",
                "current_run": None,
                "updated_at": _now_iso(),
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "eta_sec": 0.0,
                "completed_runs": completed,
                "pct_complete": 100.0,
                "macro_summary": summary["macro_summary"],
            }
        )
        write_progress_atomic(args.out_dir, progress, args.progress_name)
        print("[ALL DONE] Paper 2 full-scale training completed.", flush=True)
        return 0
    except Exception as exc:
        progress.update(
            {
                "status": "failed",
                "updated_at": _now_iso(),
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
        )
        write_progress_atomic(args.out_dir, progress, args.progress_name)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
