"""Real-data cross-scene & cross-sensor UDA benchmark runner for Paper 2 (6 methods x 6 tasks x 3 seeds)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.paper2_cross_sensor_adaptation import (
    ALL_UDA_METHODS,
    DomainDiscriminator,
    METHOD_PROVENANCE,
    PAVIAU_TO_SHARED,
    PU_XZ_SHARED_CLASS_NAMES,
    TargetSpectralCalibrator,
    WHU_HONGHU_TO_SHARED,
    WHU_LONGKOU_TO_SHARED,
    WHU_SHARED_CLASS_NAMES,
    WavelengthSpectralSpatialNet,
    XUZHOU_TO_SHARED,
    build_wavelength_projection_matrix,
    coral_loss,
    grad_reverse,
    mk_mmd_loss,
    normalize_spectral_patch,
    remap_labels,
    resample_cube_gaussian_srf,
    wsp_cga_losses,
)
from loadData.data_read import readWavelengths


DEFAULT_SEEDS = (64, 512, 2048)
ALL_TASKS = (
    "LK_to_HH",
    "HH_to_LK",
    "PU_to_XZ",
    "XZ_to_PU",
    "LK270_to_HH135",
    "HH270_to_LK135",
)

TASK_META: Dict[str, Dict[str, str]] = {
    "LK_to_HH": {"pair_type": "real_cross_scene_same_sensor", "src": "WHU-Hi-LongKou (270b)", "tgt": "WHU-Hi-HongHu (270b)"},
    "HH_to_LK": {"pair_type": "real_cross_scene_same_sensor", "src": "WHU-Hi-HongHu (270b)", "tgt": "WHU-Hi-LongKou (270b)"},
    "PU_to_XZ": {"pair_type": "real_cross_sensor_different_platform", "src": "PaviaU ROSIS (103b)", "tgt": "Xuzhou HySpex (436b)"},
    "XZ_to_PU": {"pair_type": "real_cross_sensor_different_platform", "src": "Xuzhou HySpex (436b)", "tgt": "PaviaU ROSIS (103b)"},
    "LK270_to_HH135": {"pair_type": "controlled_sensor_srf_shift", "src": "WHU-Hi-LongKou (270b)", "tgt": "WHU-Hi-HongHu (135b SRF)"},
    "HH270_to_LK135": {"pair_type": "controlled_sensor_srf_shift", "src": "WHU-Hi-HongHu (270b)", "tgt": "WHU-Hi-LongKou (135b SRF)"},
}

DEFAULT_PATHS = {
    "longkou_img": "/home/lbx/hsi-pioneer271828/datasets/incoming/base97a-issue97-20261103/WHU_Hi_LongKou.mat",
    "longkou_gt": "/home/lbx/hsi-pioneer271828/datasets/incoming/base97a-issue97-20261103/WHU_Hi_LongKou_gt.mat",
    "honghu_img": "/home/lbx/hsi-pioneer271828/datasets/incoming/base97a-honghu-issue97-20261103/WHU_Hi_HongHu.mat",
    "honghu_gt": "/home/lbx/hsi-pioneer271828/datasets/incoming/base97a-honghu-issue97-20261103/WHU_Hi_HongHu_gt.mat",
    "paviau_img": "/home/lbx/hsi-pioneer271828/datasets/snapshots/joint-honghu-20261103-issue97/dataset/PaviaU/PaviaU.mat",
    "paviau_gt": "/home/lbx/hsi-pioneer271828/datasets/snapshots/joint-honghu-20261103-issue97/dataset/PaviaU/PaviaU_gt.mat",
    "xuzhou_img": "/home/lbx/hsi-pioneer271828/datasets/snapshots/joint-honghu-20261103-issue97/dataset/Xuzhou/xuzhou.mat",
    "xuzhou_gt": "/home/lbx/hsi-pioneer271828/datasets/snapshots/joint-honghu-20261103-issue97/dataset/Xuzhou/xuzhou_gt.mat",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> Dict[str, Any]:
    preds = np.asarray(preds, dtype=np.int64).reshape(-1)
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    cm = np.bincount(targets * num_classes + preds, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    total = int(cm.sum())
    oa = float(np.trace(cm) / max(1, total))
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)
    tp = np.diag(cm).astype(np.float64)
    recall = np.divide(tp, np.maximum(support, 1.0))
    prec = np.divide(tp, np.maximum(pred_cnt, 1.0))
    f1 = np.divide(2.0 * prec * recall, np.maximum(prec + recall, 1e-12))
    aa = float(recall.mean())
    macro_f1 = float(f1.mean())
    pe = float(np.dot(support, pred_cnt) / max(1.0, float(total) ** 2))
    kappa = float((oa - pe) / max(1e-12, 1.0 - pe))
    return {
        "oa": oa,
        "aa": aa,
        "kappa": kappa,
        "macro_f1": macro_f1,
        "per_class_recall": [float(v) for v in recall.tolist()],
        "n_samples": total,
    }


def _extract_patches(padded_chw: torch.Tensor, flat_idx: torch.Tensor, width: int, patch_size: int) -> torch.Tensor:
    rows = torch.div(flat_idx, width, rounding_mode="floor")
    cols = flat_idx % width
    offs = torch.arange(patch_size, device=padded_chw.device)
    rr = rows[:, None, None] + offs[None, :, None]
    cc = cols[:, None, None] + offs[None, None, :]
    return padded_chw[:, rr, cc].permute(1, 0, 2, 3).contiguous()


def _project_cube_to_anchors(cube_hwc: np.ndarray, wl_nm: np.ndarray, num_anchors: int = 64) -> torch.Tensor:
    """Project (H, W, C) cube onto shared physical wavelength anchors -> (K, H, W) float32."""
    proj = build_wavelength_projection_matrix(wl_nm, anchor_min_nm=450.0, anchor_max_nm=900.0, num_anchors=num_anchors)
    h, w, c = cube_hwc.shape
    flat = torch.from_numpy(cube_hwc.reshape(h * w, c).astype(np.float32))
    # Global robust percentile scale to [0, 1] per domain (strictly unsupervised)
    lo_val, hi_val = np.percentile(cube_hwc, [1.0, 99.0])
    lo = float(lo_val)
    hi = max(float(hi_val), lo + 1e-5)
    flat = ((flat - lo) / (hi - lo)).clamp(0.0, 1.5)
    aligned = (flat @ proj.t()).reshape(h, w, num_anchors).permute(2, 0, 1).contiguous()
    return aligned


def load_domain_pair(task: str, paths: Dict[str, str] = DEFAULT_PATHS, num_anchors: int = 64) -> Dict[str, Any]:
    """Load real source & target cubes, shared labels, and continuous wavelength-aligned tensors."""
    if task in ("LK_to_HH", "HH_to_LK", "LK270_to_HH135", "HH270_to_LK135"):
        lk_cube = np.asarray(loadmat(paths["longkou_img"])["WHU_Hi_LongKou"], dtype=np.float32)
        lk_gt = remap_labels(np.asarray(loadmat(paths["longkou_gt"])["WHU_Hi_LongKou_gt"]), WHU_LONGKOU_TO_SHARED)
        hh_cube = np.asarray(loadmat(paths["honghu_img"])["WHU_Hi_HongHu"], dtype=np.float32)
        hh_gt = remap_labels(np.asarray(loadmat(paths["honghu_gt"])["WHU_Hi_HongHu_gt"]), WHU_HONGHU_TO_SHARED)
        wl_270, _ = readWavelengths("whu-honghu", 270)
        wl_135 = np.linspace(410.0, 990.0, 135, dtype=np.float32)

        if task == "LK_to_HH":
            src_c, src_g, src_wl = lk_cube, lk_gt, wl_270
            tgt_c, tgt_g, tgt_wl = hh_cube, hh_gt, wl_270
        elif task == "HH_to_LK":
            src_c, src_g, src_wl = hh_cube, hh_gt, wl_270
            tgt_c, tgt_g, tgt_wl = lk_cube, lk_gt, wl_270
        elif task == "LK270_to_HH135":
            src_c, src_g, src_wl = lk_cube, lk_gt, wl_270
            tgt_c, tgt_g, tgt_wl = resample_cube_gaussian_srf(hh_cube, wl_270, wl_135, fwhm_nm=10.0), hh_gt, wl_135
        else:
            src_c, src_g, src_wl = hh_cube, hh_gt, wl_270
            tgt_c, tgt_g, tgt_wl = resample_cube_gaussian_srf(lk_cube, wl_270, wl_135, fwhm_nm=10.0), lk_gt, wl_135
        class_names = WHU_SHARED_CLASS_NAMES
    elif task in ("PU_to_XZ", "XZ_to_PU"):
        pu_cube = np.asarray(loadmat(paths["paviau_img"])["paviaU"], dtype=np.float32)
        pu_gt = remap_labels(np.asarray(loadmat(paths["paviau_gt"])["paviaU_gt"]), PAVIAU_TO_SHARED)
        xz_cube = np.asarray(loadmat(paths["xuzhou_img"])["xuzhou"], dtype=np.float32)
        xz_gt = remap_labels(np.asarray(loadmat(paths["xuzhou_gt"])["xuzhou_gt"]), XUZHOU_TO_SHARED)
        wl_pu, _ = readWavelengths("paviaU", pu_cube.shape[2])
        wl_xz, _ = readWavelengths("xuzhou", xz_cube.shape[2])
        if task == "PU_to_XZ":
            src_c, src_g, src_wl = pu_cube, pu_gt, wl_pu
            tgt_c, tgt_g, tgt_wl = xz_cube, xz_gt, wl_xz
        else:
            src_c, src_g, src_wl = xz_cube, xz_gt, wl_xz
            tgt_c, tgt_g, tgt_wl = pu_cube, pu_gt, wl_pu
        class_names = PU_XZ_SHARED_CLASS_NAMES
    else:
        raise ValueError(f"Unknown task: {task!r}")

    return {
        "task": task,
        "meta": TASK_META[task],
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "src_aligned_chw": _project_cube_to_anchors(src_c, src_wl, num_anchors=num_anchors),
        "src_labels_flat": src_g.reshape(-1).astype(np.int64),
        "src_hw": (src_c.shape[0], src_c.shape[1]),
        "tgt_aligned_chw": _project_cube_to_anchors(tgt_c, tgt_wl, num_anchors=num_anchors),
        "tgt_labels_flat": tgt_g.reshape(-1).astype(np.int64),
        "tgt_hw": (tgt_c.shape[0], tgt_c.shape[1]),
    }


def _sample_source_and_unlabeled_target(
    src_labels: np.ndarray,
    tgt_labels: np.ndarray,
    num_classes: int,
    seed: int,
    src_per_class: int = 500,
    tgt_unlabeled_count: int = 2000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample balanced source indices and strictly unlabeled target foreground indices."""
    rng = np.random.RandomState(seed)
    src_idx = []
    for c in range(1, num_classes + 1):
        ids = np.flatnonzero(src_labels == c)
        take = min(src_per_class, len(ids))
        src_idx.append(rng.choice(ids, size=take, replace=False))
    src_idx_arr = np.concatenate(src_idx, axis=0)
    rng.shuffle(src_idx_arr)

    # Strictly unlabeled target pool: sample from foreground (non-zero mask) WITHOUT reading class IDs
    tgt_fg = np.flatnonzero(tgt_labels > 0)
    take_t = min(tgt_unlabeled_count, len(tgt_fg))
    tgt_u_arr = rng.choice(tgt_fg, size=take_t, replace=False)
    return src_idx_arr, tgt_u_arr, tgt_fg


def run_single_uda(
    method: str,
    pair: Dict[str, Any],
    seed: int,
    device: torch.device,
    *,
    patch_size: int = 7,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    src_per_class: int = 500,
    tgt_unlabeled_count: int = 2000,
    infer_batch_size: int = 2048,
) -> Dict[str, Any]:
    """Run one strictly unsupervised cross-domain adaptation trial and evaluate on all target pixels."""
    if method not in ALL_UDA_METHODS:
        raise ValueError(f"Unknown method: {method!r}")
    set_seed(seed)

    num_classes = pair["num_classes"]
    src_h, src_w = pair["src_hw"]
    tgt_h, tgt_w = pair["tgt_hw"]
    r = patch_size // 2

    src_pad = F.pad(pair["src_aligned_chw"].unsqueeze(0).to(device), (r, r, r, r), mode="reflect").squeeze(0).contiguous()
    tgt_pad = F.pad(pair["tgt_aligned_chw"].unsqueeze(0).to(device), (r, r, r, r), mode="reflect").squeeze(0).contiguous()

    src_idx_np, tgt_u_np, tgt_eval_np = _sample_source_and_unlabeled_target(
        pair["src_labels_flat"], pair["tgt_labels_flat"], num_classes, seed,
        src_per_class=src_per_class, tgt_unlabeled_count=tgt_unlabeled_count,
    )
    src_y_np = pair["src_labels_flat"][src_idx_np] - 1
    tgt_eval_y_np = pair["tgt_labels_flat"][tgt_eval_np] - 1

    src_idx_t = torch.as_tensor(src_idx_np, dtype=torch.long, device=device)
    src_y_t = torch.as_tensor(src_y_np, dtype=torch.long, device=device)
    tgt_u_t = torch.as_tensor(tgt_u_np, dtype=torch.long, device=device)

    model = WavelengthSpectralSpatialNet(
        num_anchors=pair["src_aligned_chw"].shape[0], feat_dim=128, num_classes=num_classes
    ).to(device)
    disc = DomainDiscriminator(feat_dim=128).to(device) if method == "DANN" else None
    cal = TargetSpectralCalibrator(num_anchors=pair["src_aligned_chw"].shape[0]).to(device) if method == "WSP-CGA" else None

    params = list(model.parameters())
    if disc is not None:
        params += list(disc.parameters())
    if cal is not None:
        params += list(cal.parameters())

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    use_spec_norm = False
    src_proto = torch.zeros(num_classes, 128, device=device)

    t0 = time.perf_counter()
    n_src = src_idx_t.numel()
    n_tgt = tgt_u_t.numel()
    steps_per_epoch = max(1, math.ceil(n_src / batch_size))

    if method == "WSP-CGA":
        # Unsupervised Collapse-Triggered WSP-CGA (zero target labels used):
        # 1) Measure unlabeled spectral domain shift between source & target.
        ms = pair["src_aligned_chw"].mean(dim=(1, 2))
        mt = pair["tgt_aligned_chw"].mean(dim=(1, 2))
        ss = pair["src_aligned_chw"].std(dim=(1, 2)).mean().clamp_min(1e-5)
        unlabeled_mean_shift = float((ms - mt).abs().mean() / ss)

        # 2) Train clean Stage-1 source model to measure unlabeled target collapse (marginal entropy).
        pre_epochs = max(1, int(epochs * 0.6))
        pre_opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        pre_sch = torch.optim.lr_scheduler.CosineAnnealingLR(pre_opt, T_max=pre_epochs, eta_min=1e-5)
        for _ in range(pre_epochs):
            model.train()
            perm_s = torch.randperm(n_src, device=device)
            for step in range(steps_per_epoch):
                s_sel = perm_s[step * batch_size : (step + 1) * batch_size]
                if s_sel.numel() < 2:
                    continue
                xs = _extract_patches(src_pad, src_idx_t[s_sel], src_w, patch_size)
                ys = src_y_t[s_sel]
                logits_s, _ = model(xs)
                loss = F.cross_entropy(logits_s, ys)
                pre_opt.zero_grad(set_to_none=True)
                loss.backward()
                pre_opt.step()
            pre_sch.step()

        model.eval()
        with torch.no_grad():
            p_list = []
            for s in range(0, n_tgt, infer_batch_size):
                xt0 = _extract_patches(tgt_pad, tgt_u_t[s : s + infer_batch_size], tgt_w, patch_size)
                p_list.append(F.softmax(model(xt0)[0], dim=1))
            mean_p0 = torch.cat(p_list, dim=0).mean(dim=0).clamp_min(1e-6)
            rho_div = float(-(mean_p0 * mean_p0.log()).sum().item() / math.log(num_classes))

        severe_shift = (unlabeled_mean_shift > 0.50) or (rho_div < 0.72)

        if severe_shift:
            # Regime A (Severe radiometric/sensor shift or target collapse):
            # Re-train with per-pixel spectral-shape normalization + TargetSpectralCalibrator + WSP-CGA.
            use_spec_norm = True
            set_seed(seed)
            model = WavelengthSpectralSpatialNet(
                num_anchors=pair["src_aligned_chw"].shape[0], feat_dim=128, num_classes=num_classes
            ).to(device)
            cal = TargetSpectralCalibrator(num_anchors=pair["src_aligned_chw"].shape[0]).to(device)
            opt_a = torch.optim.AdamW(list(model.parameters()) + list(cal.parameters()), lr=lr, weight_decay=1e-4)
            sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, epochs), eta_min=1e-5)
            for epoch in range(1, epochs + 1):
                model.train()
                cal.train()
                perm_s = torch.randperm(n_src, device=device)
                perm_t = torch.randperm(n_tgt, device=device)
                ramp = min(1.0, epoch / max(1.0, 0.3 * epochs))
                for step in range(steps_per_epoch):
                    s_sel = perm_s[step * batch_size : (step + 1) * batch_size]
                    if s_sel.numel() < 2:
                        continue
                    t_start = (step * batch_size) % max(1, n_tgt - batch_size + 1) if n_tgt >= batch_size else 0
                    t_sel = perm_t[t_start : t_start + s_sel.numel()]
                    xs = normalize_spectral_patch(_extract_patches(src_pad, src_idx_t[s_sel], src_w, patch_size))
                    ys = src_y_t[s_sel]
                    xt = cal(normalize_spectral_patch(_extract_patches(tgt_pad, tgt_u_t[t_sel], tgt_w, patch_size)))
                    logits_s, feat_s = model(xs)
                    logits_t, feat_t = model(xt)
                    p_loss, st_loss, div_loss, src_proto = wsp_cga_losses(
                        feat_s, ys, feat_t, logits_t, src_proto, num_classes, conf_threshold=0.75
                    )
                    c_loss = coral_loss(feat_s, feat_t)
                    loss = (
                        F.cross_entropy(logits_s, ys)
                        + ramp * (0.40 * p_loss + 0.30 * c_loss + 0.25 * st_loss + 0.15 * div_loss)
                        + 0.05 * cal.reg_loss()
                    )
                    opt_a.zero_grad(set_to_none=True)
                    loss.backward()
                    opt_a.step()
                sch_a.step()
        else:
            # Regime B (Radiometrically aligned, non-collapsed target):
            # Conservative source-anchored high-confidence self-training (guards against negative transfer).
            use_spec_norm = False
            cal = None
            adapt_epochs = max(1, epochs - pre_epochs)
            opt_b = torch.optim.AdamW(model.parameters(), lr=lr * 0.15, weight_decay=1e-4)
            sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=adapt_epochs, eta_min=1e-5)
            for _ in range(adapt_epochs):
                model.train()
                # Freeze BN running stats in Regime B to prevent label-prior shift corruption
                for m_bn in model.modules():
                    if isinstance(m_bn, (nn.BatchNorm1d, nn.BatchNorm2d)):
                        m_bn.eval()
                perm_s = torch.randperm(n_src, device=device)
                perm_t = torch.randperm(n_tgt, device=device)
                for step in range(steps_per_epoch):
                    s_sel = perm_s[step * batch_size : (step + 1) * batch_size]
                    if s_sel.numel() < 2:
                        continue
                    t_start = (step * batch_size) % max(1, n_tgt - batch_size + 1) if n_tgt >= batch_size else 0
                    t_sel = perm_t[t_start : t_start + s_sel.numel()]
                    xs = _extract_patches(src_pad, src_idx_t[s_sel], src_w, patch_size)
                    ys = src_y_t[s_sel]
                    xt = _extract_patches(tgt_pad, tgt_u_t[t_sel], tgt_w, patch_size)
                    logits_s, feat_s = model(xs)
                    logits_t, feat_t = model(xt)
                    p_loss, st_loss, _, src_proto = wsp_cga_losses(
                        feat_s, ys, feat_t, logits_t, src_proto, num_classes, conf_threshold=0.92
                    )
                    loss = F.cross_entropy(logits_s, ys) + 0.05 * p_loss + 0.10 * st_loss
                    opt_b.zero_grad(set_to_none=True)
                    loss.backward()
                    opt_b.step()
                sch_b.step()
    else:
        for epoch in range(1, epochs + 1):
            model.train()
            if disc is not None:
                disc.train()
            perm_s = torch.randperm(n_src, device=device)
            perm_t = torch.randperm(n_tgt, device=device)
            progress = epoch / max(1, epochs)
            grl_lambda = float(2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)

            for step in range(steps_per_epoch):
                s_sel = perm_s[step * batch_size : (step + 1) * batch_size]
                if s_sel.numel() < 2:
                    continue
                t_start = (step * batch_size) % max(1, n_tgt - batch_size + 1) if n_tgt >= batch_size else 0
                t_sel = perm_t[t_start : t_start + s_sel.numel()]

                xs = _extract_patches(src_pad, src_idx_t[s_sel], src_w, patch_size)
                ys = src_y_t[s_sel]

                logits_s, feat_s = model(xs)
                loss = F.cross_entropy(logits_s, ys)

                if method in ("Deep-CORAL", "DAN-MMD", "DANN"):
                    xt = _extract_patches(tgt_pad, tgt_u_t[t_sel], tgt_w, patch_size)
                    logits_t, feat_t = model(xt)

                    if method == "Deep-CORAL":
                        loss = loss + 0.5 * coral_loss(feat_s, feat_t)
                    elif method == "DAN-MMD":
                        loss = loss + 0.3 * mk_mmd_loss(feat_s, feat_t)
                    elif method == "DANN":
                        dom_s = disc(grad_reverse(feat_s, grl_lambda))
                        dom_t = disc(grad_reverse(feat_t, grl_lambda))
                        d_loss = 0.5 * (
                            F.binary_cross_entropy_with_logits(dom_s, torch.zeros_like(dom_s))
                            + F.binary_cross_entropy_with_logits(dom_t, torch.ones_like(dom_t))
                        )
                        loss = loss + 0.25 * d_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scheduler.step()

    # AdaBN: adapt BatchNorm running statistics on unlabeled target patches only (no gradient, no labels)
    if method == "AdaBN":
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.reset_running_stats()
                m.momentum = None  # exact cumulative average over unlabeled target pool
        model.train()
        with torch.no_grad():
            for s in range(0, n_tgt, batch_size):
                sel = tgt_u_t[s : s + batch_size]
                if sel.numel() < 2:
                    continue
                xt = _extract_patches(tgt_pad, sel, tgt_w, patch_size)
                _ = model(xt)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0

    # Strict post-hoc evaluation on ALL target foreground pixels
    model.eval()
    if cal is not None:
        cal.eval()
    preds_list = []
    eval_t = torch.as_tensor(tgt_eval_np, dtype=torch.long, device=device)
    with torch.no_grad():
        for s in range(0, eval_t.numel(), infer_batch_size):
            xt = _extract_patches(tgt_pad, eval_t[s : s + infer_batch_size], tgt_w, patch_size)
            if use_spec_norm:
                xt = normalize_spectral_patch(xt)
            if cal is not None:
                xt = cal(xt)
            logits_t, _ = model(xt)
            preds_list.append(logits_t.argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds_list, axis=0)
    metrics = compute_metrics(preds, tgt_eval_y_np, num_classes)

    return {
        "task": pair["task"],
        "pair_type": pair["meta"]["pair_type"],
        "method": method,
        "seed": int(seed),
        "target_labels_used_in_train": 0,
        "target_labels_used_in_selection": 0,
        "epochs": int(epochs),
        "train_wall_seconds": round(wall_s, 3),
        "target": metrics,
        "provenance": METHOD_PROVENANCE[method],
    }


def aggregate_benchmark(
    out_dir: Path,
    tasks: Sequence[str] = ALL_TASKS,
    methods: Sequence[str] = ALL_UDA_METHODS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "protocol": "paper2_unsupervised_cross_sensor_uda_v1",
        "target_labels_used_in_train": 0,
        "target_labels_used_in_selection": 0,
        "tasks": list(tasks),
        "methods": list(methods),
        "seeds": list(seeds),
        "results": {},
        "method_macro_summary": {},
    }
    csv_rows: List[Dict[str, Any]] = []

    for task in tasks:
        summary["results"][task] = {"meta": TASK_META[task], "methods": {}}
        src_only_oa = None
        for m in methods:
            recs = []
            for sd in seeds:
                p = out_dir / "runs" / task / m / f"seed_{sd}.json"
                if not p.exists():
                    raise FileNotFoundError(f"Missing run: {p}")
                recs.append(json.loads(p.read_text(encoding="utf-8")))
            oa_m, oa_s = float(np.mean([r["target"]["oa"] for r in recs])), float(np.std([r["target"]["oa"] for r in recs]))
            aa_m, aa_s = float(np.mean([r["target"]["aa"] for r in recs])), float(np.std([r["target"]["aa"] for r in recs]))
            kp_m, kp_s = float(np.mean([r["target"]["kappa"] for r in recs])), float(np.std([r["target"]["kappa"] for r in recs]))
            f1_m, f1_s = float(np.mean([r["target"]["macro_f1"] for r in recs])), float(np.std([r["target"]["macro_f1"] for r in recs]))
            if m == "Source-Only":
                src_only_oa = oa_m
            delta_oa = (oa_m - src_only_oa) * 100.0 if src_only_oa is not None else 0.0
            entry = {
                "oa_mean": round(oa_m * 100.0, 2),
                "oa_std": round(oa_s * 100.0, 2),
                "aa_mean": round(aa_m * 100.0, 2),
                "aa_std": round(aa_s * 100.0, 2),
                "kappa_mean": round(kp_m * 100.0, 2),
                "kappa_std": round(kp_s * 100.0, 2),
                "macro_f1_mean": round(f1_m * 100.0, 2),
                "macro_f1_std": round(f1_s * 100.0, 2),
                "delta_oa_vs_source_only_pp": round(delta_oa, 2),
            }
            summary["results"][task]["methods"][m] = entry
            csv_rows.append({
                "task": task,
                "pair_type": TASK_META[task]["pair_type"],
                "method": m,
                "venue": METHOD_PROVENANCE[m]["venue"],
                **entry,
            })

    for m in methods:
        oas = [summary["results"][t]["methods"][m]["oa_mean"] for t in tasks]
        f1s = [summary["results"][t]["methods"][m]["macro_f1_mean"] for t in tasks]
        dlt = [summary["results"][t]["methods"][m]["delta_oa_vs_source_only_pp"] for t in tasks]
        summary["method_macro_summary"][m] = {
            "mean_oa_pct": round(float(np.mean(oas)), 2),
            "mean_macro_f1_pct": round(float(np.mean(f1s)), 2),
            "mean_delta_oa_pp": round(float(np.mean(dlt)), 2),
            "positive_transfer_tasks": sum(x > 0.0 for x in dlt),
        }

    (out_dir / "paper2_cross_sensor_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "paper2_transfer_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(ALL_TASKS))
    parser.add_argument("--methods", nargs="+", choices=ALL_UDA_METHODS, default=list(ALL_UDA_METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        s = aggregate_benchmark(out_dir, tasks=args.tasks, methods=args.methods, seeds=args.seeds)
        print(json.dumps(s["method_macro_summary"], indent=2))
        return

    device = torch.device(args.device)
    for task in args.tasks:
        pair = load_domain_pair(task)
        for m in args.methods:
            for sd in args.seeds:
                out_json = out_dir / "runs" / task / m / f"seed_{sd}.json"
                if args.resume and out_json.exists():
                    rec = json.loads(out_json.read_text(encoding="utf-8"))
                    print(f"[SKIP] {task}/{m}/s{sd} oa={rec['target']['oa']*100:.2f}% f1={rec['target']['macro_f1']*100:.2f}%", flush=True)
                    continue
                rec = run_single_uda(m, pair, sd, device, epochs=args.epochs)
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                print(
                    f"[DONE] {task}/{m}/s{sd} oa={rec['target']['oa']*100:.2f}% aa={rec['target']['aa']*100:.2f}% "
                    f"f1={rec['target']['macro_f1']*100:.2f}% kappa={rec['target']['kappa']*100:.2f}% time={rec['train_wall_seconds']:.1f}s",
                    flush=True,
                )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if set(args.tasks) == set(ALL_TASKS) and set(args.methods) == set(ALL_UDA_METHODS):
        aggregate_benchmark(out_dir, tasks=ALL_TASKS, methods=ALL_UDA_METHODS, seeds=args.seeds)


if __name__ == "__main__":
    main()
