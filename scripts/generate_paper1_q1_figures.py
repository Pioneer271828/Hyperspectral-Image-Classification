"""Generate 600-DPI IEEE TGRS publication figures (Figs. 1-5) for Paper 1.

Runs real forward inference on authorized LXC checkpoints (Baseline no-residual vs.
M4 Region-Residual step-2103) to produce full-scene classification maps, zoomed
error-correction maps, and region-residual mechanism heatmaps, plus audited
continuation trajectory and RTX 4090 deployment/Pareto figures.

Optional CLI hooks (--sota-preds-dir, --sota-json, --final-ckpt-dir, --tail-json)
allow one-command re-rendering when additional SOTA or continuation runs finish.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loadData.dataset_registry import DATASETS
from model.bn_calibration import CONTEXT, POLICY, calibrate_denoise
from model.region_pixel_alignment import broadcast_regions, pool_regions
from model.research_config import ResearchConfig

SCENES = ("paviaU", "xuzhou", "whu-honghu")
SCENE_TITLES = {
    "paviaU": "Pavia University",
    "xuzhou": "Xuzhou",
    "whu-honghu": "WHU-Hi-HongHu",
}
SCENE_RGB_BANDS = {
    "paviaU": (55, 35, 15),
    "xuzhou": (120, 65, 25),
    "whu-honghu": (110, 65, 25),
}
CLASS_COUNTS = {"paviaU": 9, "xuzhou": 9, "whu-honghu": 22}

# Distinct, high-contrast publication palette for up to 22 land-cover classes (index 0 = background)
CLASS_PALETTE = [
    "#F3F4F6",  # 0: unlabeled
    "#E6194B", "#3CB44B", "#FFE119", "#4363D8", "#F58231",
    "#911EB4", "#42D4F4", "#F032E6", "#BFEF45", "#FABED4",
    "#469990", "#DCBEFF", "#9A6324", "#FFFAC8", "#800000",
    "#AAFFC3", "#808000", "#FFD8B1", "#000075", "#A9A9A9",
    "#1B9E77", "#D95F02",
]


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _set_ieee_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.4,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 600) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {}
    for ext, kwargs in (
        ("png", {"format": "png", "dpi": dpi}),
        ("svg", {"format": "svg"}),
        ("pdf", {"format": "pdf"}),
    ):
        target = out_dir / f"{stem}.{ext}"
        fig.savefig(target, **kwargs)
        record[ext] = {
            "path": target.name,
            "bytes": target.stat().st_size,
            "sha256": _sha256_file(target),
        }
    plt.close(fig)
    return record


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    # Prefer GPU 2 or 3 first, requiring >= 4.0 GiB free so we never contend with active jobs.
    preferred = [2, 3, 1, 4, 5, 6, 0, 7]
    n_gpu = torch.cuda.device_count()
    for idx in preferred:
        if idx >= n_gpu:
            continue
        try:
            free_b, _ = torch.cuda.mem_get_info(idx)
            if free_b >= int(4.0 * 1024**3):
                return torch.device(f"cuda:{idx}")
        except Exception:
            continue
    return torch.device("cpu")


def _load_scene_raw(data_root: Path, scene: str) -> tuple[np.ndarray, np.ndarray]:
    stem, key, _, _ = DATASETS[scene]
    cube = np.asarray(loadmat(data_root / f"{stem}.mat", variable_names=[key])[key], dtype=np.float32)
    gt = np.asarray(loadmat(data_root / f"{stem}_gt.mat", variable_names=[f"{key}_gt"])[f"{key}_gt"], dtype=np.int32)
    return cube, gt


def _false_color(cube: np.ndarray, bands: tuple[int, int, int]) -> np.ndarray:
    rgb = np.stack([cube[:, :, min(b, cube.shape[2] - 1)] for b in bands], axis=-1).astype(np.float32)
    out = np.zeros_like(rgb)
    for c in range(3):
        ch = rgb[:, :, c]
        lo, hi = np.percentile(ch, [2.0, 98.0])
        out[:, :, c] = np.clip((ch - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return out


def _extract_state_dict(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    for key in ("best_model", "model", "model_state", "state_dict"):
        if key in ckpt and isinstance(ckpt[key], dict):
            return ckpt[key]
    raise ValueError(f"Unrecognized checkpoint structure; keys={list(ckpt.keys())}")


def _build_and_calibrate_model(
    config_path: Path,
    ckpt_path: Path,
    mode: str,
    prepared_items: dict[str, dict[str, Any]],
    device: torch.device,
):
    raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    raw_cfg["model"]["region_residual_mode"] = mode
    raw_cfg["device"] = "cuda" if device.type == "cuda" else "cpu"
    config = ResearchConfig.from_dict(raw_cfg)
    model = config.build_model(CLASS_COUNTS)
    pkt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = _extract_state_dict(pkt)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    obs = {
        name: {k: prepared_items[name][k] for k in ("net_input", "wavelengths", "fwhm")}
        for name in SCENES
    }
    cal_model, _ = calibrate_denoise(
        model,
        obs,
        mode=POLICY,
        context=CONTEXT,
        source_checkpoint_sha256=_sha256_file(ckpt_path),
    )
    cal_model.eval()
    return cal_model


def _superpixel_ids_from_q(Q: torch.Tensor, height: int, width: int) -> np.ndarray:
    if Q.is_sparse:
        q = Q.coalesce()
        idx = q.indices().cpu().numpy()
        val = q.values().cpu().numpy()
        n_px = height * width
        best_v = np.full(n_px, -1.0, dtype=np.float32)
        best_c = np.zeros(n_px, dtype=np.int32)
        for r, c, v in zip(idx[0], idx[1], val):
            if v > best_v[r]:
                best_v[r] = v
                best_c[r] = c
        return best_c.reshape(height, width)
    return Q.argmax(dim=1).cpu().numpy().reshape(height, width).astype(np.int32)


def _boundary_mask_4nb(labels_2d: np.ndarray, ignore_zero: bool = False) -> np.ndarray:
    h, w = labels_2d.shape
    bnd = np.zeros((h, w), dtype=bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.roll(np.roll(labels_2d, dy, axis=0), dx, axis=1)
        diff = labels_2d != shifted
        if ignore_zero:
            diff &= (labels_2d > 0) & (shifted > 0)
        bnd |= diff
    bnd[0, :] = False
    bnd[-1, :] = False
    bnd[:, 0] = False
    bnd[:, -1] = False
    return bnd


def _run_model_inference(
    model,
    scene: str,
    item: dict[str, Any],
    device: torch.device,
    capture_residual: bool = False,
) -> dict[str, Any]:
    net_input = item["net_input"].to(device=device, dtype=torch.float32)
    Q = item["Q"].to(device=device, dtype=torch.float32)
    A = item["A"].to(device=device, dtype=torch.float32)
    wavelengths = item["wavelengths"].to(device=device, dtype=torch.float32) if item.get("wavelengths") is not None else None
    fwhm = item["fwhm"].to(device=device, dtype=torch.float32) if item.get("fwhm") is not None else None
    h, w, _ = net_input.shape

    captured: dict[str, np.ndarray] = {}
    hook_handle = None
    if capture_residual and model.backbone.region_residual is not None:
        def _hook(module, inputs, output):
            pix_in, q_in = inputs[0], inputs[1]
            with torch.no_grad():
                regions = pool_regions(q_in, pix_in)
                region_at_pixels = broadcast_regions(q_in, regions)
                residual = pix_in - region_at_pixels
                r_reg = torch.linalg.vector_norm(region_at_pixels, dim=1).reshape(h, w).cpu().numpy()
                r_pix = torch.linalg.vector_norm(residual, dim=1).reshape(h, w).cpu().numpy()
                captured["region_norm"] = r_reg.astype(np.float32)
                captured["pixel_norm"] = r_pix.astype(np.float32)
        hook_handle = model.backbone.region_residual.register_forward_hook(_hook)

    try:
        with torch.no_grad():
            probs, _, _ = model(
                scene,
                net_input,
                Q,
                A,
                wavelengths=wavelengths,
                fwhm=fwhm,
            )
            preds_1based = (probs.argmax(dim=-1).cpu().numpy().reshape(h, w) + 1).astype(np.int32)
            # Verify validation-split OA on prepared val_samples_gt (read-only audit check)
            val_gt = item["val_samples_gt"].reshape(-1).long().numpy()
            val_mask = val_gt > 0
            val_oa = float(100.0 * (preds_1based.reshape(-1)[val_mask] == val_gt[val_mask]).mean())
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    return {"pred": preds_1based, "val_oa": val_oa, **captured}


def _find_best_zoom_box(
    scene: str,
    gt: np.ndarray,
    corrected_mask: np.ndarray,
    regressed_mask: np.ndarray,
    box_h: int,
    box_w: int,
) -> tuple[int, int, int, int]:
    """Select an informative zoomed ROI box focusing on hard boundary / focal strip classes."""
    h, w = gt.shape
    stride = 16
    best_score = -1.0
    best_box = (h // 3, w // 3, min(h, h // 3 + box_h), min(w, w // 3 + box_w))
    for y0 in range(0, max(1, h - box_h + 1), stride):
        for x0 in range(0, max(1, w - box_w + 1), stride):
            y1, x1 = y0 + box_h, x0 + box_w
            sub_gt = gt[y0:y1, x0:x1]
            fg = (sub_gt > 0).mean()
            if fg < 0.25:
                continue
            corr = float(corrected_mask[y0:y1, x0:x1].sum())
            regr = float(regressed_mask[y0:y1, x0:x1].sum())
            focal_bonus = 0.0
            if scene == "whu-honghu":
                # Prioritize regions containing c17 (Romaine), c18 (Carrot), or c07 (Chinese cabbage)
                has_17 = (sub_gt == 17).sum()
                has_18 = (sub_gt == 18).sum()
                has_07 = (sub_gt == 7).sum()
                focal_bonus = 4.0 * min(has_17, 150) + 4.0 * min(has_18, 150) + 0.5 * min(has_07, 400)
            score = 3.0 * corr + 0.8 * regr + focal_bonus
            if score > best_score:
                best_score = score
                best_box = (y0, x0, y1, x1)
    return best_box


def build_fig1_architecture(out_dir: Path) -> dict[str, Any]:
    """Fig 1: Clean vector diagram of Region-Residual architecture & guarded deployment loop."""
    _set_ieee_rc()
    fig, ax = plt.subplots(figsize=(180.0 / 25.4, 78.0 / 25.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#F4F8FB", ec="#1B365D", title_c="#1B365D", lw=0.95, fs=6.7):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(patch)
        if sub:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_c)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=fs - 0.9, color="#333333")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=title_c)

    def arrow(x1, y1, x2, y2, color="#334E68", lw=0.9, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=3.6,head_width=2.0",
            color=color, linewidth=lw,
        )
        ax.add_patch(arr)

    # Top container banner: (a) Region-Relative Pixel Residual Network
    ax.add_patch(FancyBboxPatch((0.8, 17.5), 98.4, 27.4, boxstyle="round,pad=0.3,rounding_size=1.1",
                                facecolor="#FAFCFE", edgecolor="#CBD5E1", linewidth=0.8, linestyle="--"))
    ax.text(2.2, 43.3, "(a) Region-Relative Pixel Residual Decomposition & Fused-Only Dual-Branch Network",
            fontsize=7.6, fontweight="bold", color="#1B365D", va="center")

    box(1.8, 26.8, 13.8, 9.2, "HSI Cube + Coords", r"$\mathbf{X}\in\mathbb{R}^{H\times W\times(B+2)}$",
        fc="#EEF2F7", ec="#334E68", fs=6.2)
    box(17.8, 26.8, 14.5, 9.2, "Wavelength VCA +\nDomainBN Denoise", r"$\mathbf{F}\in\mathbb{R}^{H\times W\times 64}$",
        fc="#E6F2FA", ec="#0072B2", title_c="#004C7A", fs=6.2)

    # Region-Residual decomposition highlight box
    ax.add_patch(FancyBboxPatch((34.7, 19.2), 23.0, 22.0, boxstyle="round,pad=0.25,rounding_size=0.9",
                                facecolor="#FFF8EB", edgecolor="#D55E00", linewidth=1.0))
    ax.text(46.2, 39.7, "Explicit Decomposition", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color="#B84A00")
    box(36.0, 31.2, 20.4, 6.6, "Superpixel Pool & Broadcast",
        r"$\mathbf{Z}=\mathcal{P}(\mathbf{Q},\mathbf{F}),\ \mathbf{X}_r=\mathbf{Q}\mathbf{Z}$",
        fc="#FFFFFF", ec="#E69F00", title_c="#8A5A00", fs=6.2)
    box(36.0, 20.8, 20.4, 7.6, "Region-Relative Residual",
        r"$\mathbf{R}=\mathbf{F}-\mathbf{X}_r;\ \tilde{\mathbf{F}}=\mathbf{W}[\mathbf{F};\mathbf{R}]$",
        fc="#FFF0E5", ec="#D55E00", title_c="#9E3A00", fs=6.2)

    # Dual branches
    box(60.2, 32.0, 17.2, 7.4, "Region HGNN Branch",
        r"2-Layer Hypergraph ($\mathbf{A},\mathbf{Q}$)",
        fc="#E9F7F2", ec="#009E73", title_c="#00664B", fs=6.0)
    box(60.2, 20.6, 17.2, 7.4, "Pixel CNN Branch",
        "2-Stage DS-Conv (64→128→64)",
        fc="#E6F2FA", ec="#0072B2", title_c="#004C7A", fs=6.0)

    # Fusion & Supervision
    box(80.2, 25.8, 17.6, 10.6, "Fixed Fusion & Head",
        r"$\mathbf{H}=\alpha\mathbf{H}_{\mathrm{CNN}}+(1\!-\!\alpha)\mathbf{H}_{\mathrm{HGNN}}$" + "\n" + r"$\alpha=0.8;\ \mathcal{L}_{\mathrm{fused}}$ only",
        fc="#F3EEF8", ec="#6B4C9A", title_c="#4A2E75", fs=6.2)

    arrow(15.9, 31.4, 17.5, 31.4)
    arrow(32.6, 31.4, 35.6, 34.0)
    arrow(32.6, 30.8, 35.6, 25.4)
    arrow(46.2, 31.0, 46.2, 28.7, color="#D55E00")
    arrow(56.7, 34.5, 59.9, 35.5, color="#009E73")
    arrow(56.7, 24.5, 59.9, 24.3, color="#0072B2")
    arrow(77.7, 35.5, 80.0, 32.6, color="#009E73")
    arrow(77.7, 24.3, 80.0, 29.5, color="#0072B2")

    # Bottom container banner: (b) Guarded Low-Latency Deployment Pipeline
    ax.add_patch(FancyBboxPatch((0.8, 1.0), 98.4, 14.5, boxstyle="round,pad=0.3,rounding_size=1.1",
                                facecolor="#F8FAF9", edgecolor="#94A3B8", linewidth=0.8, linestyle="--"))
    ax.text(2.2, 13.7, "(b) Guarded Low-Latency Deployment Loop (RTX 4090 — 1,020/1,020 Exact SHA-256 Matches)",
            fontsize=7.6, fontweight="bold", color="#1B365D", va="center")

    box(2.2, 2.8, 21.0, 8.6, "1. Resident Session +\nFrozen-Graph Replay",
        r"Cached $\mathbf{A}_{\mathrm{sparse}}$ (graph_ms = 0)",
        fc="#E9F7F2", ec="#009E73", title_c="#00664B", fs=6.1)
    box(26.2, 2.8, 22.8, 8.6, "2. Align-16 Compaction ×\nCUTLASS INT8 TensorOp",
        "128→112 ch; aten::_int_mm = 3",
        fc="#E6F2FA", ec="#0072B2", title_c="#004C7A", fs=6.1)
    box(52.0, 2.8, 22.2, 8.6, "3. In-Process NVML\nTelemetry (libnvidia-ml)",
        "54.4% → 0.17% (2.20× / 2.09×)",
        fc="#FFF0E5", ec="#D55E00", title_c="#9E3A00", fs=6.1)
    box(77.2, 2.8, 20.4, 8.6, "4. Three-Head Guard &\nAtomic Publication",
        "Auto FP32 fallback on fault",
        fc="#EEF2F7", ec="#334E68", title_c="#1B365D", fs=6.1)

    arrow(23.5, 7.1, 25.9, 7.1, color="#009E73")
    arrow(49.3, 7.1, 51.7, 7.1, color="#0072B2")
    arrow(74.5, 7.1, 76.9, 7.1, color="#D55E00")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    return _save_figure(fig, out_dir, "Fig1_Architecture_Pipeline", dpi=600)


def build_fig2_classification_maps(
    scene_data: dict[str, dict[str, Any]],
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fig 2: Full-scene classification maps + error-correction maps with zoomed hard-boundary insets."""
    _set_ieee_rc()
    cmap_cls = mcolors.ListedColormap(CLASS_PALETTE)
    norm_cls = mcolors.BoundaryNorm(np.arange(-0.5, len(CLASS_PALETTE) + 0.5, 1.0), len(CLASS_PALETTE))

    # Error-correction palette: 0=unlabeled(#F4F4F4), 1=both ok(#D1D5DB), 2=both err(#374151),
    # 3=M4 corrected(#009E73 vivid emerald), 4=M4 regressed(#D55E00 vivid vermilion)
    err_cmap = mcolors.ListedColormap(["#F7F7F7", "#D5DBE3", "#333A45", "#009E73", "#D55E00"])
    err_norm = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], 5)

    fig, axes = plt.subplots(
        3, 6, figsize=(180.0 / 25.4, 152.0 / 25.4),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 1.0, 1.05], "wspace": 0.07, "hspace": 0.14},
    )
    col_titles = [
        "(a) False-Color",
        "(b) Ground Truth",
        "(c) Baseline",
        "(d) Region-Residual",
        "(e) Error-Correction",
        "(f) Zoomed ROI",
    ]
    map_stats: dict[str, Any] = {}

    for r_idx, scene in enumerate(SCENES):
        sd = scene_data[scene]
        fc = sd["false_color"]
        gt = sd["gt"]
        pred_base = sd["pred_base"]
        pred_m4 = sd["pred_m4"]
        h, w = gt.shape

        fg = gt > 0
        base_ok = (pred_base == gt) & fg
        m4_ok = (pred_m4 == gt) & fg
        corrected = (~base_ok) & m4_ok
        regressed = base_ok & (~m4_ok)
        both_ok = base_ok & m4_ok
        both_err = (~base_ok) & (~m4_ok) & fg

        err_map = np.zeros_like(gt, dtype=np.int32)
        err_map[both_ok] = 1
        err_map[both_err] = 2
        err_map[corrected] = 3
        err_map[regressed] = 4

        box_h = max(90, int(h * 0.24))
        box_w = max(80, int(w * 0.32))
        y0, x0, y1, x1 = _find_best_zoom_box(scene, gt, corrected, regressed, box_h, box_w)

        map_stats[scene] = {
            "shape": [int(h), int(w)],
            "labeled_pixels": int(fg.sum()),
            "corrected_pixels": int(corrected.sum()),
            "regressed_pixels": int(regressed.sum()),
            "net_gain_pixels": int(corrected.sum() - regressed.sum()),
            "zoom_box_y0_x0_y1_x1": [int(y0), int(x0), int(y1), int(x1)],
            "zoom_corrected": int(corrected[y0:y1, x0:x1].sum()),
            "zoom_regressed": int(regressed[y0:y1, x0:x1].sum()),
        }

        row_axes = axes[r_idx]
        row_axes[0].imshow(fc, aspect="auto")
        row_axes[1].imshow(gt, cmap=cmap_cls, norm=norm_cls, interpolation="nearest", aspect="auto")
        row_axes[2].imshow(pred_base, cmap=cmap_cls, norm=norm_cls, interpolation="nearest", aspect="auto")
        row_axes[3].imshow(pred_m4, cmap=cmap_cls, norm=norm_cls, interpolation="nearest", aspect="auto")
        row_axes[4].imshow(err_map, cmap=err_cmap, norm=err_norm, interpolation="nearest", aspect="auto")
        row_axes[5].imshow(err_map[y0:y1, x0:x1], cmap=err_cmap, norm=err_norm, interpolation="nearest", aspect="auto")

        # Draw yellow zoom bounding boxes on cols 2, 3, 4
        for c_i in (2, 3, 4):
            rect = Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=0.95, edgecolor="#FFD700", facecolor="none")
            row_axes[c_i].add_patch(rect)

        # Clean zoomed-box stats badge on col 5
        net = int(corrected.sum() - regressed.sum())
        badge = f"+{int(corrected.sum()):,} corr.\n−{int(regressed.sum()):,} regr.\nNet {net:+,} px"
        row_axes[5].text(
            0.04, 0.96, badge, transform=row_axes[5].transAxes,
            va="top", ha="left", fontsize=5.6, fontweight="bold", color="#111827",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#9CA3AF", "alpha": 0.92},
        )
        for sp in row_axes[5].spines.values():
            sp.set_edgecolor("#D97706")
            sp.set_linewidth(1.1)

        row_axes[0].set_ylabel(SCENE_TITLES[scene], fontsize=7.6, fontweight="bold", labelpad=4)
        for c_idx, ax in enumerate(row_axes):
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=6.5, fontweight="bold", pad=4)

    # Compact legend below figure for Error-Correction map
    legend_handles = [
        Rectangle((0, 0), 1, 1, facecolor="#009E73", edgecolor="none", label="Corrected by Region-Residual"),
        Rectangle((0, 0), 1, 1, facecolor="#D55E00", edgecolor="none", label="Regressed vs. Baseline"),
        Rectangle((0, 0), 1, 1, facecolor="#D5DBE3", edgecolor="#9CA3AF", linewidth=0.4, label="Both Correct"),
        Rectangle((0, 0), 1, 1, facecolor="#333A45", edgecolor="none", label="Both Incorrect"),
        Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="#D97706", linewidth=1.1, label="Zoomed Boundary ROI"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.51, 0.008),
        ncol=5, frameon=False, fontsize=6.4, handlelength=1.1, columnspacing=0.9,
    )
    fig.subplots_adjust(left=0.045, right=0.992, top=0.965, bottom=0.055)
    return _save_figure(fig, out_dir, "Fig2_Classification_Maps", dpi=600), map_stats


def build_fig3_residual_heatmaps(
    scene_data: dict[str, dict[str, Any]],
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fig 3: Spatial maps of ||r_region||, ||r_pixel||, and boundary-activation ratio ||r_pixel||/||r_region||."""
    _set_ieee_rc()
    fig, axes = plt.subplots(
        3, 4, figsize=(180.0 / 25.4, 130.0 / 25.4),
        gridspec_kw={"wspace": 0.14, "hspace": 0.18},
    )
    col_titles = [
        "(a) False-Color + Superpixels",
        r"(b) Region Norm $\|\mathbf{r}_{\mathrm{region}}\|_2$",
        r"(c) Pixel Residual $\|\mathbf{r}_{\mathrm{pixel}}\|_2$",
        r"(d) Ratio $\|\mathbf{r}_{\mathrm{pixel}}\|_2 / \|\mathbf{r}_{\mathrm{region}}\|_2$",
    ]
    mech_stats: dict[str, Any] = {}

    for r_idx, scene in enumerate(SCENES):
        sd = scene_data[scene]
        fc = sd["false_color"].copy()
        gt = sd["gt"]
        sp_bnd = sd["sp_boundary"]
        cls_bnd = sd["cls_boundary"]
        r_reg = sd["region_norm"]
        r_pix = sd["pixel_norm"]
        ratio = r_pix / (r_reg + 1e-6)

        # Full-scene quantitative enrichment statistics
        sp_int = ~sp_bnd
        sp_bnd_mean = float(ratio[sp_bnd].mean())
        sp_int_mean = float(ratio[sp_int].mean())
        sp_enrich = sp_bnd_mean / max(sp_int_mean, 1e-9)

        fg_int = (gt > 0) & (~cls_bnd)
        cls_bnd_mean = float(ratio[cls_bnd].mean()) if cls_bnd.any() else sp_bnd_mean
        cls_int_mean = float(ratio[fg_int].mean()) if fg_int.any() else sp_int_mean
        cls_enrich = cls_bnd_mean / max(cls_int_mean, 1e-9)

        mech_stats[scene] = {
            "region_norm_mean": round(float(r_reg.mean()), 4),
            "pixel_norm_mean": round(float(r_pix.mean()), 4),
            "ratio_global_mean": round(float(ratio.mean()), 4),
            "sp_boundary_ratio_mean": round(sp_bnd_mean, 4),
            "sp_interior_ratio_mean": round(sp_int_mean, 4),
            "sp_boundary_enrichment": round(sp_enrich, 4),
            "class_boundary_ratio_mean": round(cls_bnd_mean, 4),
            "class_interior_ratio_mean": round(cls_int_mean, 4),
            "class_boundary_enrichment": round(cls_enrich, 4),
        }

        # Use the same zoomed boundary ROI box from Fig 2 (expanded slightly for clear spatial context)
        y0, x0, y1, x1 = sd["zoom_box"]
        h, w = gt.shape
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        half_h = min(h // 2, max(85, int((y1 - y0) * 0.75)))
        half_w = min(w // 2, max(85, int((x1 - x0) * 0.75)))
        ry0 = max(0, min(h - 2 * half_h, cy - half_h))
        rx0 = max(0, min(w - 2 * half_w, cx - half_w))
        ry1, rx1 = ry0 + 2 * half_h, rx0 + 2 * half_w

        # Overlay subtle cyan superpixel boundaries on false-color crop
        fc_crop = fc[ry0:ry1, rx0:rx1].copy()
        bnd_crop = sp_bnd[ry0:ry1, rx0:rx1]
        fc_crop[bnd_crop] = 0.55 * fc_crop[bnd_crop] + 0.45 * np.array([0.0, 0.95, 1.0], dtype=np.float32)

        reg_crop = r_reg[ry0:ry1, rx0:rx1]
        pix_crop = r_pix[ry0:ry1, rx0:rx1]
        rat_crop = ratio[ry0:ry1, rx0:rx1]

        row_axes = axes[r_idx]
        row_axes[0].imshow(fc_crop, aspect="auto")
        im1 = row_axes[1].imshow(reg_crop, cmap="viridis",
                                 vmin=float(np.percentile(reg_crop, 2)),
                                 vmax=float(np.percentile(reg_crop, 98)), aspect="auto")
        im2 = row_axes[2].imshow(pix_crop, cmap="inferno",
                                 vmin=float(np.percentile(pix_crop, 2)),
                                 vmax=float(np.percentile(pix_crop, 98)), aspect="auto")
        im3 = row_axes[3].imshow(rat_crop, cmap="magma",
                                 vmin=float(np.percentile(rat_crop, 5)),
                                 vmax=float(np.percentile(rat_crop, 98)), aspect="auto")

        for ax_c, im in zip(row_axes[1:], (im1, im2, im3)):
            cb = fig.colorbar(im, ax=ax_c, fraction=0.048, pad=0.025)
            cb.ax.tick_params(labelsize=5.4, length=1.8, pad=1.2)

        badge = f"SP Bnd/Int: {sp_enrich:.2f}×\nCls Bnd/Int: {cls_enrich:.2f}×"
        row_axes[3].text(
            0.04, 0.96, badge, transform=row_axes[3].transAxes,
            va="top", ha="left", fontsize=5.6, fontweight="bold", color="#111827",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#9CA3AF", "alpha": 0.92},
        )
        row_axes[0].set_ylabel(SCENE_TITLES[scene], fontsize=7.6, fontweight="bold", labelpad=4)
        for c_idx, ax in enumerate(row_axes):
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=6.5, fontweight="bold", pad=4)

    fig.subplots_adjust(left=0.045, right=0.975, top=0.955, bottom=0.02)
    return _save_figure(fig, out_dir, "Fig3_Residual_Mechanism_Heatmaps", dpi=600), mech_stats


def build_fig4_trajectory_and_boundary(
    receipts_dir: Path,
    out_dir: Path,
    tail_json: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fig 4: Continuation trajectory (1203->2103, extensible to 2253) + focal class stability."""
    _set_ieee_rc()
    diag_rows = _read_csv(receipts_dir / "diag1803_trajectory.csv")
    s2103_rows = _read_csv(receipts_dir / "step2103_trajectory.csv")
    class_rows = _read_csv(receipts_dir / "step2103_class_means.csv")
    diag_flow = _read_csv(receipts_dir / "diag1803_confusion_flow.csv")

    by_step: dict[int, list[dict[str, str]]] = {}
    for r in diag_rows:
        st = int(r["step"])
        if 1203 <= st <= 1803:
            by_step.setdefault(st, []).append(r)
    for r in s2103_rows:
        st = int(r["step"])
        if 1833 <= st <= 2103:
            by_step.setdefault(st, []).append(r)

    ext_points: list[tuple[int, float, float, float, float, float, float]] = []
    max_step = 2103
    if tail_json is not None and tail_json.is_file():
        tail_data = json.loads(tail_json.read_text(encoding="utf-8"))
        for pt in tail_data.get("trajectory", []):
            st = int(pt["step"])
            if st > 2103:
                max_step = max(max_step, st)
                ext_points.append((
                    st,
                    float(pt["macro_oa_mean"]), float(pt.get("macro_oa_min", pt["macro_oa_mean"])),
                    float(pt.get("macro_oa_max", pt["macro_oa_mean"])),
                    float(pt["honghu_oa_mean"]), float(pt.get("honghu_oa_min", pt["honghu_oa_mean"])),
                    float(pt.get("honghu_oa_max", pt["honghu_oa_mean"])),
                ))

    steps = sorted(by_step.keys())
    macro_m = [mean(float(r["macro_oa_pct"]) for r in by_step[s]) for s in steps]
    macro_lo = [min(float(r["macro_oa_pct"]) for r in by_step[s]) for s in steps]
    macro_hi = [max(float(r["macro_oa_pct"]) for r in by_step[s]) for s in steps]
    hh_m = [mean(float(r["honghu_oa_pct"]) for r in by_step[s]) for s in steps]
    hh_lo = [min(float(r["honghu_oa_pct"]) for r in by_step[s]) for s in steps]
    hh_hi = [max(float(r["honghu_oa_pct"]) for r in by_step[s]) for s in steps]

    for st, mm, mlo, mhi, hm, hlo, hhi in ext_points:
        steps.append(st)
        macro_m.append(mm); macro_lo.append(mlo); macro_hi.append(mhi)
        hh_m.append(hm); hh_lo.append(hlo); hh_hi.append(hhi)

    # Panel (b) focal class metrics across 1503 -> 1803 -> 2103
    hh_cls = {int(r["class_id"]): r for r in class_rows if r["scene"] == "whu-honghu"}
    fused_15 = {(int(r["seed"]), int(r["class_id"])): r for r in diag_flow if r["head"] == "fused"}

    def _f1(p, r):
        return 0.0 if p + r == 0 else 2.0 * p * r / (p + r)

    c17_f1_15 = mean(_f1(float(fused_15[(s, 17)]["precision_1503_pct"]), float(fused_15[(s, 17)]["recall_1503_pct"])) for s in (64, 512, 2048))
    c18_f1_15 = mean(_f1(float(fused_15[(s, 18)]["precision_1503_pct"]), float(fused_15[(s, 18)]["recall_1503_pct"])) for s in (64, 512, 2048))
    c18_p_15 = mean(float(fused_15[(s, 18)]["precision_1503_pct"]) for s in (64, 512, 2048))

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(180.0 / 25.4, 76.0 / 25.4),
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28},
    )

    # Panel (a)
    ax_a.axvspan(1503, 1803, color="#E8F4F8", alpha=0.82, zorder=0, label="1503→1803")
    ax_a.axvspan(1803, max_step, color="#EBF7EE", alpha=0.85, zorder=0, label=f"1803→{max_step}")
    ax_a.axvline(1503, color="#777777", linestyle=":", linewidth=0.8)
    ax_a.axvline(1803, color="#777777", linestyle=":", linewidth=0.8)

    ax_a.fill_between(steps, macro_lo, macro_hi, color="#0072B2", alpha=0.14)
    ax_a.fill_between(steps, hh_lo, hh_hi, color="#009E73", alpha=0.14)
    ax_a.plot(steps, macro_m, color="#0072B2", marker="o", markersize=2.5, linewidth=1.45, label="3-scene macro OA")
    ax_a.plot(steps, hh_m, color="#009E73", marker="s", markersize=2.4, linewidth=1.35, linestyle="--", label="WHU-HongHu OA")

    ax_a.annotate(
        f"{macro_m[-1]:.2f}%",
        xy=(steps[-1], macro_m[-1]), xytext=(steps[-1] - 190, macro_m[-1] + 0.58),
        fontsize=6.5, fontweight="bold", color="#004C7A",
        arrowprops={"arrowstyle": "->", "lw": 0.65, "color": "#004C7A"},
    )
    ax_a.annotate(
        f"{hh_m[-1]:.2f}%",
        xy=(steps[-1], hh_m[-1]), xytext=(steps[-1] - 210, hh_m[-1] - 1.35),
        fontsize=6.5, fontweight="bold", color="#00664B",
        arrowprops={"arrowstyle": "->", "lw": 0.65, "color": "#00664B"},
    )
    ax_a.text(
        0.97, 0.05,
        "0 LR decays (0→2103); 13/13 gates\n1503→2103: +0.7476 pp (3/3 seeds)\nLate val_loss slope: −0.00339/100",
        transform=ax_a.transAxes, fontsize=5.5, va="bottom", ha="right",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.94},
    )
    ax_a.set_xlim(1180, max_step + 70)
    ax_a.set_ylim(88.2, 99.15)
    xticks = [1203, 1353, 1503, 1653, 1803, 1953, 2103] + ([max_step] if max_step > 2103 else [])
    ax_a.set_xticks(xticks)
    ax_a.set_xlabel("Optimization step (fixed low-label validation)")
    ax_a.set_ylabel("3-seed mean OA (%) ± min–max")
    ax_a.set_title("(a) Multi-Horizon Continuation Trajectory", loc="left", fontweight="bold", pad=5)
    ax_a.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.55)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, -0.37), ncol=2, frameon=False, handlelength=1.1)

    # Panel (b): Grouped comparison of focal & protected classes at 1803 vs 2103
    cats = [
        "c07 Cab.\nF1",
        "c18 Car.\nPrec.",
        "c18 Car.\nF1",
        "c17 Rom.\nF1",
        "c15/21\nRare Rec.",
    ]
    v1803 = [
        float(hh_cls[7]["f1_1803_mean"]),
        float(hh_cls[18]["precision_1803_mean"]),
        float(hh_cls[18]["f1_1803_mean"]),
        float(hh_cls[17]["f1_1803_mean"]),
        0.5 * (float(hh_cls[15]["recall_1803_mean"]) + float(hh_cls[21]["recall_1803_mean"])),
    ]
    v2103 = [
        float(hh_cls[7]["f1_2103_mean"]),
        float(hh_cls[18]["precision_2103_mean"]),
        float(hh_cls[18]["f1_2103_mean"]),
        float(hh_cls[17]["f1_2103_mean"]),
        0.5 * (float(hh_cls[15]["recall_2103_mean"]) + float(hh_cls[21]["recall_2103_mean"])),
    ]
    x = np.arange(len(cats))
    bw = 0.34
    b1 = ax_b.bar(x - bw / 2, v1803, width=bw, color="#6BAED6", edgecolor="#004C7A", linewidth=0.5, label="Step 1803")
    b2 = ax_b.bar(x + bw / 2, v2103, width=bw, color="#009E73", edgecolor="#005A40", linewidth=0.5, label="Step 2103")

    for i, (a_val, b_val) in enumerate(zip(v1803, v2103)):
        delta = b_val - a_val
        sign = "+" if delta > 0 else ("−" if delta < 0 else "")
        col = "#00664B" if delta > 0.05 else ("#B84A00" if delta < -0.05 else "#4B5563")
        ax_b.text(i, max(a_val, b_val) + 0.55, f"{sign}{abs(delta):.2f}", ha="center", va="bottom",
                  fontsize=6.0, fontweight="bold", color=col)

    ax_b.annotate(
        "s512→16/16;\ns64 −7 px (const LR)",
        xy=(3 + bw / 2, v2103[3]), xytext=(2.45, 81.2),
        fontsize=5.3, color="#9E3A00",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FFF5EE", "edgecolor": "#D55E00", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "#D55E00"},
    )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cats, fontsize=6.1)
    ax_b.set_ylim(78.0, 102.5)
    ax_b.set_ylabel("3-seed mean score (%)")
    ax_b.set_title("(b) WHU-HongHu Focal Class Stability", loc="left", fontweight="bold", pad=5, fontsize=7.6)
    ax_b.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.55)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.48, -0.37), ncol=2, frameon=False)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.26)
    traj_summary = {
        "max_step": max_step,
        "final_macro_oa_pct": round(macro_m[-1], 4),
        "final_honghu_oa_pct": round(hh_m[-1], 4),
        "c17_f1_1503_pct": round(c17_f1_15, 4),
        "c18_f1_1503_pct": round(c18_f1_15, 4),
        "c18_prec_1503_pct": round(c18_p_15, 4),
    }
    return _save_figure(fig, out_dir, "Fig4_Continuation_and_Boundary_Stability", dpi=600), traj_summary


def build_fig5_deployment_pareto(
    receipts_dir: Path,
    out_dir: Path,
    sota_json: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fig 5: RTX 4090 NVML + frozen-graph + align16 CUTLASS breakdown & Accuracy-vs-Latency Pareto."""
    _set_ieee_rc()
    dist_rows = _read_csv(receipts_dir / "nvml_distribution.csv")
    dist = {(r["phase"], r["precision"], r["backend"], r["metric"]): float(r["p50"]) for r in dist_rows}

    arms = [
        ("FP32\n(nvidia-smi)", "fp32", "nvidia-smi"),
        ("FP32\n(NVML)", "fp32", "nvml"),
        ("INT8\n(nvidia-smi)", "int8", "nvidia-smi"),
        ("INT8\n(NVML)", "int8", "nvml"),
    ]
    q3 = np.array([dist[("warm", p, b, "three_queries_ms")] for _, p, b in arms])
    fwd = np.array([dist[("warm", p, b, "forward_ms")] for _, p, b in arms])
    par = np.array([dist[("warm", p, b, "parent_ms")] for _, p, b in arms])
    tpct = np.array([dist[("warm", p, b, "telemetry_percent")] for _, p, b in arms])
    oth = np.maximum(0.0, par - q3 - fwd)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(180.0 / 25.4, 78.0 / 25.4),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.28},
    )

    # Panel (a): Horizontal stacked warm latency breakdown
    y = np.arange(len(arms))
    bar_h = 0.54
    ax_a.barh(y, q3, height=bar_h, color="#D55E00", edgecolor="white", linewidth=0.5, label="3-query telemetry")
    ax_a.barh(y, fwd, left=q3, height=bar_h, color="#0072B2", edgecolor="white", linewidth=0.5, label="GPU forward")
    ax_a.barh(y, oth, left=q3 + fwd, height=bar_h, color="#999999", edgecolor="white", linewidth=0.5, label="Auth / guard / I/O")

    for i, (_, p, b) in enumerate(arms):
        if b == "nvml":
            base_par = dist[("warm", p, "nvidia-smi", "parent_ms")]
            sp = base_par / par[i]
            ax_a.text(par[i] + 22, i, f"{par[i]:,.1f} ms ({sp:.2f}×)", va="center", ha="left",
                      fontsize=6.4, fontweight="bold", color="#004C7A")
        else:
            ax_a.text(par[i] + 22, i, f"{par[i]:,.1f} ms", va="center", ha="left", fontsize=6.4)
            ax_a.text(q3[i] * 0.5, i, f"{tpct[i]:.1f}%", va="center", ha="center",
                      color="white", fontsize=6.1, fontweight="bold")

    ax_a.text(
        0.99, 0.05,
        "Align-16 compact (128→112):\nCUTLASS TensorOp S8\naten::_int_mm=3 (−12.9% B)",
        transform=ax_a.transAxes, fontsize=5.1, va="bottom", ha="right",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#0072B2", "alpha": 0.96},
    )
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([a[0] for a in arms], fontsize=6.5)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 2320)
    ax_a.set_xlabel("Warm full-transaction median latency (ms)")
    ax_a.set_title("(a) RTX 4090 Deployment Latency Breakdown", loc="left", fontweight="bold", pad=5, fontsize=7.6)
    ax_a.grid(axis="x", linestyle="--", linewidth=0.45, alpha=0.55)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, -0.35), ncol=3, frameon=False, handlelength=1.0, columnspacing=0.65)

    # Panel (b): Accuracy vs. Relative Inference Latency Pareto Frontier
    # Audited fixed-validation equal-scene macro OA points (1x single forward = 614.1 ms warm FP32 NVML)
    base_ms = dist[("warm", "fp32", "nvml", "parent_ms")]
    our_points = [
        ("M4 Step 1503\n(1× fwd)", base_ms, 97.0347, "#6BAED6", "o"),
        ("M4 Step 1803\n(1× fwd)", base_ms, 97.5968, "#2171B5", "s"),
        ("M4 Step 2103\n(1× fwd)", base_ms, 97.7823, "#009E73", "*"),
        ("3-Model Ensemble\n(3× fwd)", base_ms * 3.0, 97.5135, "#D55E00", "D"),
    ]
    for name, lat, oa, col, mk in our_points:
        ms = 9.5 if mk == "*" else 6.0
        ax_b.scatter([lat], [oa], color=col, marker=mk, s=ms**2, zorder=5, edgecolor="#111827", linewidth=0.5)

    # Annotate points cleanly with zero overlap
    ax_b.annotate("Step 2103 (97.78%)\nDominates 3× Ensemble",
                  xy=(base_ms, 97.7823), xytext=(base_ms + 240, 97.81),
                  fontsize=6.1, fontweight="bold", color="#00664B",
                  arrowprops={"arrowstyle": "->", "lw": 0.65, "color": "#00664B"})
    ax_b.annotate("Step 1803 (97.60%)",
                  xy=(base_ms, 97.5968), xytext=(base_ms + 240, 97.54),
                  fontsize=5.9, color="#004C7A",
                  arrowprops={"arrowstyle": "->", "lw": 0.55, "color": "#004C7A"})
    ax_b.annotate("Step 1503 (97.03%)",
                  xy=(base_ms, 97.0347), xytext=(base_ms + 240, 97.02),
                  fontsize=5.9, color="#334E68",
                  arrowprops={"arrowstyle": "->", "lw": 0.55, "color": "#334E68"})
    ax_b.annotate("3-Model Ensemble\n(97.51%, 3× cost)",
                  xy=(base_ms * 3.0, 97.5135), xytext=(base_ms * 2.15, 97.20),
                  fontsize=5.9, color="#9E3A00",
                  arrowprops={"arrowstyle": "->", "lw": 0.65, "color": "#9E3A00"})

    # Draw Pareto dominance arrow from 3-model ensemble to Step 2103
    ax_b.annotate(
        "", xy=(base_ms + 30, 97.77), xytext=(base_ms * 3.0 - 40, 97.52),
        arrowprops={"arrowstyle": "->", "lw": 0.85, "linestyle": "--", "color": "#009E73"},
    )
    ax_b.text(base_ms * 1.98, 97.68, "+0.27 pp at 1/3 cost", fontsize=5.7, fontweight="bold",
              color="#00664B", rotation=-8, ha="center")

    sota_plotted = []
    if sota_json is not None and sota_json.is_file():
        sota_data = json.loads(sota_json.read_text(encoding="utf-8"))
        for entry in sota_data.get("methods", []):
            lat = float(entry["latency_ms"])
            oa = float(entry["macro_oa_pct"])
            lbl = str(entry["name"])
            ax_b.scatter([lat], [oa], color="#7B3294", marker="^", s=34, zorder=4, edgecolor="white", linewidth=0.4)
            ax_b.text(lat + 25, oa, lbl, fontsize=5.4, va="center", color="#4A2E75")
            sota_plotted.append({"name": lbl, "latency_ms": lat, "macro_oa_pct": oa})

    ax_b.set_xlim(350, max(2100, int(max([base_ms * 3.25] + [p["latency_ms"] * 1.15 for p in sota_plotted]))))
    ax_b.set_ylim(96.82, 98.08)
    ax_b.set_xlabel("Warm 5-tile latency (ms, FP32 NVML scale)")
    ax_b.set_ylabel("3-scene fixed-validation macro OA (%)")
    ax_b.set_title("(b) Accuracy–Latency Pareto Frontier", loc="left", fontweight="bold", pad=5, fontsize=7.6)
    ax_b.grid(True, linestyle="--", linewidth=0.45, alpha=0.55)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.14, right=0.978, top=0.88, bottom=0.26)
    pareto_summary = {
        "fp32_nvml_warm_ms": round(base_ms, 3),
        "int8_nvml_warm_ms": round(dist[("warm", "int8", "nvml", "parent_ms")], 3),
        "sota_plotted_count": len(sota_plotted),
    }
    return _save_figure(fig, out_dir, "Fig5_Deployment_and_Pareto", dpi=600), pareto_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/base97_joint.json")
    parser.add_argument("--data-root", type=Path,
                        default=Path("/home/lbx/hsi-pioneer271828/datasets/snapshots/joint-honghu-20261103-issue97/dataset"))
    parser.add_argument("--prepared-dir", type=Path,
                        default=Path("/home/lbx/hsi-pioneer271828/runs/base97a-honghu-issue97-20261103-prepared01"))
    parser.add_argument("--baseline-ckpt", type=Path,
                        default=Path("/home/lbx/hsi-pioneer271828/runs/m4s2-issue135-full01/cases/none-primary_only-2048/state-001503.pt"))
    parser.add_argument("--m4-ckpt", type=Path,
                        default=Path("/home/lbx/hsi-pioneer271828/runs/m4s2-budget-2103-20261206/extend/2048/committed.pt"))
    parser.add_argument("--final-ckpt-dir", type=Path, default=None,
                        help="Optional override directory containing final 2048/committed.pt checkpoint")
    parser.add_argument("--sota-preds-dir", type=Path, default=None,
                        help="Optional directory of SOTA full-scene predictions for future extension")
    parser.add_argument("--sota-json", type=Path, default=None,
                        help="Optional JSON of SOTA benchmark accuracy/latency pairs for Fig 5 Pareto")
    parser.add_argument("--tail-json", type=Path, default=None,
                        help="Optional JSON extending Fig 4 trajectory beyond step 2103")
    parser.add_argument("--receipts-dir", type=Path, required=True,
                        help="Directory containing audited NVML, diag1803, and step2103 CSV/JSON receipts")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if sys.platform != "linux":
        raise RuntimeError("Run Paper 1 Q1 figure generation in the authorized remote Linux container.")

    m4_ckpt = args.m4_ckpt
    if args.final_ckpt_dir is not None:
        cand = args.final_ckpt_dir / "2048" / "committed.pt"
        if cand.is_file():
            m4_ckpt = cand

    device = _select_device(args.device)
    print(f"[INFO] Using device: {device}", flush=True)

    # Load prepared scene items (CPU tensors; moved per-scene during inference)
    prepared_items = {
        scene: torch.load(args.prepared_dir / f"{scene}-prepared.pt", map_location="cpu", weights_only=True)
        for scene in SCENES
    }

    print("[INFO] Loading & calibrating Baseline (no-residual) checkpoint...", flush=True)
    base_model = _build_and_calibrate_model(args.config, args.baseline_ckpt, "none", prepared_items, device)
    base_out = {scene: _run_model_inference(base_model, scene, prepared_items[scene], device, False) for scene in SCENES}
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[INFO] Loading & calibrating M4 Region-Residual (step-2103) checkpoint...", flush=True)
    m4_model = _build_and_calibrate_model(args.config, m4_ckpt, "x_residual", prepared_items, device)
    m4_out = {scene: _run_model_inference(m4_model, scene, prepared_items[scene], device, True) for scene in SCENES}
    del m4_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    m4_val_macro = mean(m4_out[s]["val_oa"] for s in SCENES)
    base_val_macro = mean(base_out[s]["val_oa"] for s in SCENES)
    print(f"[VERIFY] Val macro OA — Baseline(2048): {base_val_macro:.4f}%, M4-2103(2048): {m4_val_macro:.4f}%", flush=True)

    # Assemble scene visual bundles
    scene_data: dict[str, dict[str, Any]] = {}
    for scene in SCENES:
        cube, gt = _load_scene_raw(args.data_root, scene)
        h, w = gt.shape
        sp_ids = _superpixel_ids_from_q(prepared_items[scene]["Q"], h, w)
        sp_bnd = _boundary_mask_4nb(sp_ids, ignore_zero=False)
        cls_bnd = _boundary_mask_4nb(gt, ignore_zero=True)
        fg = gt > 0
        corrected = (base_out[scene]["pred"] != gt) & (m4_out[scene]["pred"] == gt) & fg
        regressed = (base_out[scene]["pred"] == gt) & (m4_out[scene]["pred"] != gt) & fg
        box_h = max(90, int(h * 0.24))
        box_w = max(80, int(w * 0.32))
        zoom_box = _find_best_zoom_box(scene, gt, corrected, regressed, box_h, box_w)
        scene_data[scene] = {
            "false_color": _false_color(cube, SCENE_RGB_BANDS[scene]),
            "gt": gt,
            "pred_base": base_out[scene]["pred"],
            "pred_m4": m4_out[scene]["pred"],
            "region_norm": m4_out[scene]["region_norm"],
            "pixel_norm": m4_out[scene]["pixel_norm"],
            "sp_boundary": sp_bnd,
            "cls_boundary": cls_bnd,
            "zoom_box": zoom_box,
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig1_rec = build_fig1_architecture(args.out_dir)
    fig2_rec, map_stats = build_fig2_classification_maps(scene_data, args.out_dir)
    fig3_rec, mech_stats = build_fig3_residual_heatmaps(scene_data, args.out_dir)
    fig4_rec, traj_summary = build_fig4_trajectory_and_boundary(args.receipts_dir, args.out_dir, args.tail_json)
    fig5_rec, pareto_summary = build_fig5_deployment_pareto(args.receipts_dir, args.out_dir, args.sota_json)

    summary = {
        "device": str(device),
        "baseline_ckpt": str(args.baseline_ckpt),
        "m4_ckpt": str(m4_ckpt),
        "val_macro_oa_verify": {
            "baseline_seed2048_pct": round(base_val_macro, 4),
            "m4_step2103_seed2048_pct": round(m4_val_macro, 4),
            "per_scene_m4_val_oa": {s: round(m4_out[s]["val_oa"], 4) for s in SCENES},
        },
        "figures": {
            "Fig1": fig1_rec,
            "Fig2": fig2_rec,
            "Fig3": fig3_rec,
            "Fig4": fig4_rec,
            "Fig5": fig5_rec,
        },
        "classification_map_stats": map_stats,
        "residual_mechanism_stats": mech_stats,
        "trajectory_summary": traj_summary,
        "pareto_summary": pareto_summary,
    }
    (args.out_dir / "q1_figures_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
