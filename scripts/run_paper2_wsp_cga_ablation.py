"""Component-wise WSP-CGA ablation, physical gate sensitivity, t-SNE, and target classification maps for Paper 2.

All frozen repository modules (model/, loadData/, configs/experiments/) stay untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from sklearn.manifold import TSNE
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.paper2_cross_sensor_adaptation import (
    TargetSpectralCalibrator,
    WavelengthSpectralSpatialNet,
    coral_loss,
    normalize_spectral_patch,
    wsp_cga_losses,
)
from scripts.run_paper2_cross_sensor_benchmark import (
    ALL_TASKS,
    DEFAULT_PATHS,
    DEFAULT_SEEDS,
    TASK_META,
    _extract_patches,
    _sample_source_and_unlabeled_target,
    compute_metrics,
    load_domain_pair,
    set_seed,
)


ABLATION_VARIANTS = (
    "Source-Only",
    "WSP-CGA (Force Regime A, w/o Gate)",
    "WSP-CGA (Force Regime B, w/o Gate)",
    "WSP-CGA (w/o Calibrator)",
    "WSP-CGA (w/o Prototype Loss)",
    "WSP-CGA (Full)",
)

VARIANT_SLUGS = {
    "Source-Only": "source_only",
    "WSP-CGA (Force Regime A, w/o Gate)": "force_regime_a",
    "WSP-CGA (Force Regime B, w/o Gate)": "force_regime_b",
    "WSP-CGA (w/o Calibrator)": "no_calibrator",
    "WSP-CGA (w/o Prototype Loss)": "no_prototype",
    "WSP-CGA (Full)": "wsp_cga_full",
}


def compute_unlabeled_radiometric_stats(pair: Dict[str, Any]) -> Tuple[float, float]:
    """Compute purely unlabeled physical radiometric shift (delta_mu, rho_sigma)."""
    ms = pair["src_aligned_chw"].mean(dim=(1, 2))
    mt = pair["tgt_aligned_chw"].mean(dim=(1, 2))
    ss = pair["src_aligned_chw"].std(dim=(1, 2)).mean().clamp_min(1e-5)
    st = pair["tgt_aligned_chw"].std(dim=(1, 2)).mean().clamp_min(1e-5)
    return float((ms - mt).abs().mean() / ss), float(st / ss)


def run_ablation_trial(
    variant: str,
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
    infer_batch_size: int = 512,
    return_artifacts: bool = False,
) -> Dict[str, Any]:
    """Run one strictly unsupervised ablation trial (zero target labels used)."""
    set_seed(seed)
    num_classes = pair["num_classes"]
    _, src_w = pair["src_hw"]
    _, tgt_w = pair["tgt_hw"]
    r = patch_size // 2
    num_anchors = int(pair["src_aligned_chw"].shape[0])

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

    delta_mu, rho_sigma = compute_unlabeled_radiometric_stats(pair)
    gate_regime_a = (delta_mu > 0.50) or (rho_sigma < 0.95)

    if variant == "WSP-CGA (Force Regime A, w/o Gate)":
        regime = "A"
        use_cal, use_proto = True, True
    elif variant == "WSP-CGA (Force Regime B, w/o Gate)":
        regime = "B"
        use_cal, use_proto = False, True
    elif variant == "WSP-CGA (w/o Calibrator)":
        regime = "A" if gate_regime_a else "B"
        use_cal, use_proto = False, True
    elif variant == "WSP-CGA (w/o Prototype Loss)":
        regime = "A" if gate_regime_a else "B"
        use_cal, use_proto = (regime == "A"), False
    elif variant == "WSP-CGA (Full)":
        regime = "A" if gate_regime_a else "B"
        use_cal, use_proto = (regime == "A"), True
    elif variant in ("Source-Only", "AdaBN"):
        regime = "baseline"
        use_cal, use_proto = False, False
    else:
        raise ValueError(f"Unknown variant: {variant!r}")

    model = WavelengthSpectralSpatialNet(num_anchors=num_anchors, feat_dim=128, num_classes=num_classes).to(device)
    cal = TargetSpectralCalibrator(num_anchors=num_anchors).to(device) if use_cal else None
    use_spec_norm = regime == "A"
    src_proto = torch.zeros(num_classes, 128, device=device)

    n_src = src_idx_t.numel()
    n_tgt = tgt_u_t.numel()
    steps_per_epoch = max(1, math.ceil(n_src / batch_size))
    t0 = time.perf_counter()

    if regime == "A":
        params = list(model.parameters()) + (list(cal.parameters()) if cal is not None else [])
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
        for epoch in range(1, epochs + 1):
            model.train()
            if cal is not None:
                cal.train()
            perm_s = torch.randperm(n_src, device=device)
            perm_t = torch.randperm(n_tgt, device=device)
            ramp = min(1.0, max(0.0, (epoch - 4) / max(1.0, 0.4 * epochs)))
            for step in range(steps_per_epoch):
                s_slice = perm_s[step * batch_size : (step + 1) * batch_size]
                t_start = (step * batch_size) % n_tgt
                t_slice = perm_t[t_start : t_start + s_slice.numel()]
                if t_slice.numel() < 4:
                    t_slice = perm_t[: min(batch_size, n_tgt)]

                xs = normalize_spectral_patch(_extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size))
                ys = src_y_t[s_slice]
                xt = normalize_spectral_patch(_extract_patches(tgt_pad, tgt_u_t[t_slice], tgt_w, patch_size))
                if cal is not None:
                    xt = cal(xt)

                opt.zero_grad(set_to_none=True)
                logits_s, feat_s = model(xs)
                loss_ce = F.cross_entropy(logits_s, ys, label_smoothing=0.05)
                logits_t, feat_t = model(xt)
                p_loss, st_loss, div_loss, src_proto = wsp_cga_losses(
                    feat_s, ys, feat_t, logits_t, src_proto, num_classes, conf_threshold=0.78
                )
                p_w = 0.25 if use_proto else 0.0
                loss = (
                    loss_ce
                    + ramp * (p_w * p_loss + 0.10 * coral_loss(feat_s, feat_t) + 0.20 * st_loss + 0.05 * div_loss)
                    + (0.02 * cal.reg_loss() if cal is not None else 0.0)
                )
                loss.backward()
                nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
            sch.step()
    elif regime == "B":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
        for _ in range(1, epochs + 1):
            model.train()
            perm_s = torch.randperm(n_src, device=device)
            for step in range(steps_per_epoch):
                s_slice = perm_s[step * batch_size : (step + 1) * batch_size]
                xs = _extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size)
                ys = src_y_t[s_slice]
                opt.zero_grad(set_to_none=True)
                logits_s, _ = model(xs)
                loss = F.cross_entropy(logits_s, ys, label_smoothing=0.05)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sch.step()

        opt_ft = torch.optim.AdamW(model.parameters(), lr=lr * 0.15, weight_decay=1e-4)
        for _ in range(max(4, epochs // 5)):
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
                xs = _extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size)
                ys = src_y_t[s_slice]
                xt = _extract_patches(tgt_pad, tgt_u_t[t_slice], tgt_w, patch_size)
                opt_ft.zero_grad(set_to_none=True)
                logits_s, feat_s = model(xs)
                logits_t, feat_t = model(xt)
                loss_ce = F.cross_entropy(logits_s, ys, label_smoothing=0.05)
                p_loss, st_loss, _, src_proto = wsp_cga_losses(
                    feat_s, ys, feat_t, logits_t, src_proto, num_classes, conf_threshold=0.92
                )
                p_w = 0.05 if use_proto else 0.0
                loss = loss_ce + p_w * p_loss + 0.05 * st_loss
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_ft.step()
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
        for _ in range(1, epochs + 1):
            model.train()
            perm_s = torch.randperm(n_src, device=device)
            for step in range(steps_per_epoch):
                s_slice = perm_s[step * batch_size : (step + 1) * batch_size]
                xs = _extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size)
                ys = src_y_t[s_slice]
                opt.zero_grad(set_to_none=True)
                logits_s, _ = model(xs)
                loss = F.cross_entropy(logits_s, ys, label_smoothing=0.05)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sch.step()
        if variant == "AdaBN":
            model.train()
            with torch.no_grad():
                for _ in range(3):
                    perm_t = torch.randperm(n_tgt, device=device)
                    for i in range(0, n_tgt, batch_size):
                        xt = _extract_patches(tgt_pad, tgt_u_t[perm_t[i : i + batch_size]], tgt_w, patch_size)
                        if xt.shape[0] >= 2:
                            model(xt)

    elapsed = time.perf_counter() - t0
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model.eval()
    if cal is not None:
        cal.eval()
    preds_chunks: List[np.ndarray] = []
    feats_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(tgt_eval_np), infer_batch_size):
            idx_b = torch.as_tensor(tgt_eval_np[i : i + infer_batch_size], dtype=torch.long, device=device)
            xt = _extract_patches(tgt_pad, idx_b, tgt_w, patch_size)
            if use_spec_norm:
                xt = normalize_spectral_patch(xt)
            if cal is not None:
                xt = cal(xt)
            logits, feat = model(xt)
            preds_chunks.append(logits.argmax(dim=1).cpu().numpy())
            if return_artifacts:
                feats_chunks.append(feat.cpu().numpy())
    preds = np.concatenate(preds_chunks, axis=0)
    metrics = compute_metrics(preds, tgt_eval_y_np, num_classes)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = {
        "task": pair["task"],
        "variant": variant,
        "regime_executed": regime,
        "seed": seed,
        "delta_mu": round(delta_mu, 4),
        "rho_sigma": round(rho_sigma, 4),
        "target_labels_used_in_train": 0,
        "target_labels_used_in_selection": 0,
        "train_time_sec": round(elapsed, 2),
        "metrics": metrics,
    }
    if return_artifacts:
        out["preds_fg"] = preds
        out["eval_idx"] = tgt_eval_np
        out["eval_y"] = tgt_eval_y_np
        out["feats_fg"] = np.concatenate(feats_chunks, axis=0)
    return out


def compute_gate_sensitivity_grid(
    task_diagnostics: Dict[str, Tuple[float, float]],
    force_a_per_task: Dict[str, Dict[str, float]],
    force_b_per_task: Dict[str, Dict[str, float]],
    source_only_mean_oa: float,
    delta_mu_grid: Sequence[float] = (0.30, 0.50, 0.70),
    rho_sigma_grid: Sequence[float] = (0.90, 0.95, 1.00),
) -> List[Dict[str, Any]]:
    """Deterministic 3x3 sensitivity grid over physical radiometric-gate thresholds."""
    tasks = sorted(task_diagnostics.keys())
    rows: List[Dict[str, Any]] = []
    for dm_th in delta_mu_grid:
        for rs_th in rho_sigma_grid:
            oas: List[float] = []
            f1s: List[float] = []
            reg_a = 0
            reg_b = 0
            for t in tasks:
                dm, rs = task_diagnostics[t]
                if (dm > dm_th) or (rs < rs_th):
                    reg_a += 1
                    oas.append(force_a_per_task[t]["oa_mean"])
                    f1s.append(force_a_per_task[t]["macro_f1_mean"])
                else:
                    reg_b += 1
                    oas.append(force_b_per_task[t]["oa_mean"])
                    f1s.append(force_b_per_task[t]["macro_f1_mean"])
            mean_oa = round(float(np.mean(oas)), 2)
            mean_f1 = round(float(np.mean(f1s)), 2)
            rows.append(
                {
                    "delta_mu_thresh": dm_th,
                    "rho_sigma_thresh": rs_th,
                    "regime_a_tasks": reg_a,
                    "regime_b_tasks": reg_b,
                    "mean_oa_pct": mean_oa,
                    "mean_macro_f1_pct": mean_f1,
                    "mean_delta_oa_pp": round(mean_oa - source_only_mean_oa, 2),
                }
            )
    return rows


def _save_all(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def render_tsne_and_maps(
    vis_tasks: Sequence[str],
    device: torch.device,
    out_fig_dir: Path,
    *,
    seed: int = 512,
    epochs: int = 40,
    paths: Dict[str, str] = DEFAULT_PATHS,
) -> Dict[str, Any]:
    """Generate 600-DPI Fig4_Paper2_tSNE_Alignment and Fig5_Paper2_Target_Maps."""
    methods = ("Source-Only", "AdaBN", "WSP-CGA (Full)")
    titles = ("Source-Only", "AdaBN (Collapse)", "WSP-CGA (Ours)")
    palette = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7"]

    fig_tsne, axes_tsne = plt.subplots(len(vis_tasks), 3, figsize=(11.2, 3.4 * len(vis_tasks)))
    fig_map, axes_map = plt.subplots(len(vis_tasks), 4, figsize=(12.2, 3.3 * len(vis_tasks)))
    if len(vis_tasks) == 1:
        axes_tsne = axes_tsne[None, :]
        axes_map = axes_map[None, :]

    vis_meta: Dict[str, Any] = {}
    for row_idx, task in enumerate(vis_tasks):
        pair = load_domain_pair(task, paths=paths)
        h, w = pair["tgt_hw"]
        gt_2d = pair["tgt_labels_flat"].reshape(h, w)
        class_names = pair["class_names"]

        # Ground-truth panel
        cmap = ListedColormap(["#1A1A1A"] + palette[: pair["num_classes"]])
        ax_gt = axes_map[row_idx, 0]
        ax_gt.imshow(gt_2d, cmap=cmap, vmin=0, vmax=pair["num_classes"], interpolation="nearest")
        ax_gt.set_title(f"{task.replace('_', ' ')}\nGround Truth", fontsize=9, fontweight="bold")
        ax_gt.axis("off")

        vis_meta[task] = {}
        for col_idx, (m_key, m_title) in enumerate(zip(methods, titles)):
            res = run_ablation_trial(
                m_key, pair, seed=seed, device=device, epochs=epochs, return_artifacts=True
            )
            oa = 100.0 * res["metrics"]["oa"]
            f1 = 100.0 * res["metrics"]["macro_f1"]
            vis_meta[task][m_key] = {"oa_pct": round(oa, 2), "macro_f1_pct": round(f1, 2)}

            # Stratified 1,600-point t-SNE sample
            rng = np.random.RandomState(42)
            feats = res["feats_fg"]
            ys = res["eval_y"]
            take_ids = []
            for c in range(pair["num_classes"]):
                c_ids = np.flatnonzero(ys == c)
                k = min(400, len(c_ids))
                if k > 0:
                    take_ids.append(rng.choice(c_ids, size=k, replace=False))
            sel = np.concatenate(take_ids, axis=0)
            emb = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42).fit_transform(
                feats[sel]
            )

            ax_t = axes_tsne[row_idx, col_idx]
            for c in range(pair["num_classes"]):
                mask = ys[sel] == c
                ax_t.scatter(emb[mask, 0], emb[mask, 1], s=7, alpha=0.72, color=palette[c], label=class_names[c], linewidths=0)
            ax_t.set_title(f"{task.replace('_', ' ')} — {m_title}\nOA={oa:.1f}%, F1={f1:.1f}%", fontsize=8.8, fontweight="bold")
            ax_t.set_xticks([])
            ax_t.set_yticks([])
            for sp in ax_t.spines.values():
                sp.set_alpha(0.3)

            # Full-scene target classification map (masked to labeled target pixels for crisp comparison)
            pred_2d = np.zeros(h * w, dtype=np.int64)
            pred_2d[res["eval_idx"]] = res["preds_fg"] + 1
            pred_2d = pred_2d.reshape(h, w)
            ax_m = axes_map[row_idx, col_idx + 1]
            ax_m.imshow(pred_2d, cmap=cmap, vmin=0, vmax=pair["num_classes"], interpolation="nearest")
            ax_m.set_title(f"{m_title}\nOA={oa:.1f}%, F1={f1:.1f}%", fontsize=8.8, fontweight="bold")
            ax_m.axis("off")

    handles = [mpatches.Patch(color=palette[i], label=name) for i, name in enumerate(pair["class_names"])]
    fig_tsne.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig_tsne.suptitle("Target-Domain Feature Alignment (2D t-SNE, Seed 512, Zero Target Labels)", fontsize=11, fontweight="bold", y=1.01)
    fig_tsne.tight_layout()
    _save_all(fig_tsne, out_fig_dir, "Fig4_Paper2_tSNE_Alignment")

    fig_map.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig_map.suptitle("Full-Scene Target Classification Maps (WHU-Hi Cross-Scene Transfer, Seed 512)", fontsize=11, fontweight="bold", y=1.01)
    fig_map.tight_layout()
    _save_all(fig_map, out_fig_dir, "Fig5_Paper2_Target_Maps")
    return vis_meta


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paper 2 WSP-CGA Component Ablation, Gate Sensitivity & Figures")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--baseline-runs-dir", type=Path, default=None, help="Optional existing Paper 2 runs dir to reuse exact Source-Only & WSP-CGA (Full) trials")
    p.add_argument("--tasks", nargs="+", default=list(ALL_TASKS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--skip-figures", action="store_true")
    return p.parse_args(argv)


def _try_reuse_baseline(
    baseline_runs_dir: Optional[Path],
    task: str,
    variant: str,
    seed: int,
    gate_regime_a: bool,
) -> Optional[Dict[str, Any]]:
    if baseline_runs_dir is None or not baseline_runs_dir.exists():
        return None
    src_method: Optional[str] = None
    if variant == "Source-Only":
        src_method = "Source-Only"
    elif variant == "WSP-CGA (Full)":
        src_method = "WSP-CGA"
    elif variant == "WSP-CGA (Force Regime A, w/o Gate)" and gate_regime_a:
        src_method = "WSP-CGA"
    elif variant == "WSP-CGA (Force Regime B, w/o Gate)" and (not gate_regime_a):
        src_method = "WSP-CGA"
    elif variant == "WSP-CGA (w/o Calibrator)" and (not gate_regime_a):
        src_method = "WSP-CGA"

    if src_method is None:
        return None
    p = baseline_runs_dir / task / src_method / f"seed_{seed}.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec["variant"] = variant
    rec["reused_from_baseline"] = str(p)
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    task_diagnostics: Dict[str, Tuple[float, float]] = {}
    records: List[Dict[str, Any]] = []

    for task in args.tasks:
        pair = load_domain_pair(task)
        dm, rs = compute_unlabeled_radiometric_stats(pair)
        task_diagnostics[task] = (round(dm, 4), round(rs, 4))
        gate_a = (dm > 0.50) or (rs < 0.95)
        print(f"[TASK] {task}: delta_mu={dm:.4f}, rho_sigma={rs:.4f}, gate_regime={'A' if gate_a else 'B'}", flush=True)

        for variant in ABLATION_VARIANTS:
            slug = VARIANT_SLUGS[variant]
            for seed in args.seeds:
                run_file = args.out_dir / "runs" / task / slug / f"seed_{seed}.json"
                if run_file.exists():
                    rec = json.loads(run_file.read_text(encoding="utf-8"))
                    records.append(rec)
                    continue
                reused = _try_reuse_baseline(args.baseline_runs_dir, task, variant, seed, gate_a)
                if reused is not None:
                    reused["delta_mu"] = round(dm, 4)
                    reused["rho_sigma"] = round(rs, 4)
                    run_file.parent.mkdir(parents=True, exist_ok=True)
                    run_file.write_text(json.dumps(reused, indent=2), encoding="utf-8")
                    records.append(reused)
                    continue

                rec = run_ablation_trial(variant, pair, seed, device, epochs=args.epochs)
                run_file.parent.mkdir(parents=True, exist_ok=True)
                run_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                records.append(rec)
                m = rec["metrics"]
                print(
                    f"[DONE] {task}/{slug}/s{seed} oa={100*m['oa']:.2f}% aa={100*m['aa']:.2f}% "
                    f"f1={100*m['macro_f1']:.2f}% time={rec['train_time_sec']:.1f}s",
                    flush=True,
                )

    # Aggregate per-(variant, task) and macro ablation table
    by_vt: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in records:
        by_vt.setdefault((r["variant"], r["task"]), []).append(r)

    def _m(x: Dict[str, Any]) -> Dict[str, Any]:
        if "metrics" in x:
            return x["metrics"]
        if "target" in x:
            return x["target"]
        return x

    per_task_table: Dict[str, Dict[str, Dict[str, float]]] = {}
    for (v, t), recs in by_vt.items():
        per_task_table.setdefault(v, {})[t] = {
            "oa_mean": round(float(np.mean([100.0 * _m(x)["oa"] for x in recs])), 2),
            "oa_std": round(float(np.std([100.0 * _m(x)["oa"] for x in recs], ddof=0)), 2),
            "aa_mean": round(float(np.mean([100.0 * _m(x)["aa"] for x in recs])), 2),
            "macro_f1_mean": round(float(np.mean([100.0 * _m(x)["macro_f1"] for x in recs])), 2),
        }

    so_oa_map = {t: per_task_table["Source-Only"][t]["oa_mean"] for t in args.tasks}
    so_mean_oa = float(np.mean(list(so_oa_map.values())))

    ablation_rows: List[Dict[str, Any]] = []
    for v in ABLATION_VARIANTS:
        oas = [per_task_table[v][t]["oa_mean"] for t in args.tasks]
        aas = [per_task_table[v][t]["aa_mean"] for t in args.tasks]
        f1s = [per_task_table[v][t]["macro_f1_mean"] for t in args.tasks]
        pos_oa = sum(1 for t in args.tasks if per_task_table[v][t]["oa_mean"] > so_oa_map[t])
        pos_f1 = sum(1 for t in args.tasks if per_task_table[v][t]["macro_f1_mean"] > per_task_table["Source-Only"][t]["macro_f1_mean"])
        row = {
            "variant": v,
            "mean_oa_pct": round(float(np.mean(oas)), 2),
            "mean_delta_oa_pp": round(float(np.mean(oas)) - so_mean_oa, 2),
            "mean_aa_pct": round(float(np.mean(aas)), 2),
            "mean_macro_f1_pct": round(float(np.mean(f1s)), 2),
            "positive_oa_tasks": pos_oa,
            "positive_f1_tasks": pos_f1,
        }
        ablation_rows.append(row)

    with (args.out_dir / "ablation_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        w.writeheader()
        w.writerows(ablation_rows)

    gate_grid = compute_gate_sensitivity_grid(
        task_diagnostics,
        per_task_table["WSP-CGA (Force Regime A, w/o Gate)"],
        per_task_table["WSP-CGA (Force Regime B, w/o Gate)"],
        source_only_mean_oa=so_mean_oa,
    )
    with (args.out_dir / "gate_sensitivity_grid.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(gate_grid[0].keys()))
        w.writeheader()
        w.writerows(gate_grid)

    vis_meta: Dict[str, Any] = {}
    if not args.skip_figures:
        vis_tasks = [t for t in ("HH_to_LK", "LK_to_HH") if t in args.tasks]
        if vis_tasks:
            print(f"[FIG] Generating 600-DPI Fig4 (t-SNE) & Fig5 (Target Maps) on {vis_tasks}", flush=True)
            vis_meta = render_tsne_and_maps(vis_tasks, device, args.out_dir / "figures", seed=512, epochs=args.epochs)

    summary = {
        "protocol": "paper2_wsp_cga_ablation_and_gate_sensitivity_v1",
        "target_labels_used_in_train": 0,
        "target_labels_used_in_selection": 0,
        "tasks": list(args.tasks),
        "seeds": list(args.seeds),
        "task_diagnostics": {t: {"delta_mu": v[0], "rho_sigma": v[1]} for t, v in task_diagnostics.items()},
        "ablation_macro": ablation_rows,
        "per_task_table": per_task_table,
        "gate_sensitivity_grid": gate_grid,
        "figures_meta": vis_meta,
    }
    (args.out_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(ablation_rows, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
