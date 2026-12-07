"""Recent peer-reviewed UDA SOTA baselines for Paper 2: SHOT (ICML 2020) and CLDA (IEEE TGRS 2022).

Uses the EXACT same WavelengthSpectralSpatialNet backbone, 6 tasks, 3 seeds (64, 512, 2048),
and strictly unsupervised zero-target-label protocol as `run_paper2_cross_sensor_benchmark.py`,
producing a merged 8-method comparison table for Paper 2 Table I & Table II.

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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.paper2_cross_sensor_adaptation import (
    WavelengthSpectralSpatialNet,
    coral_loss,
)
from scripts.run_paper2_cross_sensor_benchmark import (
    ALL_TASKS,
    DEFAULT_SEEDS,
    TASK_META,
    _extract_patches,
    _sample_source_and_unlabeled_target,
    compute_metrics,
    load_domain_pair,
    set_seed,
)


RECENT_SOTA_METHODS = ("SHOT", "CLDA")
RECENT_PROVENANCE = {
    "SHOT": {"venue": "ICML 2020", "provenance": "independent_pytorch_from_liang2020"},
    "CLDA": {"venue": "IEEE TGRS 2022", "provenance": "independent_pytorch_from_liu2022"},
}


def shot_im_loss(logits_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """SHOT Information Maximization loss: conditional entropy minimization - marginal entropy maximization."""
    probs = F.softmax(logits_t, dim=1)
    ent_cond = -(probs * torch.log(probs.clamp_min(1e-6))).sum(dim=1).mean()
    m_prob = probs.mean(dim=0)
    ent_marg = -(m_prob * torch.log(m_prob.clamp_min(1e-6))).sum()
    return ent_cond, -ent_marg


@torch.no_grad()
def _compute_shot_pseudo_labels(
    model: WavelengthSpectralSpatialNet,
    tgt_pad: torch.Tensor,
    tgt_u_t: torch.Tensor,
    tgt_w: int,
    patch_size: int,
    num_classes: int,
    batch_size: int = 256,
) -> torch.Tensor:
    """Two-pass nearest-centroid pseudo-labeling per Liang et al. (ICML 2020)."""
    model.eval()
    feats_list: List[torch.Tensor] = []
    probs_list: List[torch.Tensor] = []
    for i in range(0, tgt_u_t.numel(), batch_size):
        xt = _extract_patches(tgt_pad, tgt_u_t[i : i + batch_size], tgt_w, patch_size)
        logits, feat = model(xt)
        feats_list.append(F.normalize(feat, dim=1))
        probs_list.append(F.softmax(logits, dim=1))
    all_f = torch.cat(feats_list, dim=0)  # (N, D)
    all_p = torch.cat(probs_list, dim=0)  # (N, C)

    # Pass 1: probability-weighted centroids
    w_sum = all_p.sum(dim=0, keepdim=True).t().clamp_min(1e-6)  # (C, 1)
    centroids = F.normalize((all_p.t() @ all_f) / w_sum, dim=1)  # (C, D)
    pred1 = (all_f @ centroids.t()).argmax(dim=1)

    # Pass 2: hard-assignment centroid refinement
    oh = F.one_hot(pred1, num_classes=num_classes).float()
    c_cnt = oh.sum(dim=0, keepdim=True).t()
    has_c = (c_cnt > 0.5).float()
    c2 = F.normalize((oh.t() @ all_f) / c_cnt.clamp_min(1.0), dim=1)
    centroids = F.normalize(has_c * c2 + (1.0 - has_c) * centroids, dim=1)
    pred2 = (all_f @ centroids.t()).argmax(dim=1)
    return pred2


def clda_contrastive_loss(
    src_feat: torch.Tensor,
    src_y: torch.Tensor,
    tgt_feat: torch.Tensor,
    tgt_logits: torch.Tensor,
    src_proto: torch.Tensor,
    num_classes: int,
    *,
    temperature: float = 0.1,
    conf_threshold: float = 0.70,
    ema_momentum: float = 0.9,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized class-wise contrastive InfoNCE + prototype distribution alignment (CLDA)."""
    sf = F.normalize(src_feat, dim=1)
    tf = F.normalize(tgt_feat, dim=1)

    src_oh = F.one_hot(src_y, num_classes=num_classes).float()
    src_cnt = src_oh.sum(dim=0, keepdim=True).t()
    has_src = (src_cnt > 0.5).float()
    batch_proto = F.normalize((src_oh.t() @ sf.detach()) / src_cnt.clamp_min(1.0), dim=1)
    prev_init = (src_proto.abs().sum(dim=1, keepdim=True) > 1e-6).float()
    blended = F.normalize(ema_momentum * src_proto + (1.0 - ema_momentum) * batch_proto, dim=1)
    new_proto = (has_src * (prev_init * blended + (1.0 - prev_init) * batch_proto) + (1.0 - has_src) * src_proto).detach()

    probs_t = F.softmax(tgt_logits, dim=1)
    conf, pseudo_y = probs_t.max(dim=1)

    # Class-wise prototype alignment
    weights = probs_t * (conf >= 0.5).float().unsqueeze(1)
    w_sum = weights.sum(dim=0, keepdim=True).t()
    tgt_proto = F.normalize((weights.t() @ tf) / w_sum.clamp_min(1e-3), dim=1)
    active = ((w_sum > 1e-3) & (new_proto.abs().sum(dim=1, keepdim=True) > 1e-6)).float().squeeze(1)
    proto_loss = ((tgt_proto - new_proto).pow(2).sum(dim=1) * active).sum() / active.sum().clamp_min(1.0)

    # Inter-domain class-wise contrastive InfoNCE against source prototypes
    sim_logits = (tf @ new_proto.t()) / temperature  # (B, C)
    per_sample_nce = F.cross_entropy(sim_logits, pseudo_y, reduction="none")
    conf_mask = (conf >= conf_threshold).float()
    nce_loss = (per_sample_nce * conf_mask).sum() / conf_mask.sum().clamp_min(1.0)
    return proto_loss, nce_loss, new_proto


def run_recent_sota_trial(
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
    infer_batch_size: int = 512,
) -> Dict[str, Any]:
    """Run one strictly unsupervised SHOT or CLDA trial (zero target labels used)."""
    if method not in RECENT_SOTA_METHODS:
        raise ValueError(f"Unknown method: {method!r}")
    set_seed(seed)

    num_classes = pair["num_classes"]
    num_anchors = int(pair["src_aligned_chw"].shape[0])
    _, src_w = pair["src_hw"]
    _, tgt_w = pair["tgt_hw"]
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

    model = WavelengthSpectralSpatialNet(num_anchors=num_anchors, feat_dim=128, num_classes=num_classes).to(device)
    n_src = src_idx_t.numel()
    n_tgt = tgt_u_t.numel()
    steps_per_epoch = max(1, math.ceil(n_src / batch_size))
    t0 = time.perf_counter()

    if method == "SHOT":
        # Stage 1: Source-only pretraining with label smoothing (0.1)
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
                loss = F.cross_entropy(logits_s, ys, label_smoothing=0.1)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sch.step()

        # Stage 2: Source-free target adaptation (freeze classifier, IM + centroid pseudo-labeling)
        for p in model.classifier.parameters():
            p.requires_grad = False
        adapt_params = [p for p in model.parameters() if p.requires_grad]
        opt_t = torch.optim.AdamW(adapt_params, lr=lr * 0.2, weight_decay=1e-4)
        adapt_epochs = max(5, min(15, epochs // 2))
        tgt_steps = max(1, math.ceil(n_tgt / batch_size))
        for _ in range(adapt_epochs):
            pseudo_all = _compute_shot_pseudo_labels(model, tgt_pad, tgt_u_t, tgt_w, patch_size, num_classes)
            model.train()
            perm_t = torch.randperm(n_tgt, device=device)
            for step in range(tgt_steps):
                t_slice = perm_t[step * batch_size : (step + 1) * batch_size]
                if t_slice.numel() < 4:
                    continue
                xt = _extract_patches(tgt_pad, tgt_u_t[t_slice], tgt_w, patch_size)
                py = pseudo_all[t_slice]
                opt_t.zero_grad(set_to_none=True)
                logits_t, _ = model(xt)
                ent_c, neg_ent_m = shot_im_loss(logits_t)
                loss_pl = F.cross_entropy(logits_t, py)
                loss = ent_c + neg_ent_m + 0.3 * loss_pl
                loss.backward()
                nn.utils.clip_grad_norm_(adapt_params, 5.0)
                opt_t.step()
    else:
        # CLDA: Joint class-wise contrastive InfoNCE + prototype + CORAL alignment
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)
        src_proto = torch.zeros(num_classes, 128, device=device)
        for epoch in range(1, epochs + 1):
            model.train()
            perm_s = torch.randperm(n_src, device=device)
            perm_t = torch.randperm(n_tgt, device=device)
            ramp = min(1.0, max(0.0, (epoch - 4) / max(1.0, 0.4 * epochs)))
            for step in range(steps_per_epoch):
                s_slice = perm_s[step * batch_size : (step + 1) * batch_size]
                t_start = (step * batch_size) % n_tgt
                t_slice = perm_t[t_start : t_start + s_slice.numel()]
                if t_slice.numel() < 4:
                    t_slice = perm_t[: min(batch_size, n_tgt)]
                xs = _extract_patches(src_pad, src_idx_t[s_slice], src_w, patch_size)
                ys = src_y_t[s_slice]
                xt = _extract_patches(tgt_pad, tgt_u_t[t_slice], tgt_w, patch_size)

                opt.zero_grad(set_to_none=True)
                logits_s, feat_s = model(xs)
                logits_t, feat_t = model(xt)
                loss_ce = F.cross_entropy(logits_s, ys, label_smoothing=0.05)
                p_loss, nce_loss, src_proto = clda_contrastive_loss(
                    feat_s, ys, feat_t, logits_t, src_proto, num_classes
                )
                loss = loss_ce + ramp * (0.25 * p_loss + 0.15 * nce_loss + 0.10 * coral_loss(feat_s, feat_t))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sch.step()

    elapsed = time.perf_counter() - t0
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model.eval()
    preds_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(tgt_eval_np), infer_batch_size):
            idx_b = torch.as_tensor(tgt_eval_np[i : i + infer_batch_size], dtype=torch.long, device=device)
            xt = _extract_patches(tgt_pad, idx_b, tgt_w, patch_size)
            logits, _ = model(xt)
            preds_chunks.append(logits.argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds_chunks, axis=0)
    metrics = compute_metrics(preds, tgt_eval_y_np, num_classes)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "task": pair["task"],
        "pair_type": pair["meta"]["pair_type"],
        "method": method,
        "venue": RECENT_PROVENANCE[method]["venue"],
        "seed": int(seed),
        "target_labels_used_in_train": 0,
        "target_labels_used_in_selection": 0,
        "train_wall_seconds": round(elapsed, 2),
        "target": metrics,
        "provenance": RECENT_PROVENANCE[method],
    }


def merge_8method_table(
    new_records: List[Dict[str, Any]],
    base_csv: Optional[Path],
    out_dir: Path,
    tasks: Sequence[str] = ALL_TASKS,
) -> Dict[str, Any]:
    """Merge SHOT + CLDA with existing 6-method Paper 2 transfer table into 8-method comparison."""
    rows: List[Dict[str, Any]] = []
    so_oa: Dict[str, float] = {}
    so_f1: Dict[str, float] = {}

    if base_csv is not None and base_csv.exists():
        with base_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(
                    {
                        "task": r["task"],
                        "pair_type": r["pair_type"],
                        "method": r["method"],
                        "venue": r["venue"],
                        "oa_mean": float(r["oa_mean"]),
                        "oa_std": float(r["oa_std"]),
                        "aa_mean": float(r["aa_mean"]),
                        "aa_std": float(r["aa_std"]),
                        "kappa_mean": float(r["kappa_mean"]),
                        "kappa_std": float(r["kappa_std"]),
                        "macro_f1_mean": float(r["macro_f1_mean"]),
                        "macro_f1_std": float(r["macro_f1_std"]),
                        "delta_oa_vs_source_only_pp": float(r["delta_oa_vs_source_only_pp"]),
                    }
                )
                if r["method"] == "Source-Only":
                    so_oa[r["task"]] = float(r["oa_mean"])
                    so_f1[r["task"]] = float(r["macro_f1_mean"])

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in new_records:
        grouped.setdefault((rec["task"], rec["method"]), []).append(rec)

    for task in tasks:
        for method in RECENT_SOTA_METHODS:
            recs = grouped.get((task, method), [])
            if not recs:
                continue
            oas = [100.0 * x["target"]["oa"] for x in recs]
            aas = [100.0 * x["target"]["aa"] for x in recs]
            kps = [100.0 * x["target"]["kappa"] for x in recs]
            f1s = [100.0 * x["target"]["macro_f1"] for x in recs]
            oa_m = round(float(np.mean(oas)), 2)
            rows.append(
                {
                    "task": task,
                    "pair_type": TASK_META[task]["pair_type"],
                    "method": method,
                    "venue": RECENT_PROVENANCE[method]["venue"],
                    "oa_mean": oa_m,
                    "oa_std": round(float(np.std(oas, ddof=0)), 2),
                    "aa_mean": round(float(np.mean(aas)), 2),
                    "aa_std": round(float(np.std(aas, ddof=0)), 2),
                    "kappa_mean": round(float(np.mean(kps)), 2),
                    "kappa_std": round(float(np.std(kps, ddof=0)), 2),
                    "macro_f1_mean": round(float(np.mean(f1s)), 2),
                    "macro_f1_std": round(float(np.std(f1s, ddof=0)), 2),
                    "delta_oa_vs_source_only_pp": round(oa_m - so_oa.get(task, oa_m), 2),
                }
            )

    # Order cleanly by task, then canonical 8 methods
    order = ("Source-Only", "AdaBN", "Deep-CORAL", "DAN-MMD", "DANN", "SHOT", "CLDA", "WSP-CGA")
    task_idx = {t: i for i, t in enumerate(tasks)}
    meth_idx = {m: i for i, m in enumerate(order)}
    rows.sort(key=lambda r: (task_idx.get(r["task"], 99), meth_idx.get(r["method"], 99)))

    with (out_dir / "paper2_8method_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    macro: Dict[str, Any] = {}
    for m in order:
        mrows = [r for r in rows if r["method"] == m]
        if not mrows:
            continue
        macro[m] = {
            "venue": mrows[0]["venue"],
            "mean_oa_pct": round(float(np.mean([r["oa_mean"] for r in mrows])), 2),
            "mean_aa_pct": round(float(np.mean([r["aa_mean"] for r in mrows])), 2),
            "mean_macro_f1_pct": round(float(np.mean([r["macro_f1_mean"] for r in mrows])), 2),
            "mean_delta_oa_pp": round(float(np.mean([r["delta_oa_vs_source_only_pp"] for r in mrows])), 2),
            "positive_oa_tasks": sum(1 for r in mrows if r["delta_oa_vs_source_only_pp"] > 0),
            "positive_f1_tasks": sum(1 for r in mrows if r["macro_f1_mean"] > so_f1.get(r["task"], 1e9)),
        }

    summary = {
        "protocol": "paper2_8method_unsupervised_uda_comparison_v1",
        "target_labels_used_in_train": 0,
        "target_labels_used_in_selection": 0,
        "macro_summary": macro,
        "rows": rows,
    }
    (out_dir / "paper2_8method_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paper 2 Recent UDA SOTA Baselines (SHOT + CLDA)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--base-transfer-csv", type=Path, default=None)
    p.add_argument("--tasks", nargs="+", default=list(ALL_TASKS))
    p.add_argument("--methods", nargs="+", default=list(RECENT_SOTA_METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    records: List[Dict[str, Any]] = []

    for task in args.tasks:
        pair = load_domain_pair(task)
        for method in args.methods:
            for seed in args.seeds:
                run_file = args.out_dir / "runs" / task / method / f"seed_{seed}.json"
                if run_file.exists():
                    records.append(json.loads(run_file.read_text(encoding="utf-8")))
                    continue
                rec = run_recent_sota_trial(method, pair, seed, device, epochs=args.epochs)
                run_file.parent.mkdir(parents=True, exist_ok=True)
                run_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                records.append(rec)
                m = rec["target"]
                print(
                    f"[DONE] {task}/{method}/s{seed} oa={100*m['oa']:.2f}% aa={100*m['aa']:.2f}% "
                    f"f1={100*m['macro_f1']:.2f}% time={rec['train_wall_seconds']:.1f}s",
                    flush=True,
                )

    summary = merge_8method_table(records, args.base_transfer_csv, args.out_dir, tasks=args.tasks)
    print(json.dumps(summary["macro_summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
