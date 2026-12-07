"""Evaluate WP11 dynamic early-exit, small-class wrong-exit, three-head protection and real latency on independent physical confirmation tiles (never reusing the 45 devval selection points)."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import sys
from time import perf_counter_ns

import numpy as np
from scipy.io import loadmat
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.dynamic_curve import quality as curve_quality
from evaluation.wp11_confirmation import build_requests, confirmation_environment, load_held_aside_tiles, unused_tiles
from evaluation.wp11_model_pair import LIGHT_PINS, MODEL_FILES, load_pair
from inference import tile_cascade
from inference.native_deployment import Request, matched_random
from inference.route_controls import _output_hash, fixed_cascade, random_cascade, random_plan, request_hash
from inference.tile_cascade import gate_score
from inference.trained_light import trained_cascade
from loadData.dataset_registry import DATASETS
from loadData.spatial_tiles import tile_slice
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code, tensor_hash, write_json
from transfer.g3_training import state_hash
from transfer.registered_development import _read, load_development
from unittest.mock import patch


HEADS = ("fused", "graph", "cnn")
CRITERIA = {
    "margin": [0.0005, 0.0010, 0.0015, 0.0020, 0.0025, 0.0030, 0.0040, 0.0080],
    "max_probability": [0.19, 0.21, 0.23, 0.25, 0.27, 0.29, 0.32, 0.36],
    "entropy": [2.05, 1.98, 1.92, 1.88, 1.84, 1.80, 1.72, 1.65],
}
RANDOM_SEEDS = (64, 512, 2048)
DEFAULT_MAX_DROP = dict(oa=0.01, aa=0.01, recall=0.02)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _present_metrics(y, probs, classes, ece_bins=10, nll_eps=1e-8):
    """Compute OA, AA over present classes, Macro-F1 over present classes, Kappa, NLL, ECE and per-class stats."""
    q = curve_quality(y, probs, classes, ece_bins, nll_eps)
    matrix = np.asarray(q["confusion"], dtype=np.int64)
    support = matrix.sum(axis=1)
    pred_counts = matrix.sum(axis=0)
    diag = np.diag(matrix)
    present = [i for i in range(classes) if support[i] > 0]
    recalls_present = [float(diag[i] / support[i]) for i in present]
    aa_present = float(sum(recalls_present) / len(recalls_present)) if present else None
    f1_present = [
        float(2 * diag[i] / (support[i] + pred_counts[i])) if (support[i] + pred_counts[i]) > 0 else 0.0
        for i in present
    ]
    macro_f1_present = float(sum(f1_present) / len(f1_present)) if present else None
    total = int(support.sum())
    expected = float((support * pred_counts).sum() / (total ** 2)) if total else 0.0
    kappa = float((q["oa"] - expected) / (1.0 - expected)) if (total and expected < 1.0) else None
    return dict(
        count=total,
        present_classes=[i + 1 for i in present],
        absent_classes=[i + 1 for i in range(classes) if support[i] == 0],
        support=q["support"],
        recall=[float(diag[i] / support[i]) if support[i] > 0 else None for i in range(classes)],
        oa=q["oa"],
        aa_present=aa_present,
        macro_f1_present=macro_f1_present,
        kappa=kappa,
        nll=q["nll"],
        ece=q["ece"],
    )


def evaluate_routing(tile_rows, fast_keys, classes, *, small_class_threshold=500):
    """Score one routing assignment against all three full heads and compute per-class / small-class wrong-exit stats."""
    fast_set = set(fast_keys)
    ys, routed_p, light_p = [], [], []
    full_heads = {h: [] for h in HEADS}
    use_fast_flags = []
    accepted_tiles = 0

    for row in tile_rows:
        y = row["labels"]
        mask = y > 0
        if not mask.any():
            continue
        is_fast = row["id"] in fast_set
        accepted_tiles += int(is_fast)
        y_valid = y[mask]
        lp = row["light"][mask]
        fp = {h: row["full"][h][mask] for h in HEADS}
        rp = lp if is_fast else fp["fused"]
        ys.append(y_valid)
        routed_p.append(rp)
        light_p.append(lp)
        for h in HEADS:
            full_heads[h].append(fp[h])
        use_fast_flags.append(np.full(len(y_valid), is_fast, dtype=bool))

    y_all = np.concatenate(ys)
    routed_all = np.concatenate(routed_p, axis=0)
    light_all = np.concatenate(light_p, axis=0)
    full_all = {h: np.concatenate(full_heads[h], axis=0) for h in HEADS}
    fast_mask = np.concatenate(use_fast_flags)

    routed_m = _present_metrics(y_all, routed_all, classes)
    full_m = {h: _present_metrics(y_all, full_all[h], classes) for h in HEADS}

    pred_light = light_all.argmax(axis=1) + 1
    pred_fused = full_all["fused"].argmax(axis=1) + 1
    bad_light = pred_light != y_all
    good_fused = pred_fused == y_all

    per_class = []
    present_supports = [(c, int((y_all == c).sum())) for c in range(1, classes + 1) if (y_all == c).any()]
    small_classes = sorted(c for c, sup in present_supports if sup < small_class_threshold)
    if not small_classes and present_supports:
        small_classes = [c for c, _ in sorted(present_supports, key=lambda kv: kv[1])[:3]]

    for c in range(1, classes + 1):
        cmask = y_all == c
        sup = int(cmask.sum())
        if sup == 0:
            per_class.append(dict(
                class_id=c, support=0, is_small_class=False,
                accepted_points=0, accepted_rate=None,
                wrong_exit_points=0, wrong_exit_rate_given_accepted=None,
                wrong_exit_rate_of_class=None, full_correct_wrong_exit=0,
                fallback_points=0, fallback_fast_errors=0, fallback_corrected=0,
                routed_recall=None, full_fused_recall=None, full_graph_recall=None, full_cnn_recall=None,
                delta_recall_vs_fused=None,
            ))
            continue
        acc = int((cmask & fast_mask).sum())
        we = int((cmask & fast_mask & bad_light).sum())
        fc_we = int((cmask & fast_mask & bad_light & good_fused).sum())
        fb = int((cmask & ~fast_mask).sum())
        fb_err = int((cmask & ~fast_mask & bad_light).sum())
        fb_corr = int((cmask & ~fast_mask & bad_light & good_fused).sum())
        r_rec = routed_m["recall"][c - 1]
        ff_rec = full_m["fused"]["recall"][c - 1]
        per_class.append(dict(
            class_id=c, support=sup, is_small_class=(c in small_classes),
            accepted_points=acc, accepted_rate=float(acc / sup),
            wrong_exit_points=we,
            wrong_exit_rate_given_accepted=(float(we / acc) if acc > 0 else None),
            wrong_exit_rate_of_class=float(we / sup),
            full_correct_wrong_exit=fc_we,
            fallback_points=fb, fallback_fast_errors=fb_err, fallback_corrected=fb_corr,
            routed_recall=r_rec, full_fused_recall=ff_rec,
            full_graph_recall=full_m["graph"]["recall"][c - 1],
            full_cnn_recall=full_m["cnn"]["recall"][c - 1],
            delta_recall_vs_fused=float(r_rec - ff_rec),
        ))

    # Aggregate small-class protection and wrong-exit stats
    small_rows = [r for r in per_class if r["is_small_class"] and r["support"] > 0]
    sm_sup = sum(r["support"] for r in small_rows)
    sm_acc = sum(r["accepted_points"] for r in small_rows)
    sm_we = sum(r["wrong_exit_points"] for r in small_rows)
    sm_fc_we = sum(r["full_correct_wrong_exit"] for r in small_rows)
    sm_worst_drop = min((r["delta_recall_vs_fused"] for r in small_rows), default=0.0)

    # Three-head protection deltas (routed vs each full head)
    three_head = {}
    for h in HEADS:
        bm = full_m[h]
        drops = [
            float(routed_m["recall"][c - 1] - bm["recall"][c - 1])
            for c in routed_m["present_classes"]
        ]
        three_head[h] = dict(
            full_oa=bm["oa"], full_aa_present=bm["aa_present"],
            full_macro_f1_present=bm["macro_f1_present"], full_kappa=bm["kappa"],
            delta_oa=float(routed_m["oa"] - bm["oa"]),
            delta_aa_present=float(routed_m["aa_present"] - bm["aa_present"]),
            worst_present_class_recall_delta=float(min(drops)) if drops else 0.0,
        )

    total_acc = int(fast_mask.sum())
    total_we = int((fast_mask & bad_light).sum())
    total_fc_we = int((fast_mask & bad_light & good_fused).sum())
    total_fb_err = int((~fast_mask & bad_light).sum())
    total_fb_corr = int((~fast_mask & bad_light & good_fused).sum())

    return dict(
        accepted_tiles=accepted_tiles,
        total_tiles=len(tile_rows),
        accepted_tile_fraction=float(accepted_tiles / len(tile_rows)) if tile_rows else 0.0,
        accepted_points=total_acc,
        total_points=len(y_all),
        accepted_point_fraction=float(total_acc / len(y_all)) if len(y_all) else 0.0,
        wrong_exit_points=total_we,
        wrong_exit_rate_given_accepted=(float(total_we / total_acc) if total_acc > 0 else None),
        wrong_exit_rate_overall=float(total_we / len(y_all)) if len(y_all) else 0.0,
        full_correct_wrong_exit=total_fc_we,
        fallback_fast_errors=total_fb_err,
        fallback_corrected=total_fb_corr,
        correction_rate_given_fallback_error=(float(total_fb_corr / total_fb_err) if total_fb_err > 0 else None),
        routed_metrics=routed_m,
        three_head_protection=three_head,
        small_classes=small_classes,
        small_class_summary=dict(
            support=sm_sup, accepted_points=sm_acc,
            accepted_rate=(float(sm_acc / sm_sup) if sm_sup else None),
            wrong_exit_points=sm_we,
            wrong_exit_rate_given_accepted=(float(sm_we / sm_acc) if sm_acc else None),
            wrong_exit_rate_of_small_classes=(float(sm_we / sm_sup) if sm_sup else None),
            full_correct_wrong_exit=sm_fc_we,
            worst_small_class_recall_delta_vs_fused=float(sm_worst_drop),
        ),
        per_class=per_class,
    )


def calibrate_on_tiles(cal_rows, classes, criterion, thresholds, max_drop=None):
    """Freeze one threshold on calibration tiles only, with safe keep_full fallback."""
    max_drop = DEFAULT_MAX_DROP if max_drop is None else max_drop
    candidates = []
    # Full baseline (index 0)
    full_eval = evaluate_routing(cal_rows, [], classes)
    candidates.append(dict(kind="full", threshold=None, accepted_tiles=0,
                           passes_protection=True, evaluation=full_eval))
    for tau in thresholds:
        fast_keys = []
        for row in cal_rows:
            score = gate_score(torch.from_numpy(row["light"]), criterion)
            ok = (score <= tau) if criterion == "entropy" else (score >= tau)
            if ok:
                fast_keys.append(row["id"])
        ev = evaluate_routing(cal_rows, fast_keys, classes)
        th = ev["three_head_protection"]["fused"]
        passes = (
            -th["delta_oa"] <= max_drop["oa"]
            and -th["delta_aa_present"] <= max_drop["aa"]
            and -th["worst_present_class_recall_delta"] <= max_drop["recall"]
        )
        candidates.append(dict(kind="adaptive", threshold=tau, accepted_tiles=ev["accepted_tiles"],
                               passes_protection=bool(passes), evaluation=ev))
    eligible = [i for i, c in enumerate(candidates) if c["passes_protection"]]
    selected_idx = max(eligible, key=lambda i: candidates[i]["accepted_tiles"]) if eligible else 0
    selected = candidates[selected_idx]
    return dict(
        criterion=criterion,
        thresholds=list(thresholds),
        max_drop=dict(max_drop),
        selected_index=selected_idx,
        selected_kind=selected["kind"],
        selected_threshold=selected["threshold"],
        selected_calibration_accepted_tiles=selected["accepted_tiles"],
        candidates=[{k: v for k, v in c.items() if k != "evaluation"} | {
            "cal_oa": c["evaluation"]["routed_metrics"]["oa"],
            "cal_aa_present": c["evaluation"]["routed_metrics"]["aa_present"],
            "cal_delta_oa": c["evaluation"]["three_head_protection"]["fused"]["delta_oa"],
            "cal_worst_recall_delta": c["evaluation"]["three_head_protection"]["fused"]["worst_present_class_recall_delta"],
        } for c in candidates],
    )


def measure_runtime_arms(full, published_light, raw_requests, arm_specs, *, warmups=2, repeats=12):
    """Measure real p50/p95 wall latency, graph time, and routing/fallback overhead via trained/fixed/random cascade."""
    keys = list(arm_specs)
    req_hash = request_hash(raw_requests)
    full_sha = state_hash(full)
    light_sha = state_hash(published_light.model)

    prepared_plans = {}
    for k, spec in arm_specs.items():
        if spec["mode"] == "direct":
            fset = set(spec["fast_keys"])
            plan = dict(
                format="dy-fixed-path-v1", input_hash=req_hash, full_state=full_sha,
                light_state=light_sha, min_coverage=1.0,
                routes=[dict(id=r["id"], route="fast" if r["id"] in fset else "full") for r in raw_requests],
            )
            prepared_plans[k] = (plan, digest(plan))
        elif spec["mode"] == "random":
            fset = set(spec["fast_keys"])
            ref = [dict(id=r["id"], route="fast" if r["id"] in fset else "full") for r in raw_requests]
            plan = random_plan(full, published_light, raw_requests, ref, seed=spec.get("seed", 64), min_coverage=1.0)
            prepared_plans[k] = (plan, digest(plan))

    def run_once(name):
        spec = arm_specs[name]
        mode = spec["mode"]
        stats = dict(graph_builds=0, graph_ms=0.0, gate_calls=0, gate_ms=0.0)
        builder = full.backbone.learnable_graph
        orig_graph = builder.build_graph
        orig_gate = tile_cascade.gate_score

        def timed_graph(*args, **kwargs):
            t0 = perf_counter_ns()
            res = orig_graph(*args, **kwargs)
            stats["graph_builds"] += 1
            stats["graph_ms"] += (perf_counter_ns() - t0) / 1e6
            return res

        def timed_gate(*args, **kwargs):
            t0 = perf_counter_ns()
            res = orig_gate(*args, **kwargs)
            stats["gate_calls"] += 1
            stats["gate_ms"] += (perf_counter_ns() - t0) / 1e6
            return res

        with patch.object(builder, "build_graph", side_effect=timed_graph), \
                patch.object(tile_cascade, "gate_score", side_effect=timed_gate):
            t0 = perf_counter_ns()
            if mode == "full":
                out = trained_cascade(full, published_light, raw_requests, mode="full", min_coverage=1.0)
            elif mode == "light":
                out = trained_cascade(full, published_light, raw_requests, mode="fast", min_coverage=1.0)
            elif mode == "adaptive":
                out = trained_cascade(full, published_light, raw_requests, mode="adaptive",
                                      criterion=spec.get("criterion", "margin"),
                                      threshold=spec["threshold"], min_coverage=1.0)
            elif mode == "random":
                plan, pin = prepared_plans[name]
                out = random_cascade(full, published_light, raw_requests, plan, expected_plan_hash=pin)
            elif mode == "direct":
                plan, pin = prepared_plans[name]
                out = fixed_cascade(full, published_light, raw_requests, plan, expected_plan_hash=pin)
            else:
                raise ValueError(f"Unknown arm mode: {mode}")
            elapsed = (perf_counter_ns() - t0) / 1e6
        counts = dict(out["counts"], graph_builds=stats["graph_builds"], gate_calls=stats["gate_calls"])
        return dict(output=out, hash=_output_hash(out), counts=counts,
                    elapsed_ms=elapsed, graph_ms=stats["graph_ms"], gate_ms=stats["gate_ms"])

    baselines = {}
    for k in keys:
        res = run_once(k)
        baselines[k] = dict(hash=res["hash"], counts=res["counts"])
    for _ in range(warmups):
        for k in keys:
            run_once(k)

    samples = {k: dict(elapsed_ms=[], graph_ms=[], gate_ms=[]) for k in keys}
    for r in range(repeats):
        order = keys[r % len(keys):] + keys[:r % len(keys)]
        for k in order:
            res = run_once(k)
            if res["hash"] != baselines[k]["hash"] or res["counts"] != baselines[k]["counts"]:
                raise RuntimeError(f"Timing output or route drifted for arm {k}")
            samples[k]["elapsed_ms"].append(float(res["elapsed_ms"]))
            samples[k]["graph_ms"].append(float(res["graph_ms"]))
            samples[k]["gate_ms"].append(float(res["gate_ms"]))

    total_pixels = sum(int(req["x"].shape[0] * req["x"].shape[1]) for req in raw_requests)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = {}
    for k in keys:
        el = samples[k]["elapsed_ms"]
        gr = samples[k]["graph_ms"]
        gt = samples[k]["gate_ms"]
        p50 = float(statistics.median(el))
        p95 = float(statistics.quantiles(el, n=100, method="inclusive")[94]) if len(el) >= 2 else p50
        gp50 = float(statistics.median(gr))
        gp95 = float(statistics.quantiles(gr, n=100, method="inclusive")[94]) if len(gr) >= 2 else gp50
        gate_p50 = float(statistics.median(gt))
        summary[k] = dict(
            mode=arm_specs[k]["mode"],
            repeats=repeats,
            warmups=warmups,
            p50_ms=p50,
            p95_ms=p95,
            mean_ms=float(statistics.mean(el)),
            sd_ms=float(statistics.stdev(el)) if len(el) > 1 else 0.0,
            graph_p50_ms=gp50,
            graph_p95_ms=gp95,
            gate_p50_ms=gate_p50,
            non_graph_p50_ms=float(p50 - gp50),
            blocks_per_second=float(len(raw_requests) * 1000.0 / p50),
            pixels_per_second=float(total_pixels * 1000.0 / p50),
            counts=baselines[k]["counts"],
            graph_skips=len(raw_requests) - baselines[k]["counts"]["graph_builds"],
            output_hash=baselines[k]["hash"],
            peak_rss_mib=rss_mib,
        )
    return summary, baselines


def run_evaluation(release_pin, observations_pin, role_plan_pin, gt_mat_path, out_dir, code,
                   *, warmups=2, repeats=12, scale=100):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ValueError(f"Output directory already exists: {out_dir}")

    release = json.loads(_read(release_pin))
    obs = json.loads(_read(observations_pin))
    role_plan = json.loads(_read(role_plan_pin))

    scene, record, dev_files = load_development(release["development"])
    spec = {k: release[k] for k in (*MODEL_FILES, *LIGHT_PINS)}
    spec["matched_release"] = release_pin
    full, published_light, history, pair_pins = load_pair(spec, scene, record)

    # Strictly verify zero reuse of devtrain / devval (45 selection points) / test
    allowed_unused = set(unused_tiles(scene.plan, record))
    dev_roles = {r["id"]: r["role"] for r in record["roles"]}
    obs_tiles = {t["tile_id"]: t["file"] for t in obs["tiles"]}
    if set(obs_tiles) != allowed_unused:
        raise ValueError("Held-aside observations must match exact unused validation tiles")
    if any(dev_roles[tid] != "unused" for tid in obs_tiles):
        raise ValueError("Forbidden tile role detected in held-aside observations")

    plan_roles = {b["tile_id"]: b["role"] for b in role_plan["blocks"]}
    if set(plan_roles) != allowed_unused or set(plan_roles.values()) != {"calibration", "confirmation"}:
        raise ValueError("Role plan must partition exact unused tiles into calibration and confirmation")

    load_held_aside_tiles(scene, obs_tiles)

    # Load physical GT strictly inside unused tile boxes only (never reading devval/devtrain/test labels)
    gt_var = DATASETS[scene.dataset][1] + "_gt"
    gt_full = loadmat(gt_mat_path, variable_names=[gt_var])[gt_var]
    if list(gt_full.shape) != scene.plan["shape"]:
        raise ValueError("GT shape differs from spatial plan")

    blocks_all = sorted(role_plan["blocks"], key=lambda b: b["tile_id"])
    raw_requests = build_requests(scene, blocks_all, scale)

    # Run full (3 heads) and light once on all 25 unused tiles (zero optimizer updates)
    tile_rows = []
    runtime_requests = []
    with torch.inference_mode():
        for block, req in zip(blocks_all, raw_requests, strict=True):
            tid = block["tile_id"]
            if dev_roles[tid] != "unused":
                raise ValueError("Attempted to score non-unused tile")
            tile = scene.plan["tiles"][tid]
            y_tile = np.asarray(gt_full[tile_slice(tile)], dtype=np.int64).ravel()
            lp = published_light.model(req["dataset"], req["x"], wavelengths=req["wavelengths"]).detach().cpu().numpy()
            f_out = full(req["dataset"], req["x"], wavelengths=req["wavelengths"], superpixel_scale=req["scale"])[:3]
            fp = {h: t.detach().cpu().numpy() for h, t in zip(HEADS, f_out, strict=True)}
            scores = {crit: gate_score(torch.from_numpy(lp), crit) for crit in CRITERIA}
            tile_rows.append(dict(
                id=block["id"], tile_id=tid, role=block["role"], box=tile["box"],
                labels=y_tile, light=lp, full=fp, scores=scores,
            ))
            runtime_requests.append(Request(
                key=block["id"], scene=scene.dataset, observation=digest(block["id"]),
                parent=digest(tile["box"]), band="original_full",
                x=req["x"], waves=req["wavelengths"], widths=None, meta=None,
                scale=scale, coverage=1.0, known=True,
            ))

    cal_rows = [r for r in tile_rows if r["role"] == "calibration"]
    conf_rows = [r for r in tile_rows if r["role"] == "confirmation"]
    conf_requests = [r for r, tr in zip(runtime_requests, tile_rows, strict=True) if tr["role"] == "confirmation"]
    conf_raw_requests = [r for r, tr in zip(raw_requests, tile_rows, strict=True) if tr["role"] == "confirmation"]

    # 1. Calibrate on 12 calibration tiles only (zero confirmation label access during calibration)
    calibrations = {
        crit: calibrate_on_tiles(cal_rows, scene.classes, crit, grid)
        for crit, grid in CRITERIA.items()
    }

    # 2. Evaluate full accuracy-cost curves on:
    #    (a) 13 independent confirmation tiles (primary custody confirmation split)
    #    (b) all 25 unused physical tiles (full 8-class physical audit)
    splits = {
        "confirmation_13tiles": (conf_rows, conf_requests, conf_raw_requests),
        "unused_all_25tiles": (tile_rows, runtime_requests, raw_requests),
    }
    curve_rows = []
    class_rows = []
    split_results = {}

    for split_name, (rows_split, reqs_split, raw_split) in splits.items():
        points_out = {}
        # Static endpoints
        for name, fkeys in (("full", []), ("light", [r["id"] for r in rows_split])):
            points_out[name] = evaluate_routing(rows_split, fkeys, scene.classes)

        # Adaptive threshold sweeps across all 3 criteria + matched random controls
        for crit, grid in CRITERIA.items():
            for tau in grid:
                fkeys = [
                    r["id"] for r in rows_split
                    if ((r["scores"][crit] <= tau) if crit == "entropy" else (r["scores"][crit] >= tau))
                ]
                pid = f"adaptive_{crit}_{tau:g}"
                points_out[pid] = evaluate_routing(rows_split, fkeys, scene.classes)

        # Frozen calibrated operating point (margin is the Runtime native criterion)
        cal_margin = calibrations["margin"]
        if cal_margin["selected_kind"] == "adaptive":
            tau_frozen = cal_margin["selected_threshold"]
            frozen_fast = [r["id"] for r in rows_split if r["scores"]["margin"] >= tau_frozen]
        else:
            tau_frozen = None
            frozen_fast = []
        points_out["frozen_calibrated_margin"] = evaluate_routing(rows_split, frozen_fast, scene.classes)

        # Pick representative non-trivial margin operating points for real latency + matched_random comparison
        margin_by_k = {}
        for tau in CRITERIA["margin"]:
            fkeys = [r["id"] for r in rows_split if r["scores"]["margin"] >= tau]
            k = len(fkeys)
            if 0 < k < len(rows_split) and k not in margin_by_k:
                margin_by_k[k] = (tau, fkeys)

        arm_specs = {
            "full": dict(mode="full"),
            "light": dict(mode="light"),
        }
        if tau_frozen is not None:
            arm_specs["frozen_calibrated_margin"] = dict(mode="adaptive", threshold=tau_frozen)
            ref_routes = dict(routes=[dict(key=r["id"], route="light" if r["id"] in frozen_fast else "full")
                                      for r in rows_split])
            for seed in RANDOM_SEEDS:
                rf = matched_random(reqs_split, ref_routes, seed, 1.0)
                points_out[f"matched_random_frozen_s{seed}"] = evaluate_routing(rows_split, rf, scene.classes)
                if seed == 64:
                    arm_specs["matched_random_frozen_s64"] = dict(mode="random", fast_keys=rf)
            arm_specs["fixed_direct_frozen"] = dict(mode="direct", fast_keys=frozen_fast)

        sorted_ks = sorted(margin_by_k)
        if len(sorted_ks) > 4:
            pick_idx = sorted({0, len(sorted_ks) // 3, (2 * len(sorted_ks)) // 3, len(sorted_ks) - 1})
            selected_ks = [sorted_ks[i] for i in pick_idx]
        else:
            selected_ks = sorted_ks
        for k in selected_ks:
            tau, fkeys = margin_by_k[k]
            tag = f"adaptive_margin_{tau:g}"
            arm_specs[tag] = dict(mode="adaptive", threshold=tau)
            ref_routes = dict(routes=[dict(key=r["id"], route="light" if r["id"] in fkeys else "full")
                                      for r in rows_split])
            rf64 = matched_random(reqs_split, ref_routes, 64, 1.0)
            points_out[f"matched_random_k{k}_s64"] = evaluate_routing(rows_split, rf64, scene.classes)
            arm_specs[f"matched_random_k{k}_s64"] = dict(mode="random", fast_keys=rf64)
            arm_specs[f"fixed_direct_k{k}"] = dict(mode="direct", fast_keys=fkeys)
            points_out[f"fixed_direct_k{k}"] = evaluate_routing(rows_split, fkeys, scene.classes)

        timing_summary, _ = measure_runtime_arms(
            full, published_light, raw_split, arm_specs, warmups=warmups, repeats=repeats,
        )

        # Flatten into CSV tables
        for pid, ev in points_out.items():
            t = timing_summary.get(pid)
            rm = ev["routed_metrics"]
            th_f = ev["three_head_protection"]["fused"]
            th_g = ev["three_head_protection"]["graph"]
            th_c = ev["three_head_protection"]["cnn"]
            sm = ev["small_class_summary"]
            curve_rows.append(dict(
                split=split_name, point_id=pid,
                accepted_tiles=ev["accepted_tiles"], total_tiles=ev["total_tiles"],
                accepted_tile_fraction=ev["accepted_tile_fraction"],
                accepted_points=ev["accepted_points"], total_points=ev["total_points"],
                oa_pct=rm["oa"] * 100.0, aa_present_pct=rm["aa_present"] * 100.0,
                macro_f1_present_pct=rm["macro_f1_present"] * 100.0, kappa=rm["kappa"],
                nll=rm["nll"], ece=rm["ece"],
                delta_oa_vs_fused_pp=th_f["delta_oa"] * 100.0,
                delta_aa_vs_fused_pp=th_f["delta_aa_present"] * 100.0,
                worst_recall_delta_vs_fused_pp=th_f["worst_present_class_recall_delta"] * 100.0,
                delta_oa_vs_graph_pp=th_g["delta_oa"] * 100.0,
                delta_oa_vs_cnn_pp=th_c["delta_oa"] * 100.0,
                wrong_exit_points=ev["wrong_exit_points"],
                wrong_exit_rate_given_accepted_pct=(ev["wrong_exit_rate_given_accepted"] * 100.0
                                                    if ev["wrong_exit_rate_given_accepted"] is not None else None),
                full_correct_wrong_exit=ev["full_correct_wrong_exit"],
                small_class_support=sm["support"],
                small_class_accepted=sm["accepted_points"],
                small_class_wrong_exit=sm["wrong_exit_points"],
                small_class_wrong_exit_rate_given_accepted_pct=(
                    sm["wrong_exit_rate_given_accepted"] * 100.0
                    if sm["wrong_exit_rate_given_accepted"] is not None else None
                ),
                small_class_full_correct_wrong_exit=sm["full_correct_wrong_exit"],
                small_class_worst_recall_delta_pp=sm["worst_small_class_recall_delta_vs_fused"] * 100.0,
                fallback_corrected=ev["fallback_corrected"],
                fallback_fast_errors=ev["fallback_fast_errors"],
                p50_ms=(t["p50_ms"] if t else None),
                p95_ms=(t["p95_ms"] if t else None),
                graph_p50_ms=(t["graph_p50_ms"] if t else None),
                non_graph_p50_ms=(t["non_graph_p50_ms"] if t else None),
                light_calls=(t["counts"]["light_calls"] if t else None),
                full_calls=(t["counts"]["full_calls"] if t else None),
                graph_builds=(t["counts"]["graph_builds"] if t else None),
                graph_skips=(t["graph_skips"] if t else None),
                gate_calls=(t["counts"]["gate_calls"] if t else None),
                blocks_per_second=(t["blocks_per_second"] if t else None),
                peak_rss_mib=(t["peak_rss_mib"] if t else None),
            ))
            for cr in ev["per_class"]:
                if cr["support"] > 0:
                    class_rows.append(dict(split=split_name, point_id=pid, **cr))

        split_results[split_name] = dict(
            tiles=len(rows_split),
            labeled_points=points_out["full"]["total_points"],
            present_classes=points_out["full"]["routed_metrics"]["present_classes"],
            absent_classes=points_out["full"]["routed_metrics"]["absent_classes"],
            small_classes=points_out["full"]["small_classes"],
            full_three_heads=points_out["full"]["three_head_protection"],
            timing_summary=timing_summary,
        )

    require_frozen_code(code)
    out_dir.mkdir(parents=True)
    write_csv(out_dir / "wp11_accuracy_cost_curve.csv", curve_rows)
    write_csv(out_dir / "wp11_per_class_wrong_exit.csv", class_rows)

    receipt = dict(
        schema="wp11_independent_physical_confirmation_v1",
        commit=code["commit"],
        scene=scene.dataset,
        devval_45_selection_points_reused=False,
        devtrain_labels_reused=False,
        test_labels_reused=False,
        optimizer_updates=0,
        spatial_buffer_gap=scene.plan["gap"],
        model_states=dict(full=state_hash(full), light=state_hash(published_light.model)),
        environment=confirmation_environment(),
        calibration_tiles=len(cal_rows),
        confirmation_tiles=len(conf_rows),
        unused_total_tiles=len(tile_rows),
        calibrations=calibrations,
        splits=split_results,
        tables={p.name: sha256_file(p) for p in sorted(out_dir.glob("*.csv"))},
    )
    write_json(out_dir / "wp11_independent_confirmation_report.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--release", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--observations", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--role-plan", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--gt-mat", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()

    code = code_snapshot()
    if sys.platform != "linux" or not __debug__ or code["dirty"] or code["commit"] != args.expected_commit:
        raise ValueError("Clean expected Linux checkout required")
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise ValueError("Controlled CPU single-thread confirmation requires CUDA hidden")

    receipt = run_evaluation(
        dict(path=args.release[0], sha256=args.release[1]),
        dict(path=args.observations[0], sha256=args.observations[1]),
        dict(path=args.role_plan[0], sha256=args.role_plan[1]),
        args.gt_mat,
        external_directory(args.out),
        code,
        warmups=args.warmups,
        repeats=args.repeats,
    )
    print(json.dumps(dict(
        schema=receipt["schema"],
        commit=receipt["commit"],
        devval_45_selection_points_reused=receipt["devval_45_selection_points_reused"],
        calibrations={k: dict(selected_kind=v["selected_kind"], selected_threshold=v["selected_threshold"],
                              accepted=v["selected_calibration_accepted_tiles"])
                      for k, v in receipt["calibrations"].items()},
        tables=receipt["tables"],
    ), indent=2))


if __name__ == "__main__":
    main()
