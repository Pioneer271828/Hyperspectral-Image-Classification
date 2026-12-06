"""Opt-in cosine tail LR annealing + tail SWA (2103 -> 2253) and validation-only model lock."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import torch

from joint_baseline import NAMES
from joint_calibrated_selection import observations, validation_candidate
from joint_supervision import SupervisionRuntime
from joint_supervision_study import EXPECTED, select_case
from joint_training import _atomic_torch_save, _restore_rng, _rng_state, _tree_fingerprint, schedule_for, validation_epochs
from model.bn_calibration import CONTEXT, verify_calibration_binding
from model.research_config import ResearchConfig
from research_runtime import code_snapshot, hash_file, require_frozen_code, write_json
from research.reproduction.m4s2_average.evaluate import (
    LAUNCH,
    PREPARED,
    SEEDS,
    check_file,
    confusion,
    development_items,
    metrics,
    need,
    read,
    weights,
)
from research.reproduction.m4s2_budget_2103.campaign import (
    HONGHU_CLASS_NAMES,
    class_prf_from_confusion,
    compute_nll,
    paired_decision,
    write_csv,
)
from research.reproduction.m4s2_budget_real.campaign import (
    ARCHIVE_BASE,
    DEVICE,
    HISTORY_RUN,
    PREPARED_RUN,
    authenticate_source,
    original_environment,
    saved_comparison,
)
from research.reproduction.m4s2_budget_real.runner import (
    PACKET,
    STATE_KEYS,
    check_trajectory,
    load_committed,
    owned_lane,
    publish,
    restore,
    score_at_validation,
)
from research.reproduction.m4s2_continuation.checkpoint import extension_schedule, make_extension

START_EPOCHS = 700
TARGET_EPOCHS = 750
START_STEP = 2103
TARGET_STEP = 2253
TAIL_STEPS = 150
SWA_STEPS = (2193, 2223, 2253)
LR_MIN_RATIO = 0.1
PROTOCOL = "paper1_q1_tail_cosine_swa_2103_to_2253_v1"

R2103_RUN = ARCHIVE_BASE / "m4s2-budget-2103-20261206"
R2103_COMMITTED_SHAS = {
    "64": "d858715c9ca77658ac163c4f651aeb39ae7e8f2ef711faf208220e729fdcb153",
    "512": "b1d79668858690afc40bcf6ff1fdc96aad35fd4119a81d98b739c8c87a9b113b",
    "2048": "eb388474e3cd17cc44956c37c7290393d818b26e8ec16c50852b23c57d3d0d94",
}
R2103_SUMMARY_SHA = "3684f0a108d44793db8325e606991ce30738f5c916b778e5d8da692e62c3259e"


def cosine_lr(base_lr, step_in_tail, total_tail_steps=TAIL_STEPS, min_ratio=LR_MIN_RATIO):
    """Smooth cosine annealing from base_lr (t=0) down to base_lr * min_ratio (t=total_tail_steps)."""
    need(0 <= step_in_tail <= total_tail_steps, "tail step out of bounds")
    lr_min = base_lr * min_ratio
    progress = step_in_tail / float(total_tail_steps)
    return lr_min + 0.5 * (base_lr - lr_min) * (1.0 + math.cos(math.pi * progress))


def average_raw_state_dicts(state_dicts):
    """Exact arithmetic average of floating tensors; preserve integer buffers from final checkpoint."""
    need(len(state_dicts) >= 2, "SWA requires at least two raw checkpoints")
    keys = list(state_dicts[0].keys())
    need(all(list(sd.keys()) == keys for sd in state_dicts), "SWA state_dict key mismatch")
    avg = {}
    for k in keys:
        t0 = state_dicts[0][k]
        if t0.is_floating_point():
            acc = sum(sd[k].detach().cpu().double() for sd in state_dicts) / float(len(state_dicts))
            avg[k] = acc.to(dtype=t0.dtype)
        else:
            avg[k] = state_dicts[-1][k].detach().cpu().clone()
    return avg


def select_validation_winner(step2103_macro, candidates):
    """Deterministically lock final winning single-model checkpoint strictly on development validation."""
    admitted = [c for c in candidates if c["admitted"]]
    if not admitted:
        return dict(
            locked_arm="step2103",
            reason="No 2253 candidate passed all 13 pre-registered development gates; retaining step2103.",
            locked_val_macro_oa=step2103_macro,
        )
    admitted.sort(key=lambda c: (-c["val_macro_oa"], c["val_loss_mean"]))
    best = admitted[0]
    return dict(
        locked_arm=best["arm"],
        reason=f"{best['arm']} passed all 13 pre-registered development gates with highest validation macroOA ({best['val_macro_oa']:.4f}% vs 2103 {step2103_macro:.4f}%).",
        locked_val_macro_oa=best["val_macro_oa"],
        locked_val_loss_mean=best["val_loss_mean"],
        delta_vs_2103_pp=best["delta_vs_2103_pp"],
    )


def verify_r2103_untouched(r2103_run=R2103_RUN):
    check_file(r2103_run / "export" / "summary.json", R2103_SUMMARY_SHA)
    for seed in SEEDS:
        check_file(r2103_run / "extend" / str(seed) / PACKET, R2103_COMMITTED_SHAS[str(seed)])


def lane_identity(code, seed, source_2103_sha, environment):
    return dict(
        protocol=PROTOCOL,
        code=code["commit"],
        launch=LAUNCH,
        prepared=PREPARED,
        seed=seed,
        phase="tail_anneal_2253",
        source_2103_sha256=source_2103_sha,
        lr_min_ratio=LR_MIN_RATIO,
        swa_steps=list(SWA_STEPS),
        environment=environment,
    )


def read_r2103_source(launch, seed, r2103_run=R2103_RUN):
    verify_r2103_untouched(r2103_run)
    src_path = r2103_run / "extend" / str(seed) / PACKET
    expected_sha = R2103_COMMITTED_SHAS[str(seed)]
    case = select_case(launch, launch["code"], EXPECTED, "x_residual", "primary_only", seed)
    old_500 = case["settings"]
    settings_2103 = make_extension(old_500, START_EPOCHS)
    settings_2253 = make_extension(old_500, TARGET_EPOCHS)
    _, tail, validation = extension_schedule(settings_2103, settings_2253)
    need(len(tail) == TAIL_STEPS and validation == list(range(2133, 2254, 30)), "registered 2103->2253 schedule")
    raw_pkt = weights(src_path)
    pkt_2103 = load_committed(r2103_run / "extend" / str(seed), raw_pkt["identity"], settings_2103)
    need(
        pkt_2103["cursor"] == START_STEP
        and pkt_2103["endpoint"] is not None
        and pkt_2103["endpoint"]["step"] == START_STEP,
        "source 2103 packet must be completed at step 2103",
    )
    return case, old_500, settings_2103, settings_2253, pkt_2103, expected_sha


def run_cosine_tail_lane(folder, lane, settings, items, initial, device, *, resume=False):
    """Run opt-in 150-step cosine LR annealing from step 2103 to 2253 and archive raw SWA snapshots."""
    runtime = SupervisionRuntime("x_residual", "primary_only")
    need(
        tuple(items) == NAMES and not any(k.startswith(("test_", "query_")) for item in items.values() for k in item),
        "strictly development train/val inputs only",
    )
    limit = settings["optimizer_steps"]
    need(initial["cursor"] == START_STEP and limit == TARGET_STEP, "expected 2103 -> 2253 tail window")
    swa_dir = folder / "swa_raw"

    with owned_lane(folder, create=not resume):
        if resume:
            packet = load_committed(folder, lane, settings)
        else:
            packet = dict(
                deepcopy(initial),
                identity=lane,
                endpoint=None,
                train_seconds=0.0,
                validation_seconds=0.0,
                invocations=0,
            )
            check_trajectory(packet, settings)
            publish(folder, packet)
        swa_dir.mkdir(mode=0o700, exist_ok=True)
        begin = packet["cursor"]
        if begin == limit:
            need(packet["endpoint"]["step"] == limit, "missing fixed 2253 endpoint")
            return 0
        schedule = check_trajectory(packet, settings)
        width = settings["steps_per_epoch"]
        epochs = set(validation_epochs(settings))
        moved = {n: {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in i.items()} for n, i in items.items()}
        config, model, optimizer, scheduler = restore(packet, settings, items, runtime, device)
        base_lrs = [float(config.training.lr), float(config.training.head_lr)]
        packet["invocations"] += 1

        for index in range(begin, limit):
            step, epoch, task = index + 1, index // width, schedule[index]
            t_tail = step - START_STEP  # 1..150
            # Apply opt-in cosine LR decay BEFORE optimizer step
            for g, b_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                g["lr"] = cosine_lr(b_lr, t_tail, TAIL_STEPS, LR_MIN_RATIO)

            started = perf_counter()
            row = runtime.train_step(model, optimizer, task, moved[task], config)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            packet["train_seconds"] += perf_counter() - started
            need(
                row["dataset"] == task
                and all(math.isfinite(v) for v in row["loss"].values())
                and all(math.isfinite(v) for v in row["gradient_norms"].values()),
                "invalid training trace",
            )
            packet["trace"].append(dict(row, step=step, epoch=epoch))

            if step % width == 0 and epoch in epochs:
                if step in SWA_STEPS:
                    raw_snap = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
                    _atomic_torch_save(raw_snap, swa_dir / f"raw-{step:06d}.pt")
                started = perf_counter()
                metric, endpoint = score_at_validation(model, runtime, moved, folder, step, step == limit)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                packet["validation_seconds"] += perf_counter() - started
                packet["history"].append(dict(metric, step=step, epoch=epoch))
                packet["endpoint"] = endpoint

            packet.update(
                cursor=step,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                rng=_rng_state(device),
            )
            if step == limit:
                need(packet["endpoint"] is not None and packet["endpoint"]["step"] == step, "missing 2253 endpoint")
            publish(folder, packet)
            if step % width == 0 and epoch in epochs:
                lrs = [round(g["lr"], 8) for g in optimizer.param_groups]
                print(
                    f"committed_step={step} lrs={lrs} macro_oa={100.0 * packet['history'][-1]['macro_oa']:.4f}% "
                    f"val_loss={packet['history'][-1]['val_loss']:.5f}",
                    flush=True,
                )

        # Build DomainBN-calibrated Tail SWA endpoint over SWA_STEPS (2193, 2223, 2253)
        raw_snaps = [weights(swa_dir / f"raw-{st:06d}.pt") for st in SWA_STEPS]
        swa_raw_sd = average_raw_state_dicts(raw_snaps)
        model.load_state_dict(swa_raw_sd, strict=True)
        model.eval()
        with TemporaryDirectory(prefix=".swa-cal-", dir=folder) as tmp:
            raw_path = Path(tmp) / "swa_raw.pt"
            cand, cal = validation_candidate(model, moved, raw_path)
            swa_metric, swa_probs = runtime.validation_snapshot(cand, moved)
            swa_endpoint = dict(
                step=TARGET_STEP,
                swa_steps=list(SWA_STEPS),
                calibration=cal,
                calibrated={n: t.detach().cpu().clone() for n, t in cand.state_dict().items()},
                raw_archive=torch.frombuffer(bytearray(raw_path.read_bytes()), dtype=torch.uint8),
                training_probabilities=swa_probs,
                val_metric=swa_metric,
            )
        _atomic_torch_save(swa_endpoint, folder / "swa_endpoint.pt")
        print(
            f"swa_calibrated steps={list(SWA_STEPS)} macro_oa={100.0 * swa_metric['macro_oa']:.4f}% "
            f"val_loss={swa_metric['val_loss']:.5f}",
            flush=True,
        )
    return limit - begin


def _rehydrate_calibrated(endpoint, old_settings, items, device):
    raw = endpoint["raw_archive"].numpy().tobytes()
    raw_sha = sha256(raw).hexdigest()
    need(raw_sha == endpoint["calibration"]["source_checkpoint_sha256"], "endpoint raw archive sha mismatch")
    rt = SupervisionRuntime("x_residual", "primary_only")
    config = ResearchConfig.from_dict(old_settings["config"])
    model = rt.build_model(config, {n: items[n]["class_num"] for n in NAMES}).to(device)
    model.load_state_dict(endpoint["calibrated"], strict=True)
    model.training_config = {"bn_calibration": endpoint["calibration"]}
    model.eval()
    verify_calibration_binding(model, observations(items), context=CONTEXT, source_checkpoint_sha256=raw_sha)
    return rt, model, raw_sha


def evaluate_val_and_lock(root, code, launch, items, env, device, r2103_run=R2103_RUN):
    verify_r2103_untouched(r2103_run)
    moved = {n: {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in i.items()} for n, i in items.items()}
    export = root / "export_val"
    export.mkdir(mode=0o700, exist_ok=True)

    arms = ("step2103", "step2253_cosine", "step2253_swa")
    rows = []
    scene_csv_rows = []
    traj_csv_rows = []
    c17_18_rows = []

    for seed in SEEDS:
        _, old_500, _, settings_2253, pkt_2103, src_2103_sha = read_r2103_source(launch, seed, r2103_run)
        folder = root / "anneal" / str(seed)
        with owned_lane(folder, create=False):
            pkt_path = folder / PACKET
            trained_sha = hash_file(pkt_path)
            train_env = weights(pkt_path)["identity"]["environment"]
            pkt_2253 = load_committed(folder, lane_identity(code, seed, src_2103_sha, train_env), settings_2253)
            swa_ep = weights(folder / "swa_endpoint.pt")
            swa_sha = hash_file(folder / "swa_endpoint.pt")

        need(pkt_2253["cursor"] == TARGET_STEP and pkt_2253["endpoint"]["step"] == TARGET_STEP, "fixed 2253 required")
        need(pkt_2253["trace"][:START_STEP] == pkt_2103["trace"], "trace prefix 0..2103 changed")
        need(pkt_2253["history"][:71] == pkt_2103["history"], "history prefix 0..2103 changed")

        # Trajectory 2103 -> 2253
        trace = pkt_2253["trace"]
        for h in pkt_2253["history"]:
            st = int(h["step"])
            if st >= START_STEP:
                lr_pair = trace[st - 1]["learning_rates"]
                m_p = h["metrics"]["paviaU"]["val"]["fused"]
                m_x = h["metrics"]["xuzhou"]["val"]["fused"]
                m_h = h["metrics"]["whu-honghu"]["val"]["fused"]
                traj_csv_rows.append(
                    dict(
                        seed=seed,
                        step=st,
                        epoch=int(h["epoch"]),
                        macro_oa_pct=100.0 * float(h["macro_oa"]),
                        val_loss=float(h["val_loss"]),
                        paviaU_oa_pct=100.0 * float(m_p["oa"]),
                        xuzhou_oa_pct=100.0 * float(m_x["oa"]),
                        honghu_oa_pct=100.0 * float(m_h["oa"]),
                        honghu_aa_pct=100.0 * float(m_h["aa"]),
                        honghu_nll=float(m_h.get("nll", m_h.get("loss", float("nan")))),
                        backbone_lr=float(lr_pair[0]),
                        head_lr=float(lr_pair[1]),
                    )
                )

        # NUM-2 double forward for all 3 arms
        arm_endpoints = {
            "step2103": pkt_2103["endpoint"],
            "step2253_cosine": pkt_2253["endpoint"],
            "step2253_swa": swa_ep,
        }
        arm_metrics = {}
        stability = {}
        raw_shas = {}
        for arm in arms:
            ep = arm_endpoints[arm]
            rt, model, rsha = _rehydrate_calibrated(ep, old_500, items, device)
            raw_shas[arm] = rsha
            _, probs_a = rt.validation_snapshot(model, moved)
            _, probs_b = rt.validation_snapshot(model, moved)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            rep = saved_comparison(items, probs_a, probs_b)
            trn = saved_comparison(items, ep["training_probabilities"], probs_a)
            rep_flips = sum(rep[n][p]["decision_changes"] for n in NAMES for p in ("train", "val"))
            trn_flips = sum(trn[n][p]["decision_changes"] for n in NAMES for p in ("train", "val"))
            need(rep_flips == 0 and trn_flips == 0, f"seed {seed} {arm} NUM-2 flips: {rep_flips}, {trn_flips}")
            stability[arm] = dict(
                repeat_flips=rep_flips,
                repeat_max_prob_diff=max(rep[n][p]["max_abs_probability"] for n in NAMES for p in ("train", "val")),
                train_vs_num2_flips=trn_flips,
                train_vs_num2_max_prob_diff=max(trn[n][p]["max_abs_probability"] for n in NAMES for p in ("train", "val")),
            )
            arm_metrics[arm] = {}
            for n in NAMES:
                p_val = probs_a[n]["val"]["fused"]
                cm = confusion(items[n], "val", p_val)
                m = metrics(cm)
                m["nll"] = compute_nll(items[n], "val", p_val)
                m["prf"] = class_prf_from_confusion(m["confusion"])
                arm_metrics[arm][n] = m
                scene_csv_rows.append(
                    dict(
                        seed=seed,
                        scene=n,
                        arm=arm,
                        validation_n=int(sum(m["support"])),
                        correct=int(sum(m["confusion"][k][k] for k in range(len(m["support"])))),
                        oa=m["oa"],
                        aa=m["aa"],
                        nll=m["nll"],
                    )
                )

        # Track focal HongHu classes (7, 15, 17, 18, 21) across 2103 / 2253_cosine / 2253_swa
        for cid in (7, 15, 17, 18, 21):
            c0 = cid - 1
            entry = dict(seed=seed, class_id=cid, class_name=HONGHU_CLASS_NAMES[cid])
            for arm in arms:
                pr = arm_metrics[arm]["whu-honghu"]["prf"][c0]
                entry[f"{arm}_tp"] = pr["tp"]
                entry[f"{arm}_recall"] = pr["recall_pct"]
                entry[f"{arm}_precision"] = pr["precision_pct"]
                entry[f"{arm}_f1"] = pr["f1_pct"]
            c17_18_rows.append(entry)

        rows.append(
            dict(
                seed=seed,
                step2103=arm_metrics["step2103"],
                step2253_cosine=arm_metrics["step2253_cosine"],
                step2253_swa=arm_metrics["step2253_swa"],
                stability=stability,
                raw_shas=raw_shas,
                source_2103_sha256=src_2103_sha,
                committed_2253_sha256=trained_sha,
                swa_endpoint_sha256=swa_sha,
                train_seconds=float(pkt_2253["train_seconds"]),
                validation_seconds=float(pkt_2253["validation_seconds"]),
            )
        )

    # Evaluate 13 pre-registered gates for BOTH 2253_cosine and 2253_swa vs step2103
    dec_cosine = paired_decision(rows, launch["train_class_counts"], arms=("step2103", "step2253_cosine"))
    dec_swa = paired_decision(rows, launch["train_class_counts"], arms=("step2103", "step2253_swa"))

    arm_summaries = {}
    for arm in arms:
        macros = [mean(r[arm][n]["oa"] for n in NAMES) for r in rows]
        vlosses = [mean(r[arm][n]["nll"] for n in NAMES) for r in rows]
        per_scene = {}
        for n in NAMES:
            per_scene[n] = {
                k: dict(
                    mean=mean(r[arm][n][k] for r in rows),
                    sd=stdev(r[arm][n][k] for r in rows),
                )
                for k in ("oa", "aa", "nll")
            }
        arm_summaries[arm] = dict(
            macro_oa_mean=mean(macros),
            macro_oa_sd=stdev(macros),
            macro_oa_by_seed={str(r["seed"]): m for r, m in zip(rows, macros)},
            val_loss_mean=mean(vlosses),
            val_loss_sd=stdev(vlosses),
            per_scene=per_scene,
        )

    candidates = [
        dict(
            arm="step2253_cosine",
            admitted=dec_cosine["admitted"],
            val_macro_oa=arm_summaries["step2253_cosine"]["macro_oa_mean"],
            val_loss_mean=arm_summaries["step2253_cosine"]["val_loss_mean"],
            delta_vs_2103_pp=dec_cosine["mean_delta_pp"],
        ),
        dict(
            arm="step2253_swa",
            admitted=dec_swa["admitted"],
            val_macro_oa=arm_summaries["step2253_swa"]["macro_oa_mean"],
            val_loss_mean=arm_summaries["step2253_swa"]["val_loss_mean"],
            delta_vs_2103_pp=dec_swa["mean_delta_pp"],
        ),
    ]
    lock = select_validation_winner(arm_summaries["step2103"]["macro_oa_mean"], candidates)
    lock["protocol"] = PROTOCOL
    lock["code"] = code["commit"]
    lock["test_labels_read"] = 0
    lock["query_labels_read"] = 0
    lock["checkpoints_by_seed"] = {}
    for r in rows:
        s = str(r["seed"])
        if lock["locked_arm"] == "step2103":
            lock["checkpoints_by_seed"][s] = dict(
                source="r2103",
                path=str(r2103_run / "extend" / s / PACKET),
                sha256=r["source_2103_sha256"],
                raw_sha256=r["raw_shas"]["step2103"],
            )
        elif lock["locked_arm"] == "step2253_cosine":
            lock["checkpoints_by_seed"][s] = dict(
                source="anneal_cosine",
                path=str(root / "anneal" / s / PACKET),
                sha256=r["committed_2253_sha256"],
                raw_sha256=r["raw_shas"]["step2253_cosine"],
            )
        else:
            lock["checkpoints_by_seed"][s] = dict(
                source="anneal_swa",
                path=str(root / "anneal" / s / "swa_endpoint.pt"),
                sha256=r["swa_endpoint_sha256"],
                raw_sha256=r["raw_shas"]["step2253_swa"],
            )

    summary = dict(
        protocol=PROTOCOL,
        code=code["commit"],
        launch=LAUNCH,
        prepared=PREPARED,
        r2103_summary_sha256=R2103_SUMMARY_SHA,
        r2103_committed_sha256s=R2103_COMMITTED_SHAS,
        r2103_inputs_untouched=True,
        new_committed_optimizer_updates=3 * TAIL_STEPS,
        anneal_schedule=dict(
            start_step=START_STEP,
            target_step=TARGET_STEP,
            tail_steps=TAIL_STEPS,
            lr_min_ratio=LR_MIN_RATIO,
            backbone_lr_range=[5e-5, 5e-6],
            head_lr_range=[5e-4, 5e-5],
            swa_steps=list(SWA_STEPS),
        ),
        eval_environment={k: v for k, v in env.items() if k != "physical_uuid"},
        test_labels_read=0,
        query_labels_read=0,
        arm_summaries=arm_summaries,
        decision_cosine_vs_2103=dec_cosine,
        decision_swa_vs_2103=dec_swa,
        locked_selection=lock,
        stability_audit={str(r["seed"]): r["stability"] for r in rows},
        focal_honghu_classes=c17_18_rows,
    )

    write_json(export / "tail_anneal_summary.json", summary)
    write_json(export / "locked_selection.json", lock)
    write_csv(export / "tail_anneal_scene_metrics.csv", scene_csv_rows)
    write_csv(export / "tail_anneal_trajectory.csv", traj_csv_rows)
    write_csv(export / "tail_anneal_focal_classes.csv", c17_18_rows)
    verify_r2103_untouched(r2103_run)
    print(f"tail_anneal_summary_sha256={hash_file(export / 'tail_anneal_summary.json')}", flush=True)
    print(f"locked_selection_sha256={hash_file(export / 'locked_selection.json')}", flush=True)
    print(
        json.dumps(
            dict(
                step2103_macro_oa=arm_summaries["step2103"]["macro_oa_mean"],
                step2253_cosine_macro_oa=arm_summaries["step2253_cosine"]["macro_oa_mean"],
                step2253_cosine_admitted=dec_cosine["admitted"],
                step2253_swa_macro_oa=arm_summaries["step2253_swa"]["macro_oa_mean"],
                step2253_swa_admitted=dec_swa["admitted"],
                locked_arm=lock["locked_arm"],
            ),
            indent=2,
        ),
        flush=True,
    )


def command():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("anneal", "verify-reentry", "evaluate-val"))
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--r2103-run", type=Path, default=R2103_RUN)
    args = parser.parse_args()

    code = code_snapshot(ROOT)
    need(code["commit"] == args.expected_commit and not code["dirty"], "clean pinned commit required")
    launch = authenticate_source(code)
    items = development_items(PREPARED_RUN)
    need(not args.out.resolve().is_relative_to(ROOT), "keep outputs outside checkout")
    need(not args.out.resolve().is_relative_to(args.r2103_run.resolve()), "never write inside 2103 archive")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.action in ("anneal", "verify-reentry"):
        need(args.seed is not None, "--seed required")
        env = original_environment(numerical_endpoint=False)
        _, _, _, settings_2253, pkt_2103, src_2103_sha = read_r2103_source(launch, args.seed, args.r2103_run)
        lane = lane_identity(code, args.seed, src_2103_sha, env)
        lane_dir = args.out / "anneal" / str(args.seed)
        if args.action == "anneal":
            (args.out / "anneal").mkdir(mode=0o700, exist_ok=True)
            print({"seed": args.seed, "start": START_STEP, "target": TARGET_STEP, "mode": "cosine_tail_plus_swa"}, flush=True)
            used = run_cosine_tail_lane(lane_dir, lane, settings_2253, items, pkt_2103, DEVICE, resume=args.resume)
            need(used == TAIL_STEPS if not args.resume else used >= 0, f"unexpected updates: {used}")
            verify_r2103_untouched(args.r2103_run)
            print(f"optimizer_updates_committed_this_call={used}", flush=True)
            print(f"committed_2253_sha256={hash_file(lane_dir / PACKET)}", flush=True)
        else:
            before_sha = hash_file(lane_dir / PACKET)
            train_env = weights(lane_dir / PACKET)["identity"]["environment"]
            lane_existing = lane_identity(code, args.seed, src_2103_sha, train_env)
            used = run_cosine_tail_lane(lane_dir, lane_existing, settings_2253, items, pkt_2103, DEVICE, resume=True)
            after_sha = hash_file(lane_dir / PACKET)
            need(used == 0 and before_sha == after_sha, "completed re-entry must apply 0 updates")
            verify_r2103_untouched(args.r2103_run)
            print(json.dumps(dict(seed=args.seed, reentry_updates=used, sha256_preserved=True)), flush=True)
    else:
        env = original_environment(numerical_endpoint=True)
        evaluate_val_and_lock(args.out, code, launch, items, env, DEVICE, r2103_run=args.r2103_run)

    check_file(HISTORY_RUN / "launch.json", LAUNCH)
    check_file(PREPARED_RUN / "manifest.json", PREPARED)
    require_frozen_code(code)


if __name__ == "__main__":
    command()
