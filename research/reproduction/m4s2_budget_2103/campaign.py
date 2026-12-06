"""Run and independently audit the M4-S2 fixed-endpoint paired continuation 1803 -> 2103."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import torch

from joint_baseline import NAMES
from joint_supervision import SupervisionRuntime
from joint_supervision_study import EXPECTED, select_case
from joint_training import _atomic_torch_save, _tree_fingerprint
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
    load_committed,
    owned_lane,
    run_lane,
)
from research.reproduction.m4s2_continuation.checkpoint import (
    extension_schedule,
    make_extension,
)

START_EPOCHS = 600
TARGET_EPOCHS = 700
START_STEP = 1803
TARGET_STEP = 2103
PROTOCOL = "m4s2_step1803_vs_2103_fixed_endpoint_v1"
R1_RUN = ARCHIVE_BASE / "m4s2-budget-real-20261204-r1"
R1_COMMITTED_SHAS = {
    "64": "c6bda65f226639cea4749d0bc9b9774413920deb87273ff3692c361ef7130d9a",
    "512": "96faf957c563f6453ed60e568d682f435b3efd787d14801e779c7a20be46a3fe",
    "2048": "1971c99016bb1f2249a62919fa28acfd8680503c1f086a283c2ad759a01dca18",
}
R1_ENDPOINTS_SHA = "a408c449816553f081f84216eb8c69b685e1e05354ae0092392198921721eb0a"
HONGHU_CLASS_NAMES = {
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
    13: "Small brassica chinensis",
    14: "Lactuca sativa",
    15: "Celtuce",
    16: "Film covered lettuce",
    17: "Romaine lettuce",
    18: "Carrot",
    19: "White radish",
    20: "Garlic sprout",
    21: "Broad bean",
    22: "Tree",
}


def compute_nll(item, phase, probs):
    truth = item[phase + "_samples_gt"].reshape(-1).long()
    truth = truth[truth > 0] - 1
    need(probs.shape[0] == len(truth), "NLL probability count mismatch")
    idx = torch.arange(len(truth), device=probs.device)
    p_true = probs[idx, truth.to(probs.device)].clamp_min(1e-12)
    return float(-torch.log(p_true).mean().item())


def class_prf_from_confusion(cm):
    """Return per-class support, tp, pred_count, recall_pct, precision_pct, f1_pct."""
    c = len(cm)
    rows = []
    for k in range(c):
        tp = int(cm[k][k])
        sup = int(sum(cm[k]))
        pred = int(sum(cm[i][k] for i in range(c)))
        rec = 100.0 * tp / sup if sup else 0.0
        prec = 100.0 * tp / pred if pred else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append(
            dict(
                class_id=k + 1,
                support=sup,
                tp=tp,
                pred_count=pred,
                recall_pct=rec,
                precision_pct=prec,
                f1_pct=f1,
            )
        )
    return rows


def paired_decision(rows, counts, arms=("step1803", "step2103")):
    """Paired fused development comparison between two fixed endpoints using #550 gates."""
    need([row["seed"] for row in rows] == list(SEEDS), "three original seeds")
    per_scene = {}
    gate = {}
    for n in NAMES:
        for k in ("oa", "aa", "recall"):
            need(all(k in row[arm][n] for row in rows for arm in arms), "missing fixed endpoint metric")
        val = [{a: row[a][n] for a in arms} for row in rows]
        need(all(len(v[a]["recall"]) == len(counts[n]) for v in val for a in arms), "changed class columns")
        oa = [v[arms[1]]["oa"] - v[arms[0]]["oa"] for v in val]
        aa = [v[arms[1]]["aa"] - v[arms[0]]["aa"] for v in val]
        nll = [v[arms[1]]["nll"] - v[arms[0]]["nll"] for v in val] if all("nll" in v[a] for v in val for a in arms) else None
        recall = [[b - a for a, b in zip(v[arms[0]]["recall"], v[arms[1]]["recall"], strict=True)] for v in val]
        per_scene[n] = dict(oa=oa, aa=aa, recall=recall, **({"nll": nll} if nll is not None else {}))
        gate[n + "/aa"] = mean(aa) >= -0.5 - 1e-12
        if n == "whu-honghu":
            gate[n + "/oa"] = mean(oa) >= -0.5 - 1e-12
        for k, c in enumerate(counts[n]):
            if c <= 25:
                gate[f"{n}/class-{k + 1}"] = mean(r[k] for r in recall) >= -2.0 - 1e-12
    macro = {a: [mean(row[a][n]["oa"] for n in NAMES) for row in rows] for a in arms}
    delta = [b - a for a, b in zip(*macro.values(), strict=True)]
    gate.update(positive_mean=mean(delta) > 0, positive_seeds=sum(d > 0 for d in delta) >= 2)
    return dict(
        arms=list(arms),
        seed_macro_oa=macro,
        paired_delta_pp=delta,
        mean_delta_pp=mean(delta),
        sample_sd_pp=stdev(delta),
        per_scene_deltas_pp=per_scene,
        gates=gate,
        admitted=all(gate.values()),
    )


def lane_identity(code, seed, source_1803_sha, environment):
    return dict(
        protocol=PROTOCOL,
        code=code["commit"],
        launch=LAUNCH,
        prepared=PREPARED,
        seed=seed,
        phase="extend_2103",
        source_1803_sha256=source_1803_sha,
        r1_endpoints_sha256=R1_ENDPOINTS_SHA,
        environment=environment,
    )


def read_r1_source(launch, seed, r1_run=R1_RUN):
    """Strictly read-only loader for the pinned step-1803 committed packet."""
    check_file(r1_run / "export" / "fixed-endpoints.json", R1_ENDPOINTS_SHA)
    src_path = r1_run / "extend" / str(seed) / PACKET
    expected_sha = R1_COMMITTED_SHAS[str(seed)]
    check_file(src_path, expected_sha)
    case = select_case(launch, launch["code"], EXPECTED, "x_residual", "primary_only", seed)
    old_500 = case["settings"]
    settings_1803 = make_extension(old_500, START_EPOCHS)
    settings_2103 = make_extension(old_500, TARGET_EPOCHS)
    _, tail, validation = extension_schedule(settings_1803, settings_2103)
    need(len(tail) == 300 and validation == list(range(1833, 2104, 30)), "registered 1803->2103 extension schedule")
    raw_pkt = weights(src_path)
    lane_1803 = raw_pkt["identity"]
    packet_1803 = load_committed(r1_run / "extend" / str(seed), lane_1803, settings_1803)
    need(
        packet_1803["cursor"] == START_STEP
        and packet_1803["endpoint"] is not None
        and packet_1803["endpoint"]["step"] == START_STEP,
        "source r1 packet must be completed at step 1803",
    )
    return case, old_500, settings_1803, settings_2103, packet_1803, expected_sha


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
    from joint_calibrated_selection import observations

    verify_calibration_binding(model, observations(items), context=CONTEXT, source_checkpoint_sha256=raw_sha)
    return rt, model, raw_sha


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def verify_all_r1_untouched(r1_run=R1_RUN):
    check_file(r1_run / "export" / "fixed-endpoints.json", R1_ENDPOINTS_SHA)
    for seed in SEEDS:
        check_file(r1_run / "extend" / str(seed) / PACKET, R1_COMMITTED_SHAS[str(seed)])


def evaluate_all(root, code, launch, items, env, device, r1_run=R1_RUN):
    verify_all_r1_untouched(r1_run)
    r1_endpoints = read(r1_run / "export" / "fixed-endpoints.json")
    r1_by_seed = {int(r["seed"]): r for r in r1_endpoints["rows"]}
    moved = {n: {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in i.items()} for n, i in items.items()}

    private = root / "private-eval"
    private.mkdir(mode=0o700, exist_ok=True)
    export = root / "export"
    export.mkdir(mode=0o700, exist_ok=True)

    rows = []
    scene_csv_rows = []
    class_csv_rows = []
    traj_csv_rows = []
    c17_18_flow_rows = []
    scheduler_audit = {}
    slopes_by_seed = {}

    for seed in SEEDS:
        _, old_500, _, settings_2103, pkt_1803, src_1803_sha = read_r1_source(launch, seed, r1_run)
        folder = root / "extend" / str(seed)
        with owned_lane(folder, create=False):
            pkt_path = folder / PACKET
            trained_sha = hash_file(pkt_path)
            train_env = weights(pkt_path)["identity"]["environment"]
            pkt_2103 = load_committed(
                folder,
                lane_identity(code, seed, src_1803_sha, train_env),
                settings_2103,
            )

        need(pkt_2103["cursor"] == TARGET_STEP and pkt_2103["endpoint"]["step"] == TARGET_STEP, "fixed 2103 endpoint required")
        need(pkt_2103["trace"][:START_STEP] == pkt_1803["trace"], "trace prefix 0..1803 changed")
        need(pkt_2103["history"][:61] == pkt_1803["history"], "history prefix 0..1803 changed")

        # Verify raw archive matches trained step-2103 model weights
        raw_2103 = pkt_2103["endpoint"]["raw_archive"].numpy().tobytes()
        need(
            _tree_fingerprint(torch.load(BytesIO(raw_2103), weights_only=True, map_location="cpu"))
            == _tree_fingerprint(pkt_2103["model"]),
            "step-2103 raw archive differs from trained model",
        )

        # Independent NUM-2 evaluation of fixed step 1803 (re-scored) and fixed step 2103 (double forward!)
        rt18, model18, raw18_sha = _rehydrate_calibrated(pkt_1803["endpoint"], old_500, items, device)
        t0 = perf_counter()
        _, probs_1803 = rt18.validation_snapshot(model18, moved)
        eval18_sec = perf_counter() - t0
        del model18
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Verify step 1803 re-scoring has 0 flips vs archived r1 step-1803 probabilities
        base_stability = saved_comparison(items, pkt_1803["endpoint"]["training_probabilities"], probs_1803)
        need(
            all(base_stability[n][r]["decision_changes"] == 0 for n in NAMES for r in ("train", "val")),
            f"seed {seed} step-1803 NUM-2 rehydration changed decisions",
        )

        rt21, model21, raw21_sha = _rehydrate_calibrated(pkt_2103["endpoint"], old_500, items, device)
        t0 = perf_counter()
        _, probs_2103_a = rt21.validation_snapshot(model21, moved)
        _, probs_2103_b = rt21.validation_snapshot(model21, moved)
        eval21_sec = perf_counter() - t0
        del model21
        if device.type == "cuda":
            torch.cuda.empty_cache()

        repeat_stability = saved_comparison(items, probs_2103_a, probs_2103_b)
        train_eval_stability = saved_comparison(items, pkt_2103["endpoint"]["training_probabilities"], probs_2103_a)
        need(
            all(repeat_stability[n][r]["decision_changes"] == 0 for n in NAMES for r in ("train", "val")),
            f"seed {seed} step-2103 repeat NUM-2 changed decisions",
        )
        need(
            all(train_eval_stability[n][r]["decision_changes"] == 0 for n in NAMES for r in ("train", "val")),
            f"seed {seed} step-2103 train-vs-NUM2 changed decisions",
        )

        # Build endpoint metrics for step1803 & step2103 (train & val, including NLL and per-class PRF)
        endpoint_rows = {}
        for arm, probs in (("step1803", probs_1803), ("step2103", probs_2103_a)):
            endpoint_rows[arm] = {}
            for n in NAMES:
                endpoint_rows[arm][n] = {}
                for role in ("train", "val"):
                    p_t = probs[n][role]["fused"]
                    cm_t = confusion(items[n], role, p_t)
                    m = metrics(cm_t)
                    m["nll"] = compute_nll(items[n], role, p_t)
                    m["prf"] = class_prf_from_confusion(m["confusion"])
                    endpoint_rows[arm][n][role] = m
                    if role == "val":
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
                        for pr in m["prf"]:
                            class_csv_rows.append(
                                dict(
                                    seed=seed,
                                    scene=n,
                                    arm=arm,
                                    class_id=pr["class_id"],
                                    class_name=HONGHU_CLASS_NAMES[pr["class_id"]] if n == "whu-honghu" else f"class_{pr['class_id']}",
                                    support=pr["support"],
                                    tp=pr["tp"],
                                    pred_count=pr["pred_count"],
                                    recall_pct=pr["recall_pct"],
                                    precision_pct=pr["precision_pct"],
                                    f1_pct=pr["f1_pct"],
                                )
                            )

        # Cross-check step 1803 confusion matrices against r1 fixed-endpoints.json (exact match!)
        for n in NAMES:
            need(
                endpoint_rows["step1803"][n]["val"]["confusion"] == r1_by_seed[seed]["step1803"][n]["val"]["confusion"],
                f"seed {seed} {n} step-1803 confusion matrix mismatch vs r1",
            )

        # Exact confusion flow for HongHu classes 17 & 18 (1803 vs 2103)
        cm18_hh = endpoint_rows["step1803"]["whu-honghu"]["val"]["confusion"]
        cm21_hh = endpoint_rows["step2103"]["whu-honghu"]["val"]["confusion"]
        for cid in (17, 18, 7, 15, 21):
            c0 = cid - 1
            out18 = {f"{HONGHU_CLASS_NAMES[j + 1]}(c{j + 1})": int(cm18_hh[c0][j]) for j in range(22) if cm18_hh[c0][j] > 0}
            out21 = {f"{HONGHU_CLASS_NAMES[j + 1]}(c{j + 1})": int(cm21_hh[c0][j]) for j in range(22) if cm21_hh[c0][j] > 0}
            fp18 = {f"{HONGHU_CLASS_NAMES[i + 1]}(c{i + 1})": int(cm18_hh[i][c0]) for i in range(22) if i != c0 and cm18_hh[i][c0] > 0}
            fp21 = {f"{HONGHU_CLASS_NAMES[i + 1]}(c{i + 1})": int(cm21_hh[i][c0]) for i in range(22) if i != c0 and cm21_hh[i][c0] > 0}
            p18 = endpoint_rows["step1803"]["whu-honghu"]["val"]["prf"][c0]
            p21 = endpoint_rows["step2103"]["whu-honghu"]["val"]["prf"][c0]
            c17_18_flow_rows.append(
                dict(
                    seed=seed,
                    class_id=cid,
                    class_name=HONGHU_CLASS_NAMES[cid],
                    support=p18["support"],
                    tp_1803=p18["tp"],
                    tp_2103=p21["tp"],
                    delta_tp=p21["tp"] - p18["tp"],
                    recall_1803_pct=p18["recall_pct"],
                    recall_2103_pct=p21["recall_pct"],
                    delta_recall_pp=p21["recall_pct"] - p18["recall_pct"],
                    precision_1803_pct=p18["precision_pct"],
                    precision_2103_pct=p21["precision_pct"],
                    f1_1803_pct=p18["f1_pct"],
                    f1_2103_pct=p21["f1_pct"],
                    delta_f1_pp=p21["f1_pct"] - p18["f1_pct"],
                    outgoing_1803=json.dumps(out18, ensure_ascii=False),
                    outgoing_2103=json.dumps(out21, ensure_ascii=False),
                    incoming_fp_1803=json.dumps(fp18, ensure_ascii=False),
                    incoming_fp_2103=json.dumps(fp21, ensure_ascii=False),
                )
            )

        # Scheduler & LR decay audit across 1..2103
        trace = pkt_2103["trace"]
        history = pkt_2103["history"]
        lr_events = []
        prev_lr = None
        for r in trace:
            cur = tuple(r["learning_rates"])
            if prev_lr is not None and cur != prev_lr:
                lr_events.append(dict(step=r["step"], epoch=r["epoch"], from_lr=list(prev_lr), to_lr=list(cur)))
            prev_lr = cur

        step_map = {}
        for h in history:
            st = int(h["step"])
            lr_pair = trace[st - 1]["learning_rates"]
            m_p = h["metrics"]["paviaU"]["val"]["fused"]
            m_x = h["metrics"]["xuzhou"]["val"]["fused"]
            m_h = h["metrics"]["whu-honghu"]["val"]["fused"]
            trow = dict(
                seed=seed,
                step=st,
                epoch=int(h["epoch"]),
                macro_oa_pct=100.0 * float(h["macro_oa"]),
                val_loss=float(h["val_loss"]),
                paviaU_oa_pct=100.0 * float(m_p["oa"]),
                paviaU_aa_pct=100.0 * float(m_p["aa"]),
                paviaU_nll=float(m_p.get("nll", m_p.get("loss", float("nan")))),
                xuzhou_oa_pct=100.0 * float(m_x["oa"]),
                xuzhou_aa_pct=100.0 * float(m_x["aa"]),
                xuzhou_nll=float(m_x.get("nll", m_x.get("loss", float("nan")))),
                honghu_oa_pct=100.0 * float(m_h["oa"]),
                honghu_aa_pct=100.0 * float(m_h["aa"]),
                honghu_nll=float(m_h.get("nll", m_h.get("loss", float("nan")))),
                backbone_lr=float(lr_pair[0]),
                head_lr=float(lr_pair[1]),
            )
            step_map[st] = trow
            if st >= 1503:
                traj_csv_rows.append(trow)

        windows = [(1503, 1803), (1803, 2103), (1803, 1953), (1953, 2103), (2013, 2103), (2043, 2103)]
        s_win = {}
        for a, b in windows:
            ra, rb = step_map[a], step_map[b]
            span = b - a
            s_win[f"{a}->{b}"] = dict(
                steps=span,
                delta_macro_oa_pp=rb["macro_oa_pct"] - ra["macro_oa_pct"],
                slope_macro_oa_pp_per_100steps=100.0 * (rb["macro_oa_pct"] - ra["macro_oa_pct"]) / span,
                delta_honghu_oa_pp=rb["honghu_oa_pct"] - ra["honghu_oa_pct"],
                slope_honghu_oa_pp_per_100steps=100.0 * (rb["honghu_oa_pct"] - ra["honghu_oa_pct"]) / span,
                delta_honghu_aa_pp=rb["honghu_aa_pct"] - ra["honghu_aa_pct"],
                delta_val_loss=rb["val_loss"] - ra["val_loss"],
                slope_val_loss_per_100steps=100.0 * (rb["val_loss"] - ra["val_loss"]) / span,
                delta_honghu_nll=rb["honghu_nll"] - ra["honghu_nll"],
            )
        slopes_by_seed[str(seed)] = s_win

        best_oa = max(step_map.values(), key=lambda x: x["macro_oa_pct"])
        best_loss = min(step_map.values(), key=lambda x: x["val_loss"])
        sched21 = pkt_2103["scheduler"]
        scheduler_audit[str(seed)] = dict(
            lr_decay_events=lr_events,
            lr_decayed_in_1803_to_2103=any(e["step"] > START_STEP for e in lr_events),
            lr_at_1804=trace[START_STEP]["learning_rates"],
            lr_at_2103=trace[-1]["learning_rates"],
            sched_2103={
                k: (float(v) if isinstance(v, (int, float)) else v)
                for k, v in sched21.items()
                if k in ("best", "num_bad_epochs", "patience", "factor", "threshold", "last_epoch", "_last_lr")
            },
            best_macro_oa_step=best_oa["step"],
            best_macro_oa_pct=best_oa["macro_oa_pct"],
            best_val_loss_step=best_loss["step"],
            best_val_loss=best_loss["val_loss"],
        )

        # Save private per-point decision packet
        private_path = private / f"{seed}.pt"
        decisions = dict(
            seed=seed,
            step1803=probs_1803,
            step2103_pass1=probs_2103_a,
            step2103_pass2=probs_2103_b,
        )
        _atomic_torch_save(decisions, private_path)

        rows.append(
            dict(
                seed=seed,
                step1803=endpoint_rows["step1803"],
                step2103=endpoint_rows["step2103"],
                source_1803_sha256=src_1803_sha,
                committed_2103_sha256=trained_sha,
                raw_1803_sha256=raw18_sha,
                raw_2103_sha256=raw21_sha,
                decision_packet_sha256=hash_file(private_path),
                base_1803_stability=base_stability,
                repeat_2103_stability=repeat_stability,
                train_vs_num2_2103_stability=train_eval_stability,
                eval_1803_seconds=eval18_sec,
                eval_2103_double_seconds=eval21_sec,
                train_seconds=float(pkt_2103["train_seconds"]),
                validation_seconds=float(pkt_2103["validation_seconds"]),
                invocations=int(pkt_2103["invocations"]),
                task_counts_1804_2103=dict(Counter(r["dataset"] for r in trace[START_STEP:])),
            )
        )

    fused_val = [dict(seed=r["seed"], **{a: {n: r[a][n]["val"] for n in NAMES} for a in ("step1803", "step2103")}) for r in rows]
    decision = paired_decision(fused_val, launch["train_class_counts"], arms=("step1803", "step2103"))

    # Per-class means CSV across all 3 seeds (recall, precision, F1 deltas)
    class_means = []
    for n in NAMES:
        c_num = len(launch["train_class_counts"][n])
        for cid in range(1, c_num + 1):
            c0 = cid - 1
            r18 = [r["step1803"][n]["val"]["prf"][c0]["recall_pct"] for r in rows]
            r21 = [r["step2103"][n]["val"]["prf"][c0]["recall_pct"] for r in rows]
            p18 = [r["step1803"][n]["val"]["prf"][c0]["precision_pct"] for r in rows]
            p21 = [r["step2103"][n]["val"]["prf"][c0]["precision_pct"] for r in rows]
            f18 = [r["step1803"][n]["val"]["prf"][c0]["f1_pct"] for r in rows]
            f21 = [r["step2103"][n]["val"]["prf"][c0]["f1_pct"] for r in rows]
            tp18 = [r["step1803"][n]["val"]["prf"][c0]["tp"] for r in rows]
            tp21 = [r["step2103"][n]["val"]["prf"][c0]["tp"] for r in rows]
            sup = rows[0]["step1803"][n]["val"]["prf"][c0]["support"]
            class_means.append(
                dict(
                    scene=n,
                    class_id=cid,
                    class_name=HONGHU_CLASS_NAMES[cid] if n == "whu-honghu" else f"class_{cid}",
                    train_n=int(launch["train_class_counts"][n][c0]),
                    val_n=sup,
                    tp_1803_64_512_2048="/".join(str(x) for x in tp18),
                    tp_2103_64_512_2048="/".join(str(x) for x in tp21),
                    net_delta_tp=sum(b - a for a, b in zip(tp18, tp21)),
                    recall_1803_mean=mean(r18),
                    recall_2103_mean=mean(r21),
                    delta_recall_mean_pp=mean(b - a for a, b in zip(r18, r21)),
                    precision_1803_mean=mean(p18),
                    precision_2103_mean=mean(p21),
                    delta_precision_mean_pp=mean(b - a for a, b in zip(p18, p21)),
                    f1_1803_mean=mean(f18),
                    f1_2103_mean=mean(f21),
                    delta_f1_mean_pp=mean(b - a for a, b in zip(f18, f21)),
                )
            )

    mean_slopes = {}
    for wkey in slopes_by_seed["64"]:
        vals = [slopes_by_seed[str(s)][wkey] for s in SEEDS]
        mean_slopes[wkey] = {k: mean(v[k] for v in vals) for k in vals[0]}

    scene_means = {}
    for n in NAMES:
        scene_means[n] = {}
        for mkey in ("oa", "aa", "nll"):
            s18 = [r["step1803"][n]["val"][mkey] for r in rows]
            s21 = [r["step2103"][n]["val"][mkey] for r in rows]
            d = [b - a for a, b in zip(s18, s21)]
            scene_means[n][mkey] = dict(
                step1803_mean=mean(s18),
                step1803_sd=stdev(s18),
                step2103_mean=mean(s21),
                step2103_sd=stdev(s21),
                delta_mean=mean(d),
                delta_sd=stdev(d),
            )

    full_result = dict(
        protocol=PROTOCOL,
        code=code["commit"],
        launch=LAUNCH,
        prepared=PREPARED,
        r1_endpoints_sha256=R1_ENDPOINTS_SHA,
        r1_committed_sha256s=R1_COMMITTED_SHAS,
        r1_inputs_untouched=True,
        new_committed_optimizer_updates=900,
        optimizer_steps_per_arm=[START_STEP, TARGET_STEP],
        inference_forwards_per_scene_per_arm=1,
        eval_environment={k: v for k, v in env.items() if k != "physical_uuid"},
        test_labels_read=0,
        query_labels_read=0,
        decision=decision,
        scene_means=scene_means,
        scheduler_audit=scheduler_audit,
        mean_window_slopes=mean_slopes,
        window_slopes_by_seed=slopes_by_seed,
        rows=rows,
    )

    summary = {k: v for k, v in full_result.items() if k != "rows"}
    summary["stability_audit"] = {
        str(r["seed"]): dict(
            base_1803_flips=sum(r["base_1803_stability"][n][p]["decision_changes"] for n in NAMES for p in ("train", "val")),
            repeat_2103_flips=sum(r["repeat_2103_stability"][n][p]["decision_changes"] for n in NAMES for p in ("train", "val")),
            repeat_2103_max_prob_diff=max(r["repeat_2103_stability"][n][p]["max_abs_probability"] for n in NAMES for p in ("train", "val")),
            train_vs_num2_2103_flips=sum(r["train_vs_num2_2103_stability"][n][p]["decision_changes"] for n in NAMES for p in ("train", "val")),
            train_vs_num2_2103_max_prob_diff=max(r["train_vs_num2_2103_stability"][n][p]["max_abs_probability"] for n in NAMES for p in ("train", "val")),
            source_1803_sha256=r["source_1803_sha256"],
            committed_2103_sha256=r["committed_2103_sha256"],
            train_seconds=r["train_seconds"],
            validation_seconds=r["validation_seconds"],
            invocations=r["invocations"],
        )
        for r in rows
    }

    write_json(export / "fixed-endpoints-2103.json", full_result)
    write_json(export / "summary.json", summary)
    write_csv(export / "scene-metrics.csv", scene_csv_rows)
    write_csv(export / "class-metrics.csv", class_csv_rows)
    write_csv(export / "class-means.csv", class_means)
    write_csv(export / "trajectory-1803-to-2103.csv", traj_csv_rows)
    write_csv(export / "c17-c18-flow.csv", c17_18_flow_rows)
    verify_all_r1_untouched(r1_run)
    print(f"summary_sha256={hash_file(export / 'summary.json')}", flush=True)
    print(f"fixed_endpoints_2103_sha256={hash_file(export / 'fixed-endpoints-2103.json')}", flush=True)
    print(
        json.dumps(
            dict(
                admitted=decision["admitted"],
                macro_1803_mean=mean(decision["seed_macro_oa"]["step1803"]),
                macro_2103_mean=mean(decision["seed_macro_oa"]["step2103"]),
                delta_mean_pp=decision["mean_delta_pp"],
                delta_sd_pp=decision["sample_sd_pp"],
                paired_delta_pp=decision["paired_delta_pp"],
            ),
            indent=2,
        ),
        flush=True,
    )


def command():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extend", "verify-reentry", "evaluate"))
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--r1-run", type=Path, default=R1_RUN)
    args = parser.parse_args()

    code = code_snapshot(ROOT)
    need(code["commit"] == args.expected_commit and not code["dirty"], "clean pinned commit required")
    launch = authenticate_source(code)
    items = development_items(PREPARED_RUN)
    need(not args.out.resolve().is_relative_to(ROOT), "keep outputs outside checkout")
    need(not args.out.resolve().is_relative_to(args.r1_run.resolve()), "never write inside r1 archive")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.action in ("extend", "verify-reentry"):
        need(args.seed is not None, "--seed required for extend / verify-reentry")
        env = original_environment(numerical_endpoint=False)
        _, _, _, settings_2103, pkt_1803, src_1803_sha = read_r1_source(launch, args.seed, args.r1_run)
        lane = lane_identity(code, args.seed, src_1803_sha, env)
        lane_dir = args.out / "extend" / str(args.seed)
        if args.action == "extend":
            (args.out / "extend").mkdir(mode=0o700, exist_ok=True)
            print(
                {
                    "seed": args.seed,
                    "start": START_STEP,
                    "target": TARGET_STEP,
                    "environment": {k: v for k, v in env.items() if k != "physical_uuid"},
                },
                flush=True,
            )
            used = run_lane(lane_dir, lane, settings_2103, items, pkt_1803, DEVICE, resume=args.resume)
            need(used == 300 if not args.resume else used >= 0, f"unexpected committed updates: {used}")
            verify_all_r1_untouched(args.r1_run)
            print(f"optimizer_updates_committed_this_call={used}", flush=True)
            print(f"committed_2103_sha256={hash_file(lane_dir / PACKET)}", flush=True)
        else:
            before_sha = hash_file(lane_dir / PACKET)
            train_env = weights(lane_dir / PACKET)["identity"]["environment"]
            lane_existing = lane_identity(code, args.seed, src_1803_sha, train_env)
            used = run_lane(lane_dir, lane_existing, settings_2103, items, pkt_1803, DEVICE, resume=True)
            after_sha = hash_file(lane_dir / PACKET)
            need(used == 0 and before_sha == after_sha, "completed re-entry must apply 0 updates and preserve bytes")
            verify_all_r1_untouched(args.r1_run)
            print(
                json.dumps(
                    dict(
                        seed=args.seed,
                        reentry_updates=used,
                        sha256_preserved=before_sha == after_sha,
                        committed_2103_sha256=after_sha,
                    )
                ),
                flush=True,
            )
    else:
        env = original_environment(numerical_endpoint=True)
        evaluate_all(args.out, code, launch, items, env, DEVICE, r1_run=args.r1_run)

    check_file(HISTORY_RUN / "launch.json", LAUNCH)
    check_file(PREPARED_RUN / "manifest.json", PREPARED)
    require_frozen_code(code)


if __name__ == "__main__":
    command()
