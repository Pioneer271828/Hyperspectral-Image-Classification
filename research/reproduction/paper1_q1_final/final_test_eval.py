"""One-shot read-only locked test-set evaluation on the 1% random split (ZERO test-based selection)."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from joint_baseline import NAMES, forward
from joint_supervision import SupervisionRuntime
from joint_supervision_study import EXPECTED, select_case
from loadData.dataset_registry import inspect_dataset
from loadData.fixed_splits import label_hash
from model.checkpoint_io import load_model_checkpoint
from model.research_config import ResearchConfig
from research_runtime import code_snapshot, hash_file, require_frozen_code, write_json
from research.reproduction.m4s2_average.evaluate import (
    LAUNCH,
    PREPARED,
    SEEDS,
    check_file,
    development_items,
    need,
    read,
    weights,
)
from research.reproduction.m4s2_budget_2103.campaign import (
    HONGHU_CLASS_NAMES,
    class_prf_from_confusion,
    write_csv,
)
from research.reproduction.m4s2_budget_real.campaign import (
    DEVICE,
    HISTORY_RUN,
    PREPARED_RUN,
    authenticate_source,
    original_environment,
)
from research.reproduction.paper1_q1_final.spatial_benchmark import DEFAULT_DATA_ROOT, macro_f1_from_confusion
from research.reproduction.paper1_q1_final.tail_anneal import (
    R2103_COMMITTED_SHAS,
    R2103_RUN,
    verify_r2103_untouched,
)


def full_metrics_from_probs(probs, truth_0based, num_classes):
    """Compute exact OA, AA, Kappa, macro-F1, NLL, and per-class PRF from probabilities."""
    need(probs.shape == (len(truth_0based), num_classes), "probability shape mismatch")
    need(torch.isfinite(probs).all(), "nonfinite probabilities")
    preds = probs.argmax(dim=1).cpu().numpy()
    truth = truth_0based.cpu().numpy()
    cm = np.bincount(truth * num_classes + preds, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    total = int(cm.sum())
    support = cm.sum(axis=1)
    need((support > 0).all(), "zero-support test class")
    oa = 100.0 * float(np.trace(cm)) / total
    recalls = 100.0 * np.diag(cm) / support
    aa = float(np.mean(recalls))
    expected = float(np.dot(support.astype(np.float64), cm.sum(axis=0).astype(np.float64))) / float(total * total)
    kappa = 100.0 * (oa / 100.0 - expected) / (1.0 - expected) if expected < 1.0 else 100.0
    mf1 = macro_f1_from_confusion(cm)
    idx = torch.arange(len(truth_0based), device=probs.device)
    p_true = probs[idx, truth_0based.to(probs.device)].clamp_min(1e-12)
    nll = float(-torch.log(p_true).mean().item())
    return dict(
        n=total,
        correct=int(np.trace(cm)),
        oa=oa,
        aa=aa,
        kappa=kappa,
        macro_f1=mf1,
        nll=nll,
        prf=class_prf_from_confusion(cm.tolist()),
        confusion=cm.tolist(),
    )


def load_split_test_indices(data_root, prepared_dir):
    """Load and verify strict disjointness of train / val / test on the official 1% random split."""
    splits = {}
    for name in NAMES:
        rec, labels = inspect_dataset(data_root, name)
        split = read(prepared_dir / f"{name}-split.json")
        need(list(labels.shape) == split["shape"], f"{name} label shape mismatch")
        need(label_hash(labels) == split["label_hash"], f"{name} label hash mismatch")
        tr = np.asarray(split["indices"]["train"], dtype=np.int64)
        va = np.asarray(split["indices"]["val"], dtype=np.int64)
        te = np.asarray(split["indices"]["test"], dtype=np.int64)
        need(len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0, f"{name} split overlap")
        flat_gt = labels.reshape(-1).astype(np.int64)
        te_labels = flat_gt[te]
        va_labels = flat_gt[va]
        need((te_labels > 0).all() and (va_labels > 0).all(), f"{name} zero label in split")
        splits[name] = dict(
            class_count=int(rec["class_count"]),
            label_sha256=rec["label_sha256"],
            train_n=len(tr),
            val_n=len(va),
            test_n=len(te),
            val_idx=torch.as_tensor(va, dtype=torch.long),
            val_y=torch.as_tensor(va_labels - 1, dtype=torch.long),
            test_idx=torch.as_tensor(te, dtype=torch.long),
            test_y=torch.as_tensor(te_labels - 1, dtype=torch.long),
        )
    return splits


def load_calibrated_model_for_arm(arm_spec, seed, launch, items, device):
    kind = arm_spec["kind"]
    if kind == "history_case":
        case = select_case(launch, launch["code"], EXPECTED, arm_spec["mode"], arm_spec["supervision"], seed)
        folder = HISTORY_RUN / "cases" / case["name"]
        ckpt_path = folder / "primary.pt"
        model = load_model_checkpoint(ckpt_path, device)
        model.eval()
        return model, str(ckpt_path), hash_file(ckpt_path)
    if kind == "endpoint_packet":
        case = select_case(launch, launch["code"], EXPECTED, "x_residual", "primary_only", seed)
        cfg = ResearchConfig.from_dict(case["settings"]["config"])
        rt = SupervisionRuntime("x_residual", "primary_only")
        model = rt.build_model(cfg, {n: items[n]["class_num"] for n in NAMES}).to(device)
        ckpt_path = Path(arm_spec["paths"][str(seed)])
        pkt = weights(ckpt_path)
        ep = pkt["endpoint"] if "endpoint" in pkt else pkt
        model.load_state_dict(ep["calibrated"], strict=True)
        model.eval()
        return model, str(ckpt_path), hash_file(ckpt_path)
    raise ValueError(f"Unknown arm kind: {kind}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--lock-json", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--r2103-run", type=Path, default=R2103_RUN)
    args = parser.parse_args()

    code = code_snapshot(ROOT)
    need(code["commit"] == args.expected_commit and not code["dirty"], "clean expected commit required")
    need(args.lock_json.is_file(), "Stage 1 validation lock JSON must exist before test evaluation")
    lock = read(args.lock_json)
    need(lock.get("test_labels_read") == 0 and lock.get("query_labels_read") == 0, "lock must be validation-only")
    lock_sha = hash_file(args.lock_json)

    launch = authenticate_source(code)
    verify_r2103_untouched(args.r2103_run)
    env = original_environment(numerical_endpoint=True)
    items = development_items(PREPARED_RUN)
    splits = load_split_test_indices(args.data_root, PREPARED_RUN)
    moved = {n: {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in i.items()} for n, i in items.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    export = args.out / "export_test"
    export.mkdir(exist_ok=True)

    arms = [
        dict(name="baseline_none_legacy_1503", label="Baseline (none / 3-head, 1503)", kind="history_case", mode="none", supervision="legacy_three_heads"),
        dict(name="baseline_none_primary_1503", label="Baseline (none / primary-only, 1503)", kind="history_case", mode="none", supervision="primary_only"),
        dict(name="m4_x_residual_primary_1503", label="M4 Region-Residual (primary-only, 1503)", kind="history_case", mode="x_residual", supervision="primary_only"),
        dict(
            name="m4_x_residual_primary_2103",
            label="M4 Region-Residual (primary-only, 2103)",
            kind="endpoint_packet",
            paths={str(s): str(args.r2103_run / "extend" / str(s) / "committed.pt") for s in SEEDS},
        ),
    ]
    locked_arm_name = lock["locked_arm"]
    if locked_arm_name != "step2103":
        arms.append(
            dict(
                name=f"m4_x_residual_primary_locked_{locked_arm_name}",
                label=f"M4 Region-Residual Final Locked ({locked_arm_name})",
                kind="endpoint_packet",
                paths={str(s): lock["checkpoints_by_seed"][str(s)]["path"] for s in SEEDS},
            )
        )

    by_seed_rows = []
    per_class_raw = {}  # (arm_name, scene, class_id) -> list of prf dicts across seeds
    ckpt_ledger = {}

    t_start = perf_counter()
    for arm in arms:
        aname = arm["name"]
        ckpt_ledger[aname] = {}
        for seed in SEEDS:
            model, ckpt_path, ckpt_sha = load_calibrated_model_for_arm(arm, seed, launch, items, DEVICE)
            ckpt_ledger[aname][str(seed)] = dict(path=ckpt_path, sha256=ckpt_sha)
            with torch.no_grad():
                for scene in NAMES:
                    probs_all = forward(model, scene, moved[scene])[0]  # fused [H*W, C]
                    sp = splits[scene]
                    val_m = full_metrics_from_probs(probs_all[sp["val_idx"].to(DEVICE)], sp["val_y"], sp["class_count"])
                    test_m = full_metrics_from_probs(probs_all[sp["test_idx"].to(DEVICE)], sp["test_y"], sp["class_count"])
                    by_seed_rows.append(
                        dict(
                            arm=aname,
                            label=arm["label"],
                            seed=seed,
                            scene=scene,
                            val_n=val_m["n"],
                            val_oa_pct=val_m["oa"],
                            val_aa_pct=val_m["aa"],
                            val_nll=val_m["nll"],
                            test_n=test_m["n"],
                            test_correct=test_m["correct"],
                            test_oa_pct=test_m["oa"],
                            test_aa_pct=test_m["aa"],
                            test_kappa_pct=test_m["kappa"],
                            test_macro_f1_pct=test_m["macro_f1"],
                            test_nll=test_m["nll"],
                        )
                    )
                    for pr in test_m["prf"]:
                        per_class_raw.setdefault((aname, scene, pr["class_id"]), []).append(pr)
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    eval_seconds = perf_counter() - t_start

    # Aggregate 3-seed mean +/- std per arm and per scene + 3-scene equal-weight macro metrics
    scene_summary_rows = []
    arm_agg = {}
    for arm in arms:
        aname = arm["name"]
        arm_agg[aname] = dict(label=arm["label"], scenes={})
        for scene in NAMES:
            sub = [r for r in by_seed_rows if r["arm"] == aname and r["scene"] == scene]
            srow = dict(arm=aname, label=arm["label"], scene=scene, test_n=sub[0]["test_n"])
            for k in ("val_oa_pct", "test_oa_pct", "test_aa_pct", "test_kappa_pct", "test_macro_f1_pct", "test_nll"):
                vals = [r[k] for r in sub]
                srow[f"{k}_mean"] = mean(vals)
                srow[f"{k}_sd"] = stdev(vals)
            scene_summary_rows.append(srow)
            arm_agg[aname]["scenes"][scene] = srow

        # Equal-weight 3-scene macro across 3 seeds
        for metric_key in ("val_oa_pct", "test_oa_pct", "test_aa_pct", "test_kappa_pct", "test_macro_f1_pct", "test_nll"):
            per_seed_macro = [
                mean(r[metric_key] for r in by_seed_rows if r["arm"] == aname and r["seed"] == s) for s in SEEDS
            ]
            arm_agg[aname][f"macro_{metric_key}_mean"] = mean(per_seed_macro)
            arm_agg[aname][f"macro_{metric_key}_sd"] = stdev(per_seed_macro)
            if metric_key == "test_oa_pct":
                arm_agg[aname]["macro_test_oa_by_seed"] = {str(s): v for s, v in zip(SEEDS, per_seed_macro)}

    # Per-class test summary CSV (3-seed mean +/- sd recall, precision, F1)
    per_class_rows = []
    for arm in arms:
        aname = arm["name"]
        for scene in NAMES:
            c_count = splits[scene]["class_count"]
            for cid in range(1, c_count + 1):
                prs = per_class_raw[(aname, scene, cid)]
                per_class_rows.append(
                    dict(
                        arm=aname,
                        scene=scene,
                        class_id=cid,
                        class_name=HONGHU_CLASS_NAMES[cid] if scene == "whu-honghu" else f"class_{cid}",
                        test_support=prs[0]["support"],
                        recall_mean_pct=mean(x["recall_pct"] for x in prs),
                        recall_sd_pct=stdev(x["recall_pct"] for x in prs),
                        precision_mean_pct=mean(x["precision_pct"] for x in prs),
                        precision_sd_pct=stdev(x["precision_pct"] for x in prs),
                        f1_mean_pct=mean(x["f1_pct"] for x in prs),
                        f1_sd_pct=stdev(x["f1_pct"] for x in prs),
                    )
                )

    receipt = dict(
        protocol="paper1_q1_oneshot_locked_test_eval_v1",
        code=code["commit"],
        locked_selection_sha256=lock_sha,
        locked_arm=locked_arm_name,
        launch=LAUNCH,
        prepared=PREPARED,
        new_training_updates=0,
        query_labels_read=0,
        test_based_selection=False,
        eval_seconds=round(eval_seconds, 3),
        eval_environment={k: v for k, v in env.items() if k != "physical_uuid"},
        split_denominators={n: {k: splits[n][k] for k in ("train_n", "val_n", "test_n", "label_sha256")} for n in NAMES},
        checkpoint_ledger=ckpt_ledger,
        arm_summary=arm_agg,
    )

    write_json(export / "final_test_evaluation_receipt.json", receipt)
    write_csv(export / "final_test_scene_summary.csv", scene_summary_rows)
    write_csv(export / "final_test_by_seed.csv", by_seed_rows)
    write_csv(export / "final_test_per_class.csv", per_class_rows)
    verify_r2103_untouched(args.r2103_run)
    check_file(HISTORY_RUN / "launch.json", LAUNCH)
    check_file(PREPARED_RUN / "manifest.json", PREPARED)
    require_frozen_code(code)
    print(f"final_test_receipt_sha256={hash_file(export / 'final_test_evaluation_receipt.json')}", flush=True)
    for arm in arms:
        a = arm_agg[arm["name"]]
        print(
            f"[TEST] {arm['name']}: macro_OA={a['macro_test_oa_pct_mean']:.4f}±{a['macro_test_oa_pct_sd']:.4f}% "
            f"macro_AA={a['macro_test_aa_pct_mean']:.4f}% macro_Kappa={a['macro_test_kappa_pct_mean']:.4f}% "
            f"macro_F1={a['macro_test_macro_f1_pct_mean']:.4f}% NLL={a['macro_test_nll_mean']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
