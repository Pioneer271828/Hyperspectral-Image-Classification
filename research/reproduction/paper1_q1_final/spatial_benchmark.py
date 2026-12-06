"""Matched 3-seed spatial-disjoint C1b benchmark: Baseline (none) vs M4 Region-Residual (x_residual)."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.io import loadmat
import torch

from loadData.data_read import readWavelengths
from loadData.dataset_registry import DATASETS, inspect_dataset
from research_runtime import code_snapshot, hash_file, require_frozen_code, write_json
import train_spatial as ts

DATASETS_ORDER = ("paviaU", "xuzhou", "whu-honghu")
SEEDS = (64, 512, 2048)
ARMS = (
    ("baseline_none", "none"),
    ("m4_x_residual", "x_residual"),
)
DEFAULT_DATA_ROOT = Path("/home/lbx/hsi-pioneer271828/datasets/snapshots/joint-honghu-20261103-issue97/dataset")


def macro_f1_from_confusion(cm):
    """Macro-F1 over all classes with non-zero ground-truth support."""
    arr = np.asarray(cm, dtype=np.float64)
    support = arr.sum(axis=1)
    pred = arr.sum(axis=0)
    tp = np.diag(arr)
    f1s = []
    for k in range(len(support)):
        if support[k] <= 0:
            continue
        rec = tp[k] / support[k]
        prec = tp[k] / pred[k] if pred[k] > 0 else 0.0
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(100.0 * np.mean(f1s)) if f1s else 0.0


def build_spatial_config(dataset, arm_label, region_residual_mode, seed, *, epochs=120, steps_per_epoch=4, val_interval=10):
    return ts.SpatialConfig(
        {
            "schema_version": 1,
            "name": f"paper1_spatial_{dataset}_{arm_label}_s{seed}",
            "dataset": dataset,
            "device": "cuda",
            "coordinate_mode": "relative",
            "tile_size": 32,
            "gap": 2,
            "split_seed": 2026,
            "model": {
                "graph_mode": "learned",
                "latent_channels": 128,
                "adapter_embed_dim": 64,
                "norm_type": "group_norm",
                "region_residual_mode": region_residual_mode,
                "alph": 0.8,
            },
            "loss": {
                "cnn_loss_weight": 0.0,
                "graph_branch_loss_weight": 0.0,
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
        }
    )


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--steps-per-epoch", type=int, default=4)
    parser.add_argument("--val-interval", type=int, default=10)
    args = parser.parse_args()

    code = code_snapshot(ROOT)
    if code["dirty"] or code["commit"] != args.expected_commit:
        raise RuntimeError("Require clean expected commit")
    if args.out.resolve().is_relative_to(ROOT):
        raise RuntimeError("Keep spatial outputs outside checkout")
    args.out.mkdir(parents=True, exist_ok=True)
    runs_root = args.out / "runs"
    runs_root.mkdir(exist_ok=True)
    export = args.out / "export"
    export.mkdir(exist_ok=True)

    # Pre-load raw cubes once (read-only) for speed across the 18 runs
    cached_data = {}
    for ds_name in DATASETS_ORDER:
        rec, labels = inspect_dataset(args.data_root, ds_name)
        _, key, _, _ = DATASETS[ds_name]
        path = args.data_root / rec["image_path"]
        cube = loadmat(path, variable_names=[key])[key] if key else np.load(path, mmap_mode="r", allow_pickle=False)
        wave, _ = readWavelengths(ds_name, cube.shape[2])
        cached_data[ds_name] = (cube, labels, rec, wave)

    by_seed_rows = []
    for ds_name in DATASETS_ORDER:
        cube, labels, rec, wave = cached_data[ds_name]
        for seed in SEEDS:
            for arm_label, residual_mode in ARMS:
                cfg = build_spatial_config(
                    ds_name,
                    arm_label,
                    residual_mode,
                    seed,
                    epochs=args.epochs,
                    steps_per_epoch=args.steps_per_epoch,
                    val_interval=args.val_interval,
                )
                t0 = perf_counter()
                manifest = ts.execute(cfg, runs_root, code, lambda: (cube, labels, rec, wave))
                wall = perf_counter() - t0
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                from model.research_config import digest as _cfg_digest

                id_hash = _cfg_digest({"schema_version": 1, "config_hash": cfg.config_hash, "source_hash": code["source_hash"]})
                run_id = f"{cfg.name}-s{cfg.training.seed}-{id_hash[:20]}"
                metrics_path = runs_root / run_id / manifest["attempt"] / "metrics.json"
                res = json.loads(metrics_path.read_text(encoding="utf-8"))
                best_val_entry = max(res["history"], key=lambda h: h["val"]["oa"])
                best_val = best_val_entry["val"]
                test = res["test"]

                row = dict(
                    dataset=ds_name,
                    seed=seed,
                    arm=arm_label,
                    region_residual_mode=residual_mode,
                    optimizer_steps=int(res["optimizer_steps"]),
                    best_val_epoch=int(best_val_entry["epoch"]),
                    val_oa_pct=100.0 * float(best_val["oa"]),
                    val_aa_pct=100.0 * float(best_val["aa_supported"]),
                    val_kappa_pct=100.0 * float(best_val["kappa"]) if best_val["kappa"] is not None else float("nan"),
                    val_macro_f1_pct=macro_f1_from_confusion(best_val["confusion"]),
                    val_nll=float(best_val["nll"]),
                    val_count=int(best_val["count"]),
                    val_missing_classes=",".join(str(x) for x in best_val["missing_classes"]),
                    test_oa_pct=100.0 * float(test["oa"]),
                    test_aa_pct=100.0 * float(test["aa_supported"]),
                    test_kappa_pct=100.0 * float(test["kappa"]) if test["kappa"] is not None else float("nan"),
                    test_macro_f1_pct=macro_f1_from_confusion(test["confusion"]),
                    test_nll=float(test["nll"]),
                    test_count=int(test["count"]),
                    test_missing_classes=",".join(str(x) for x in test["missing_classes"]),
                    plan_hash=res["plan_hash"],
                    statistics_hash=res["statistics_hash"],
                    wall_seconds=round(wall, 3),
                )
                by_seed_rows.append(row)
                print(
                    f"[spatial] {ds_name} s{seed} {arm_label}: "
                    f"val_OA={row['val_oa_pct']:.2f}% test_OA={row['test_oa_pct']:.2f}% "
                    f"test_AA={row['test_aa_pct']:.2f}% test_Kappa={row['test_kappa_pct']:.2f}% ({wall:.1f}s)",
                    flush=True,
                )

    # Aggregate 3-seed mean +/- std and paired differences (m4_x_residual - baseline_none)
    summary_rows = []
    agg_dict = {}
    for ds_name in DATASETS_ORDER:
        agg_dict[ds_name] = {}
        for arm_label, _ in ARMS:
            sub = [r for r in by_seed_rows if r["dataset"] == ds_name and r["arm"] == arm_label]
            entry = dict(dataset=ds_name, arm=arm_label, n_seeds=len(sub))
            for k in (
                "val_oa_pct",
                "val_aa_pct",
                "val_kappa_pct",
                "val_macro_f1_pct",
                "val_nll",
                "test_oa_pct",
                "test_aa_pct",
                "test_kappa_pct",
                "test_macro_f1_pct",
                "test_nll",
            ):
                vals = [r[k] for r in sub]
                entry[f"{k}_mean"] = mean(vals)
                entry[f"{k}_sd"] = stdev(vals)
            entry["val_count"] = sub[0]["val_count"]
            entry["test_count"] = sub[0]["test_count"]
            entry["val_missing_classes"] = sub[0]["val_missing_classes"]
            entry["test_missing_classes"] = sub[0]["test_missing_classes"]
            summary_rows.append(entry)
            agg_dict[ds_name][arm_label] = entry

        # Paired difference (M4 - Baseline)
        b_map = {r["seed"]: r for r in by_seed_rows if r["dataset"] == ds_name and r["arm"] == "baseline_none"}
        m_map = {r["seed"]: r for r in by_seed_rows if r["dataset"] == ds_name and r["arm"] == "m4_x_residual"}
        paired = {}
        for k in ("val_oa_pct", "test_oa_pct", "test_aa_pct", "test_kappa_pct", "test_macro_f1_pct", "test_nll"):
            diffs = [m_map[s][k] - b_map[s][k] for s in SEEDS]
            paired[k] = dict(mean=mean(diffs), sd=stdev(diffs), by_seed={str(s): d for s, d in zip(SEEDS, diffs)})
        agg_dict[ds_name]["paired_m4_minus_baseline"] = paired

    # Macro 3-scene equal-weight test OA / AA / Kappa across the 3 scenes per seed
    macro_by_arm = {}
    for arm_label, _ in ARMS:
        seed_macro_oa = []
        seed_macro_aa = []
        seed_macro_kp = []
        for s in SEEDS:
            sub = [r for r in by_seed_rows if r["seed"] == s and r["arm"] == arm_label]
            seed_macro_oa.append(mean(r["test_oa_pct"] for r in sub))
            seed_macro_aa.append(mean(r["test_aa_pct"] for r in sub))
            seed_macro_kp.append(mean(r["test_kappa_pct"] for r in sub))
        macro_by_arm[arm_label] = dict(
            test_macro_oa_mean=mean(seed_macro_oa),
            test_macro_oa_sd=stdev(seed_macro_oa),
            test_macro_aa_mean=mean(seed_macro_aa),
            test_macro_aa_sd=stdev(seed_macro_aa),
            test_macro_kappa_mean=mean(seed_macro_kp),
            test_macro_kappa_sd=stdev(seed_macro_kp),
            test_macro_oa_by_seed={str(s): v for s, v in zip(SEEDS, seed_macro_oa)},
        )
    macro_diffs = [
        macro_by_arm["m4_x_residual"]["test_macro_oa_by_seed"][str(s)]
        - macro_by_arm["baseline_none"]["test_macro_oa_by_seed"][str(s)]
        for s in SEEDS
    ]

    summary = dict(
        protocol="spatial_tiles_v1_c1b_3seed_paired",
        code=code["commit"],
        data_root=str(args.data_root),
        geometry=dict(tile_size=32, gap=2, split_seed=2026, coordinate_mode="relative"),
        budget=dict(epochs=args.epochs, steps_per_epoch=args.steps_per_epoch, val_interval=args.val_interval),
        seeds=list(SEEDS),
        datasets=list(DATASETS_ORDER),
        three_scene_macro=macro_by_arm,
        three_scene_paired_m4_minus_baseline_oa=dict(
            mean=mean(macro_diffs),
            sd=stdev(macro_diffs),
            by_seed={str(s): d for s, d in zip(SEEDS, macro_diffs)},
        ),
        by_dataset=agg_dict,
    )

    write_json(export / "spatial_disjoint_summary.json", summary)
    write_csv(export / "spatial_disjoint_by_seed.csv", by_seed_rows)
    write_csv(export / "spatial_disjoint_summary.csv", summary_rows)
    require_frozen_code(code)
    print(f"spatial_summary_sha256={hash_file(export / 'spatial_disjoint_summary.json')}", flush=True)
    print(json.dumps(dict(three_scene_macro=macro_by_arm, paired_oa=summary["three_scene_paired_m4_minus_baseline_oa"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
