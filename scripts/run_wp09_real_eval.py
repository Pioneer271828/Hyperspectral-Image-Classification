"""Execute WP09 real open-set holdout and TTA stream-order/forgetting evaluations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.wp09_real_openset import (
    DEFAULT_SEEDS,
    aggregate_openset_rows,
    build_openset_tile_split,
    evaluate_openset_checkpoint,
    fit_openset_statistics,
    load_real_scene,
    select_feasible_openset_split,
    train_openset_source,
    verify_openset_split,
)
from evaluation.wp09_real_tta_stream import (
    SCENES_FORWARD,
    aggregate_tta_rows,
    evaluate_tta_checkpoint,
    prepare_tta_scene_packs,
    train_tta_source,
    verify_tta_scene_split,
)
from research_runtime import code_snapshot, external_directory, require_frozen_code, write_json


DEFAULT_DATA_ROOT = Path("/home/lbx/hsi-pioneer271828/datasets/snapshots/joint-honghu-20261103-issue97/dataset")
OPENSET_DATASETS = ("paviaU", "xuzhou", "whu-honghu")


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    # Keep CSV flat by skipping nested dict/list fields.
    keys = [k for k, v in rows[0].items() if not isinstance(v, (dict, list))]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in keys})


def _parse_holdout_overrides(items: Optional[Sequence[str]]) -> Dict[str, Tuple[int, ...]]:
    overrides: Dict[str, Tuple[int, ...]] = {}
    for item in items or ():
        ds, raw = item.split("=", 1)
        overrides[ds.strip()] = tuple(int(v) for v in raw.split(",") if v.strip())
    return overrides


def inspect_all_splits(
    data_root: Path,
    holdout_overrides: Dict[str, Tuple[int, ...]],
    *,
    tta_max_stream_tiles: int = 24,
) -> Dict[str, Any]:
    """Read-only verification of Open-Set and TTA spatial splits (zero training)."""
    openset_info = {}
    for ds in OPENSET_DATASETS:
        _, labels, _ = load_real_scene(data_root, ds)
        if ds in holdout_overrides:
            split = build_openset_tile_split(ds, labels, holdout_overrides[ds])
        else:
            split = select_feasible_openset_split(ds, labels)
        openset_info[ds] = verify_openset_split(labels, split)

    tta_packs = prepare_tta_scene_packs(data_root, max_stream_tiles=tta_max_stream_tiles)
    tta_info = {
        ds: verify_tta_scene_split(pack["shared_labels"], pack["split"])
        for ds, pack in tta_packs.items()
    }
    return {"openset": openset_info, "tta": tta_info}


def run_openset_suite(
    data_root: Path,
    out_dir: Path,
    *,
    datasets: Sequence[str] = OPENSET_DATASETS,
    seeds: Sequence[int],
    device: str,
    holdout_overrides: Dict[str, Tuple[int, ...]],
    epochs: int,
    steps_per_epoch: int,
    val_interval: int,
    known_coverage: float,
    lr: float = 3e-4,
    head_lr: float = 1.5e-3,
    write_aggregate: bool = True,
) -> Dict[str, Any]:
    """Run 3-scene x 3-seed real unknown holdout open-set benchmark."""
    openset_dir = out_dir / "openset"
    openset_dir.mkdir(parents=True, exist_ok=True)
    per_seed_rows: List[Dict[str, Any]] = []
    split_audits: Dict[str, Any] = {}
    run_receipts: List[Dict[str, Any]] = []

    for ds in datasets:
        cube, labels, wave = load_real_scene(data_root, ds)
        if ds in holdout_overrides:
            split = build_openset_tile_split(ds, labels, holdout_overrides[ds])
        else:
            split = select_feasible_openset_split(ds, labels)
        audit = verify_openset_split(labels, split)
        split_audits[ds] = audit
        stats = fit_openset_statistics(cube, split)
        write_json(openset_dir / f"{ds}_split_audit.json", {"audit": audit, "statistics_hash": stats["statistics_hash"]})

        for seed in seeds:
            t0 = perf_counter()
            run_dir = openset_dir / f"{ds}_s{seed}"
            ckpt_path, src_receipt = train_openset_source(
                cube,
                labels,
                wave,
                split,
                stats,
                seed=seed,
                device=device,
                out_dir=run_dir,
                epochs=epochs,
                steps_per_epoch=steps_per_epoch,
                val_interval=val_interval,
                lr=lr,
                head_lr=head_lr,
            )
            eval_path = run_dir / "openset_eval.json"
            if eval_path.exists():
                eval_out = json.loads(eval_path.read_text(encoding="utf-8"))
            else:
                eval_out = evaluate_openset_checkpoint(
                    ckpt_path,
                    cube,
                    labels,
                    wave,
                    split,
                    stats,
                    device=device,
                    known_coverage=known_coverage,
                )
                write_json(eval_path, eval_out)
            wall = perf_counter() - t0
            for row in eval_out["rows"]:
                row_with_seed = {"seed": seed, "wall_seconds": round(wall, 3), **row}
                per_seed_rows.append(row_with_seed)
            run_receipts.append(
                {
                    "dataset": ds,
                    "seed": seed,
                    "checkpoint_sha256": src_receipt["checkpoint_sha256"],
                    "selected_step": src_receipt["selected_step"],
                    "best_cal_oa": src_receipt["best_cal_oa"],
                    "wall_seconds": round(wall, 3),
                }
            )
            fused_rows = [r for r in eval_out["rows"] if r["head"] == "fused"]
            msg = " | ".join(
                f"{r['method']}: F1={r['known_macro_f1_pct']:.2f}% OS*={r['osstar_pct']:.2f}% "
                f"UR={r['unknown_recall_pct']:.2f}% HOS={r['hos_pct']:.2f}% AUC={r['auroc_pct']:.2f}% "
                f"cOA={r['closed_oa_pct']:.2f}%"
                for r in fused_rows
            )
            print(f"[OpenSet] {ds} s{seed} ({wall:.1f}s) -> {msg}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary_rows = aggregate_openset_rows(per_seed_rows)
    payload = {
        "protocol": {
            "name": "wp09_real_openset_holdout_v1",
            "datasets": list(datasets),
            "seeds": list(seeds),
            "known_coverage": known_coverage,
            "lr": lr,
            "head_lr": head_lr,
            "unknown_training_excluded": True,
            "unknown_normalization_excluded": True,
            "unknown_calibration_excluded": True,
            "zero_unlabeled_not_unknown": True,
        },
        "splits": split_audits,
        "runs": run_receipts,
        "summary": summary_rows,
        "per_seed": per_seed_rows,
    }
    if write_aggregate:
        _write_csv(out_dir / "openset_per_seed.csv", per_seed_rows)
        _write_csv(out_dir / "openset_summary.csv", summary_rows)
        write_json(out_dir / "openset_summary.json", payload)
    return payload


def _compute_order_sensitivity(per_seed_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    indexed: Dict[Tuple[int, str, str, str, str], Dict[str, Any]] = {
        (r["seed"], r["head"], r["reset"], r["arm"], r["order"]): r for r in per_seed_rows
    }
    grouped: Dict[Tuple[str, str, str], List[Dict[str, float]]] = {}
    seeds = sorted({r["seed"] for r in per_seed_rows})
    heads = sorted({r["head"] for r in per_seed_rows})
    resets = sorted({r["reset"] for r in per_seed_rows})
    arms = sorted({r["arm"] for r in per_seed_rows})
    for head in heads:
        for reset in resets:
            for arm in arms:
                diffs = []
                for seed in seeds:
                    fwd = indexed[(seed, head, reset, arm, "forward")]
                    rev = indexed[(seed, head, reset, arm, "reverse")]
                    diffs.append(
                        {
                            "signed_oa_delta_pp": fwd["online_oa_pct"] - rev["online_oa_pct"],
                            "abs_oa_delta_pp": abs(fwd["online_oa_pct"] - rev["online_oa_pct"]),
                            "abs_final_anchor_delta_pp": abs(
                                fwd["anchor_final_macro_oa_pct"] - rev["anchor_final_macro_oa_pct"]
                            ),
                        }
                    )
                grouped[(head, reset, arm)] = diffs

    out: List[Dict[str, Any]] = []
    for (head, reset, arm), items in sorted(grouped.items()):
        signed = np.asarray([x["signed_oa_delta_pp"] for x in items], dtype=np.float64)
        abs_oa = np.asarray([x["abs_oa_delta_pp"] for x in items], dtype=np.float64)
        abs_anc = np.asarray([x["abs_final_anchor_delta_pp"] for x in items], dtype=np.float64)
        out.append(
            {
                "head": head,
                "reset": reset,
                "arm": arm,
                "n_seeds": len(items),
                "signed_oa_fwd_minus_rev_pp_mean": float(signed.mean()),
                "abs_oa_fwd_vs_rev_pp_mean": float(abs_oa.mean()),
                "abs_oa_fwd_vs_rev_pp_sd": float(abs_oa.std(ddof=1)) if len(abs_oa) > 1 else 0.0,
                "abs_final_anchor_fwd_vs_rev_pp_mean": float(abs_anc.mean()),
            }
        )
    return out


def run_tta_suite(
    data_root: Path,
    out_dir: Path,
    *,
    seeds: Sequence[int],
    device: str,
    epochs: int,
    steps_per_epoch: int,
    val_interval: int,
    lr: float,
    rank: int,
    scale: int,
    max_stream_tiles: int,
) -> Dict[str, Any]:
    """Run 3-seed cross-scene TTA stream order & forgetting benchmark."""
    tta_dir = out_dir / "tta"
    tta_dir.mkdir(parents=True, exist_ok=True)
    packs = prepare_tta_scene_packs(data_root, max_stream_tiles=max_stream_tiles)
    split_audits = {
        ds: verify_tta_scene_split(pack["shared_labels"], pack["split"])
        for ds, pack in packs.items()
    }
    write_json(tta_dir / "tta_split_audit.json", split_audits)

    per_seed_rows: List[Dict[str, Any]] = []
    run_receipts: List[Dict[str, Any]] = []
    for seed in seeds:
        t0 = perf_counter()
        run_dir = tta_dir / f"source_s{seed}"
        ckpt_path, src_receipt = train_tta_source(
            packs,
            seed=seed,
            device=device,
            out_dir=run_dir,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            val_interval=val_interval,
            scale=scale,
        )
        rows = evaluate_tta_checkpoint(
            ckpt_path,
            packs,
            seed=seed,
            device=device,
            lr=lr,
            rank=rank,
            scale=scale,
        )
        wall = perf_counter() - t0
        per_seed_rows.extend(rows)
        write_json(run_dir / "tta_eval.json", {"seed": seed, "rows": rows})
        run_receipts.append(
            {
                "seed": seed,
                "checkpoint_sha256": src_receipt["checkpoint_sha256"],
                "selected_step": src_receipt["selected_step"],
                "best_val_macro_oa": src_receipt["best_val_macro_oa"],
                "wall_seconds": round(wall, 3),
            }
        )
        fused_continual = [
            r for r in rows if r["head"] == "fused" and r["reset"] == "continual" and r["order"] == "forward"
        ]
        msg = " | ".join(
            f"{r['arm']}: OA={r['online_oa_pct']:.2f}% WDrop={r['worst_per_class_drop_online_pp']:.2f}pp "
            f"Fgt={r['anchor_earlier_scenes_forgetting_pp']:.2f}pp"
            for r in fused_continual
        )
        print(f"[TTA] s{seed} continual-forward ({wall:.1f}s) -> {msg}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_rows = aggregate_tta_rows(per_seed_rows)
    order_rows = _compute_order_sensitivity(per_seed_rows)
    _write_csv(out_dir / "tta_per_seed.csv", per_seed_rows)
    _write_csv(out_dir / "tta_summary.csv", summary_rows)
    _write_csv(out_dir / "tta_order_sensitivity.csv", order_rows)

    payload = {
        "protocol": {
            "name": "wp09_real_cross_scene_tta_v1",
            "scenes_forward": list(SCENES_FORWARD),
            "scenes_reverse": list(reversed(SCENES_FORWARD)),
            "seeds": list(seeds),
            "lr": lr,
            "rank": rank,
            "scale": scale,
            "max_stream_tiles_per_scene": max_stream_tiles,
            "predict_then_adapt": True,
            "target_labels_used_in_adapt": False,
        },
        "splits": split_audits,
        "runs": run_receipts,
        "summary": summary_rows,
        "order_sensitivity": order_rows,
        "per_seed": per_seed_rows,
    }
    write_json(out_dir / "tta_summary.json", payload)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("openset", "tta", "all", "inspect-splits"), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expected-commit")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--datasets", nargs="+", default=list(OPENSET_DATASETS))
    parser.add_argument("--holdout", nargs="*", default=None)
    parser.add_argument("--openset-epochs", type=int, default=120)
    parser.add_argument("--openset-steps-per-epoch", type=int, default=4)
    parser.add_argument("--openset-lr", type=float, default=3e-4)
    parser.add_argument("--openset-head-lr", type=float, default=1.5e-3)
    parser.add_argument("--no-aggregate", action="store_true")
    parser.add_argument("--val-interval", type=int, default=10)
    parser.add_argument("--known-coverage", type=float, default=0.95)
    parser.add_argument("--tta-epochs", type=int, default=120)
    parser.add_argument("--tta-steps-per-epoch", type=int, default=6)
    parser.add_argument("--tta-lr", type=float, default=0.01)
    parser.add_argument("--tta-rank", type=int, default=4)
    parser.add_argument("--tta-scale", type=int, default=50)
    parser.add_argument("--tta-max-stream-tiles", type=int, default=24)
    args = parser.parse_args(argv)

    holdout_overrides = _parse_holdout_overrides(args.holdout)
    if args.mode == "inspect-splits":
        info = inspect_all_splits(
            args.data_root, holdout_overrides, tta_max_stream_tiles=args.tta_max_stream_tiles
        )
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    if args.out is None or args.expected_commit is None:
        parser.error("--out and --expected-commit are required outside inspect-splits")

    code = code_snapshot(ROOT)
    if code["dirty"] or code["commit"] != args.expected_commit:
        raise RuntimeError(f"Expected clean checkout at {args.expected_commit}, got {code}")
    require_frozen_code(code)
    out_dir = external_directory(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    receipt: Dict[str, Any] = {
        "commit": code["commit"],
        "branch": code["branch"],
        "source_hash": code["source_hash"],
        "device": args.device,
        "mode": args.mode,
    }
    if args.mode in ("openset", "all"):
        run_openset_suite(
            args.data_root,
            out_dir,
            datasets=args.datasets,
            seeds=args.seeds,
            device=args.device,
            holdout_overrides=holdout_overrides,
            epochs=args.openset_epochs,
            steps_per_epoch=args.openset_steps_per_epoch,
            val_interval=args.val_interval,
            known_coverage=args.known_coverage,
            lr=args.openset_lr,
            head_lr=args.openset_head_lr,
            write_aggregate=not args.no_aggregate,
        )
        receipt["openset_completed"] = True
    if args.mode in ("tta", "all"):
        run_tta_suite(
            args.data_root,
            out_dir,
            seeds=args.seeds,
            device=args.device,
            epochs=args.tta_epochs,
            steps_per_epoch=args.tta_steps_per_epoch,
            val_interval=args.val_interval,
            lr=args.tta_lr,
            rank=args.tta_rank,
            scale=args.tta_scale,
            max_stream_tiles=args.tta_max_stream_tiles,
        )
        receipt["tta_completed"] = True

    require_frozen_code(code)
    receipt["frozen_runtime_unchanged"] = True
    write_json(out_dir / "wp09_real_eval_receipt.json", receipt)


if __name__ == "__main__":
    main()
