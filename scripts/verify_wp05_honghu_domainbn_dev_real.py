"""Verify and export aggregate-only evidence from the frozen WP05 HongHu development run."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research_runtime import external_directory, hash_file, write_json
from transfer import p4_front_bn as bn, p4_three_arm_contract as contract
from transfer.p4_front_bn_confirmation import comparison
from transfer.p4_full_budget_audit import case_files, ledger
from transfer.g2_contract import read_pinned

PRODUCER = "92c8bd250381049c62a82e53397d5b15e508f112"
SCOPE_PIN = "74507936d2cacc0dbdf11d93df4631a520a931214394dbc3cef83643eeac3eb4"
TABLES = ("trajectory_steps.csv", "step120_by_view.csv", "step120_by_class.csv", "affine_and_freeze_audit.csv")
STEPS = [30, 60, 90, 120]
HEADS = ("fused", "cnn", "graph")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_head(head):
    cm = head["confusion"]
    require(len(cm) == 22 and all(len(row) == 22 and all(type(n) is int and n >= 0 for n in row)
                                  and sum(row) == 5 for row in cm), "Invalid 22-class development counts")
    diag = [row[i] for i, row in enumerate(cm)]
    require(head["class_correct"] == diag and head["class_support"] == [5] * 22
            and all(math.isclose(r, n / 5, abs_tol=1e-12) for r, n in zip(head["recall"], diag, strict=True))
            and math.isclose(head["oa"], sum(diag) / 110, abs_tol=1e-12)
            and math.isfinite(head["nll"]), "Development head differs from integer confusion")


def verify(run):
    scope = read_pinned(run / "scope.json", SCOPE_PIN)
    summary = load(run / "summary.json")
    require(scope["commit"] == summary["commit"] == PRODUCER and scope["development_only_diagnostic"]
            and scope["independent_confirmation_units"] == summary["independent_confirmation_units"] == 0
            and summary["scope_sha256"] == SCOPE_PIN and summary["raw_gt_loaded"] is summary["query_accessed"] is False
            and scope["fit"]["release"] is None and scope["fit"]["protection"] == contract.FRONT_BN_PROTECTION
            and scope["budget"]["validation_steps"] == STEPS, "Scope or evaluation population differs")
    with (run / TABLES[0]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {(int(r["seed"]), r["arm"], int(r["step"]), r["head"]): r for r in rows}
    require(len(indexed) == len(rows) == 72, "Missing or duplicate trajectory rows")
    pairs, case_receipts, primary_checks = [], [], {}
    warmup = {}
    for case in scope["cases"]:
        seed, mode = case["model_seed"], case["front_bn"]
        folder = run / "cases" / case["id"]
        audit, views, affine = (load(folder / name) for name in
                                ("audit.json", "step120_views.json", "affine_freeze_audit.json"))
        cursor, calls = ledger(folder, case, SCOPE_PIN, stops=(29, 30, 31, 120))
        kept = {f.name if f.parent == folder else f"calls/{f.name}": hash_file(f) for f in case_files(folder)}
        require(cursor == audit["optimizer_updates"] == 120 and audit["case"] == case
                and audit["scope_sha256"] == SCOPE_PIN and audit["status"] == "passed"
                and audit["completed_resume_updates"] == audit["audit_optimizer_updates"] == 0
                and audit["query_accessed"] is audit["raw_gt_loaded"] is False
                and all(audit["artifact_pins"][str(folder / key)] == value for key, value in kept.items()),
                "Original case audit or bound artifacts differ")
        require(views["case"] == case["id"] and views["step"] == 120
                and views["terminal_state_sha256"] == audit["state_sha256"]["last"]
                and views["raw_gt_loaded"] is views["query_accessed"] is False
                and views["independent_confirmation_units"] == 0
                and set(views["views"]) == set(contract.CONDITIONS), "Terminal view identity differs")
        state = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
        require(state["cursor"] == 120 and [row["step"] for row in state["history"]] == STEPS
                and [row["step"] for row in state["trace"]] == list(range(1, 121)), "State clock differs")
        first = ([r["loss"] for r in state["trace"][:30]], state["history"][0]["metrics"],
                 state["trace"][29]["front_bn"], [row["resume"]["after"]["rng_sha256"] for row in calls[:2]])
        require(warmup.setdefault(seed, first) == first, "Paired warmup or RNG differs")
        snap = torch.load(folder / "step30_front_bn.pt", map_location="cpu", weights_only=True)
        require(len(snap) == 10 and len(affine["buffers"]) == 6 and len(affine["affines"]) == 4
                and affine["mode"] == mode and audit["front_bn"]["frozen_updates"] == (90 if mode == bn.FROZEN else 0),
                "Front-end snapshot, layer count or frozen update count differs")
        for key, start in snap.items():
            end = state["model"][key]
            if key in affine["buffers"]:
                same = torch.equal(start, end)
                require(same == affine["buffers"][key]["unchanged"] and (mode != bn.FROZEN or same),
                        "Frozen buffer changed")
            else:
                changed = int((start != end).sum())
                require(changed == affine["affines"][key]["changed_elements"] and changed > 0,
                        "Front-end affine change differs")
        for event in state["history"]:
            for head_name in HEADS:
                h = event["metrics"][head_name]
                cm = h["confusion"]
                row = indexed[seed, mode, event["step"], head_name]
                require(all(sum(r) == 5 for r in cm) and len(cm) == 22
                        and sum(r[i] for i, r in enumerate(cm)) == int(row["correct_of_110"])
                        and all(cm[c-1][c-1] == int(row[f"class{c}_correct_of_5"]) for c in (15, 21, 22))
                        and abs(float(row["nll"]) - h["nll"]) <= 0.00000051, "Trajectory CSV differs")
        for name, view in views["views"].items():
            for h in HEADS:
                value = view["heads"][h]
                check_head(value)
                if name == "training_stride":
                    baseline = audit["fit"]["last"]["val"]["heads"][h]
                    require(value["confusion"] == baseline["confusion"] and value["nll"] == baseline["nll"]
                            and value["confusion"] == state["history"][-1]["metrics"][h]["confusion"],
                            "Terminal direct replay and fixed validation endpoint differ")
        pairs.append({"seed": seed, "policy": mode, "views": views["views"]})
        case_receipts.append({"seed": seed, "policy": mode, "updates": cursor, "selected_step": audit["selected_step"],
                              "terminal_model_sha256": views["terminal_state_sha256"], "pinned_case_files": kept,
                              "audit_sha256": hash_file(folder / "audit.json"),
                              "terminal_views_sha256": hash_file(folder / "step120_views.json"),
                              "step30_snapshot_sha256": hash_file(folder / "step30_front_bn.pt"),
                              "affine_freeze_sha256": hash_file(folder / "affine_freeze_audit.json")})
    require(len(pairs) == 6 and {(r["seed"], r["policy"]) for r in pairs} ==
            {(s, m) for s in contract.SEEDS for m in bn.MODES}, "Incomplete seed pairs")
    for view in contract.CONDITIONS:
        for h in HEADS:
            # Apply the original arithmetic to these development counts only.
            adapted = [{"seed": r["seed"], "policy": r["policy"], "views": {
                "training_stride": {"heads": {"fused": r["views"][view]["heads"][h]}}}} for r in pairs]
            got = comparison(adapted)
            orig = summary["all_views_step120"][view][h]
            require(math.isclose(got["mean_nll_delta"], orig["mean_nll_delta"], abs_tol=1e-12)
                    and math.isclose(got["mean_oa_delta_pp"], orig["mean_oa_delta_pp"], abs_tol=1e-12)
                    and all(math.isclose(v, orig["focal_mean_recall_delta_pp"][k], abs_tol=1e-12)
                            for k, v in got["mean_focal_recall_delta_pp"].items())
                    and got["improved_seeds"] == orig["seeds_nll_improved"]
                    and got["passed"] == orig["passes_all_dev_protections"], "Paired frozen rule differs")
            if (view, h) == ("training_stride", "fused"):
                primary_checks = got
    require(sum(r["updates"] for r in case_receipts) == summary["total_real_optimizer_updates"] == 720,
            "Update count differs")
    return {"schema": "wp05_honghu_development_pair_audit_v1", "producer_commit": PRODUCER,
            "scope_sha256": SCOPE_PIN, "producer_summary_sha256": hash_file(run / "summary.json"),
            "role": "fixed_development_validation", "training_points": 110, "development_validation_points": 110,
            "independent_confirmation_units": 0, "query_accessed": False, "optimizer_updates": 720,
            "prefix_120_sha256": scope["exposure"]["s2048-k5"]["sequence_sha256"],
            "original_1500_sequence_sha256": contract.EXPECTED_SEQUENCE_SHA,
            "trajectory_rows_verified": len(rows), "terminal_head_view_cells_verified": len(pairs) * 7 * 3,
            "primary_step120_fused": primary_checks, "case_receipts": case_receipts,
            "tables_sha256": {name: hash_file(run / name) for name in TABLES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    out = external_directory(args.out)
    require(not out.exists() and run not in out.parents, "Fresh destination outside the production run required")
    result = verify(run)
    out.mkdir(parents=True, exist_ok=False)
    for name, pin in result["tables_sha256"].items():
        shutil.copyfile(run / name, out / name)
        require(hash_file(out / name) == pin, "Copied table differs")
    write_json(out / "receipt.json", result)
    print(json.dumps({"receipt_sha256": hash_file(out / "receipt.json"), "primary": result["primary_step120_fused"]}))


if __name__ == "__main__":
    main()
