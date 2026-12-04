"""Independently recount the registered #550 fixed-endpoint validation comparison."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev


SEEDS = (64, 512, 2048)
SCENES = {"paviaU": (9, 432, 219), "xuzhou": (9, 692, 348), "whu-honghu": (22, 3881, 1947)}
HONGHU = "whu-honghu"
HISTORICAL = "b36f1c976120eb8abd7d74e7f44295227550e9ea"
QUALIFICATION = "5c603a5884f424733e8f9a0ef2c72968294f8708"
QUALIFICATION_PIN = "bb804ea7e524d7bba8e2df30f4f1b8ad1fb1e88154ca0b397f7474649a2e38c9"
CLASSES_PIN = "984ec6ae9a07c3eda017d4c8fd8f6199e04cdbc3ff79fc90dbba1e16d6a2e896"
LAUNCH = "c3527a7d0422a5c605b8b7271fa41644784c5a3e91145fde198983fb7df4e805"
PREPARED = "414084cb22aef1c1866bb6512fa1f99c4397425de625c6fc2608ce0fb3eb1b6b"
AA_AND_HONGHU_OA_FLOOR = Fraction(-1, 2)
RARE_RECALL_FLOOR = Fraction(-2)


class EvidenceError(ValueError):
    """The evidence cannot establish the registered comparison."""


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def integer(value, expected):
    return type(value) is int and value == expected


def digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value)


def read_pinned(path, expected):
    require(digest(expected), f"{path.name}: missing or invalid SHA-256 pin")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"{path.name}: SHA-256 mismatch")
    return data


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path, pin):
    return json.loads(read_pinned(path, pin), object_pairs_hook=unique_object)


def counts(payload, size, where):
    """Return (supports, correct counts) in the registered 1-based class order."""
    matrix = payload["confusion"]
    require(isinstance(matrix, list) and len(matrix) == size, f"{where}: matrix height")
    for row in matrix:
        require(isinstance(row, list) and len(row) == size
                and all(type(cell) is int and cell >= 0 for cell in row),
                f"{where}: matrix width or non-integer/negative cell")
    supports = tuple(map(sum, matrix))
    correct = tuple(matrix[index][index] for index in range(size))
    require(list(supports) == payload["support"] and all(type(n) is int for n in payload["support"])
            and all(n > 0 for n in supports), f"{where}: invalid class row totals")
    return supports, correct


def crosscheck_source_csv(data, baseline):
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    require(rows.fieldnames == ["seed", "scene", "role", "arm", "class_id", "n", "correct", "recall"],
            "#548: unexpected cross-table header")
    expected = {}
    for seed, case in baseline.items():
        for scene, roles in case["counts"].items():
            for role, (supports, correct) in roles.items():
                for class_id, (n, c) in enumerate(zip(supports, correct), 1):
                    expected[seed, scene, role, class_id] = (n, c)
    for row in rows:
        if row["arm"] != "source":
            continue
        key = (int(row["seed"]), row["scene"], row["role"], int(row["class_id"]))
        require(key in expected, f"#548: unexpected or duplicate source row {key}")
        require(expected.pop(key) == (int(row["n"]), int(row["correct"])),
                f"#548: source counts disagree with #550 for {key}")
    require(not expected, f"#548: missing {len(expected)} source rows")
    return sum(size for size, _, _ in SCENES.values()) * len(SEEDS) * 2


def load_baseline(directory, class_table):
    qualification = read_json(directory / "summary.json", QUALIFICATION_PIN)
    for key, value in {
        "consumer": QUALIFICATION, "producer": HISTORICAL, "launch_sha256": LAUNCH,
        "prepared_manifest_sha256": PREPARED, "seeds": list(SEEDS), "qualified": 3,
        "planned_budget_per_seed": [1503, 1803], "real_optimizer_updates": 0,
        "real_model_forwards": 0, "test_labels_read": 0, "query_labels_read": 0,
    }.items():
        require(qualification[key] == value, f"#550: unexpected summary field {key}")
    baseline = {}
    first_roles = None
    first_supports = None
    for seed in SEEDS:
        receipt = read_json(directory / f"{seed}.json", qualification["qualification_sha256"][str(seed)])
        require(receipt["seed"] == seed and receipt["cursor"] == receipt["selected"] == 1503,
                f"#550 seed {seed}: not the registered fixed step")
        roles = receipt["role_identity"]
        endpoint = receipt["source_endpoint"]
        require(set(roles) == set(endpoint) == set(SCENES), f"#550 seed {seed}: scene coverage")
        seed_counts = {}
        supports = {}
        for scene, (size, train_n, val_n) in SCENES.items():
            require(set(roles[scene]) == set(endpoint[scene]) == {"train", "val"},
                    f"#550 seed {seed}/{scene}: role coverage")
            seed_counts[scene] = {}
            supports[scene] = {}
            for role, total in (("train", train_n), ("val", val_n)):
                where = f"#550 {seed}/{scene}/{role}"
                data = counts(endpoint[scene][role], size, where)
                identity = roles[scene][role]
                require(set(identity) == {"n", "ids_sha256", "labels_sha256"}
                        and integer(identity["n"], total) and sum(data[0]) == total
                        and digest(identity["ids_sha256"]) and digest(identity["labels_sha256"]),
                        f"{where}: role identity or denominator")
                seed_counts[scene][role] = data
                supports[scene][role] = data[0]
        if first_roles is None:
            first_roles, first_supports = roles, supports
        require(roles == first_roles and supports == first_supports,
                f"#550 seed {seed}: split/denominator differs across model seeds")
        baseline[seed] = {
            "counts": seed_counts, "roles": roles,
            "matrices": {scene: {role: endpoint[scene][role]["confusion"] for role in ("train", "val")}
                         for scene in SCENES},
            "raw1503_sha256": receipt["input_artifacts"]["state-001503.pt"],
            "schedule_prefix_sha256": receipt["historical_schedule_sha256"],
            "extension_task_counts": receipt["extension_task_counts"],
        }
    compared = crosscheck_source_csv(read_pinned(class_table, CLASSES_PIN), baseline)
    return baseline, compared


def near(value, expected, where):
    require(type(value) in (float, int) and math.isclose(value, expected, rel_tol=0, abs_tol=1e-10),
            f"{where}: published value differs from integer recount")


def check_replay(replay, producer, baseline):
    require(replay["code"] == producer and replay["launch"] == LAUNCH and replay["prepared"] == PREPARED,
            "replay review has different code, launch or prepared manifest")
    require(replay["seeds"] == list(SEEDS) and set(replay["cases"]) == {str(seed) for seed in SEEDS},
            "replay review seed coverage")
    require(integer(replay["replay_updates"], 90) and integer(replay["test_labels_read"], 0)
            and integer(replay["query_labels_read"], 0), "replay review budget or role reads")
    result = {}
    for seed in SEEDS:
        case = replay["cases"][str(seed)]
        board = case["receipt"]
        where = f"seed {seed} historical replay"
        require(integer(board["seed"], seed) and board["step_range"] == [1473, 1503]
                and integer(board["updates"], 30), f"{where}: incorrect replay range or updates")
        require(board["structural_pass"] is True and board["finite_state"] is True,
                f"{where}: reviewed structural/finite checks did not pass")
        require(digest(case["packet_sha256"]) and digest(board["archived_early_sha256"])
                and board["historical_target_sha256"] == baseline[seed]["raw1503_sha256"]
                and board["schedule_sha256"] == baseline[seed]["schedule_prefix_sha256"],
                f"{where}: did not bind the frozen archive or schedule")
        order = board["task_order"]
        require(len(order) == 30 and all(len(row) == 2 and integer(row[0], step) and row[1] in SCENES
                                        for row, step in zip(order, range(1474, 1504))),
                f"{where}: inconsistent committed task ledger")
        require(set(board["state_exact"]) == {"model", "optimizer", "scheduler", "rng"}
                and all(type(value) is bool for value in board["state_exact"].values())
                and all(type(value) is bool for value in board["rng_equal"].values())
                and bool(board["rng_equal"]), f"{where}: missing replay equality disclosures")
        for key in ("model_difference", "optimizer_difference"):
            require(integer(board[key]["unequal_discrete"], 0), f"{where}: {key} discrete mismatch")
        decisions = board["decisions"]
        require(set(decisions) == set(SCENES), f"{where}: decision scene coverage")
        changes = 0
        for scene, (size, train_n, val_n) in SCENES.items():
            require(set(decisions[scene]) == {"train", "val"}, f"{where}/{scene}: decision role coverage")
            for role, n in (("train", train_n), ("val", val_n)):
                row = decisions[scene][role]
                flips = row["decision_changes"]
                require(integer(row["points"], n) and type(flips) is int and 0 <= flips <= n
                        and len(row["recall_delta_pp"]) == size, f"{where}/{scene}/{role}: decision evidence")
                changes += flips
        require(integer(board["decision_changes"], changes), f"{where}: aggregate decision changes mismatch")
        result[seed] = {
            "updates": board["updates"], "structural_pass": True, "decision_changes": changes,
            "validation_decision_changes": {scene: decisions[scene]["val"]["decision_changes"] for scene in SCENES},
            "state_exact": board["state_exact"], "rng_equal": board["rng_equal"],
            "model_difference": board["model_difference"], "optimizer_difference": board["optimizer_difference"],
        }
    return result


def check_readout(case, source, seed):
    train = case["train_readout"]
    expected_events = list(range(1533, 1804, 30))
    require(integer(train["first_step"], 1504) and integer(train["stop_step"], 1803)
            and [event["step"] for event in train["validation"]] == expected_events
            and train["task_counts"] == source["extension_task_counts"]
            and all(type(value) is int for value in train["task_counts"].values()),
            f"seed {seed}: wrong extension step range, task counts or validation schedule")
    require(all(type(event[key]) in (float, int) and math.isfinite(event[key])
                for event in train["validation"] for key in ("macro_oa", "val_loss")),
            f"seed {seed}: invalid validation trajectory")
    best = train["first_maximum"]
    require(type(best) is int and best in [1503, *expected_events], f"seed {seed}: invalid rolling best step")
    require(integer(case["training_updates_in_analysis"], 0)
            and integer(case["source_forwards"], 3) and integer(case["target_repeat_forwards"], 6),
            f"seed {seed}: wrong endpoint readout updates or check forwards")
    require(type(train["invocations"]) is int and train["invocations"] >= 1,
            f"seed {seed}: missing committed training invocation count")
    for key in ("fixed_raw_sha256", "fixed_calibrated_sha256", "committed_training_sha256",
                "decision_packet_sha256"):
        require(digest(case[key]), f"seed {seed}: missing state/readout fingerprint {key}")
    require(case["source_sha256"] == source["raw1503_sha256"], f"seed {seed}: incorrect original 1503 state")


def check_endpoint_claims(claim, support, correct, where):
    recalls = [Fraction(100 * c, n) for n, c in zip(support, correct)]
    near(claim["oa"], Fraction(100 * sum(correct), sum(support)), where + "/OA")
    near(claim["aa"], mean(recalls), where + "/AA")
    require(len(claim["recall"]) == len(recalls), f"{where}: incomplete recall claim")
    for class_id, (published, expected) in enumerate(zip(claim["recall"], recalls), 1):
        near(published, expected, f"{where}/class-{class_id}")


def load_candidate(path, pin, replay_path, replay_pin, producer, baseline):
    receipt = read_json(path, pin)
    replay = read_json(replay_path, replay_pin)
    require(digest(producer, 40) and receipt["code"] == producer, "producer commit mismatch")
    require(receipt["launch"] == LAUNCH and receipt["prepared"] == PREPARED,
            "frozen launch or prepared manifest mismatch")
    require(receipt["review_sha256"] == replay_pin, "fixed endpoint and approved replay pins differ")
    require(receipt["optimizer_steps_per_arm"] == [1503, 1803]
            and integer(receipt["inference_forwards_per_scene_per_arm"], 1),
            "expected fixed 1503→1803 single-forward endpoints")
    for key, value in (("historical_replay_updates", 90), ("extension_updates", 900),
                       ("test_labels_read", 0), ("query_labels_read", 0)):
        require(integer(receipt[key], value), f"incorrect campaign budget/scope field {key}")
    env = receipt["eval_environment"]
    require(integer(env["threads"], 2) and env["deterministic"] is True
            and env["cudnn_tf32"] is True and env["matmul_tf32"] is False,
            "endpoint evaluation is not the registered NUM-2 receipt")
    cases = receipt["rows"]
    require([case["seed"] for case in cases] == list(SEEDS)
            and all(type(case["seed"]) is int for case in cases), "expected exactly three ordered model seeds")
    require(set(receipt["train_counts"]) == set(SCENES), "training support scene coverage")
    replay_results = check_replay(replay, producer, baseline)
    candidate = {}
    for case in cases:
        seed = case["seed"]
        source = baseline[seed]
        check_readout(case, source, seed)
        arms = ("step1503", "step1803")
        stability = ("source_stability", "stability")
        require(all(set(case[key]) == set(SCENES) for key in (*arms, *stability)),
                f"seed {seed}: incomplete endpoint/stability scene coverage")
        result = {}
        for scene, (size, _, _) in SCENES.items():
            require(receipt["train_counts"][scene] == list(source["counts"][scene]["train"][0])
                    and all(type(value) is int for value in receipt["train_counts"][scene]),
                    f"seed {seed}/{scene}: frozen training denominators differ")
            for arm, repeated in zip(arms, stability):
                where = f"seed {seed}/{scene}/{arm}"
                require(set(case[arm][scene]) == {"train", "val"}
                        and set(case[repeated][scene]) == {"train", "val"}, f"{where}: role coverage")
                for role in ("train", "val"):
                    claim = case[arm][scene][role]
                    require("confusion" in claim, f"{where}/{role}: missing native confusion")
                    support, correct = counts(claim, size, where + "/" + role)
                    require(support == source["counts"][scene][role][0],
                            f"{where}/{role}: class denominators differ")
                    proof = case[repeated][scene][role]
                    require(integer(proof["points"], sum(support)) and integer(proof["decision_changes"], 0),
                            f"{where}/{role}: repeated fixed decisions changed or are unverified")
                    if arm == "step1503":
                        require((support, correct) == source["counts"][scene][role],
                                f"{where}/{role}: original counts disagree with the historical endpoint")
                        require(claim["confusion"] == source["matrices"][scene][role],
                                f"{where}/{role}: original confusion disagrees with #550")
                    elif role == "val":
                        result[scene] = (support, correct)
                    check_endpoint_claims(claim, support, correct, where + "/" + role)
        candidate[seed] = result
    return candidate, receipt, replay_results


def distribution(before, after):
    delta = [right - left for left, right in zip(before, after)]
    result = {}
    for label, values in (("source", before), ("candidate", after), ("delta", delta)):
        result[f"{label}_mean"] = float(mean(values))
        result[f"{label}_sample_sd"] = stdev(map(float, values))
    result["delta_mean_exact_pp"] = str(mean(delta))
    return result


def contrast(before, after, floor, strict=False):
    delta = mean(after) - mean(before)
    return {
        "delta_pp": float(delta), "delta_exact_pp": str(delta),
        "floor_pp": float(floor), "strict": strict, "passed": delta > floor if strict else delta >= floor,
    }


def pair(before, after):
    return {"source_percent": float(before), "candidate_percent": float(after), "delta_pp": float(after - before)}


def compare(baseline, candidate):
    scenes, classes = [], []
    scene_groups, class_groups = {}, {}
    macro = {seed: {"source": [], "candidate": []} for seed in SEEDS}
    for scene in SCENES:
        scene_groups[scene] = {"oa": ([], []), "aa": ([], [])}
        for seed in SEEDS:
            source = baseline[seed]["counts"][scene]
            supports, source_correct = source["val"]
            _, candidate_correct = candidate[seed][scene]
            train_supports, _ = source["train"]
            source_recalls = [Fraction(100 * correct, n) for n, correct in zip(supports, source_correct)]
            candidate_recalls = [Fraction(100 * correct, n) for n, correct in zip(supports, candidate_correct)]
            scene_row = {"seed": seed, "scene": scene, "n": sum(supports), "train_n": sum(train_supports),
                         "source_correct": sum(source_correct), "candidate_correct": sum(candidate_correct),
                         "delta_correct": sum(candidate_correct) - sum(source_correct)}
            for label, before, after in (
                ("oa", Fraction(100 * sum(source_correct), sum(supports)),
                 Fraction(100 * sum(candidate_correct), sum(supports))),
                ("aa", mean(source_recalls), mean(candidate_recalls)),
            ):
                scene_groups[scene][label][0].append(before)
                scene_groups[scene][label][1].append(after)
                scene_row.update({f"{label}_{key}": value for key, value in pair(before, after).items()})
                if label == "oa":
                    macro[seed]["source"].append(before)
                    macro[seed]["candidate"].append(after)
            scenes.append(scene_row)
            for idx, (before, after) in enumerate(zip(source_recalls, candidate_recalls)):
                class_id = idx + 1
                group = class_groups.setdefault((scene, class_id), {
                    "scene": scene, "class_id": class_id, "n": supports[idx], "train_n": train_supports[idx],
                    "source": [], "candidate": [], "delta_correct_by_seed": [],
                })
                c0, c1 = source_correct[idx], candidate_correct[idx]
                group["source"].append(before)
                group["candidate"].append(after)
                group["delta_correct_by_seed"].append(c1 - c0)
                classes.append({
                    "seed": seed, "scene": scene, "class_id": class_id, "train_n": train_supports[idx],
                    "n": supports[idx], "source_correct": c0, "candidate_correct": c1,
                    "delta_correct": c1 - c0, **pair(before, after),
                })
    macro_source = [mean(macro[seed]["source"]) for seed in SEEDS]
    macro_candidate = [mean(macro[seed]["candidate"]) for seed in SEEDS]
    positive_seeds = [seed for seed, x, y in zip(SEEDS, macro_source, macro_candidate) if y > x]
    checks = {
        "macro_mean_gain": contrast(macro_source, macro_candidate, 0, strict=True),
        "improving_seeds": {"seeds": positive_seeds, "required": 2, "passed": len(positive_seeds) >= 2},
        "scene_aa": {scene: contrast(*group["aa"], AA_AND_HONGHU_OA_FLOOR)
                     for scene, group in scene_groups.items()},
        "honghu_oa": contrast(*scene_groups[HONGHU]["oa"], AA_AND_HONGHU_OA_FLOOR),
        "rare_class_recall": [],
    }
    class_means = []
    for group in class_groups.values():
        before, after = group["source"], group["candidate"]
        row = {key: group[key] for key in ("scene", "class_id", "n", "train_n")}
        deltas = group["delta_correct_by_seed"]
        row.update(distribution(before, after))
        row["delta_correct_seed64"], row["delta_correct_seed512"], row["delta_correct_seed2048"] = deltas
        row["delta_correct_across_seed_runs"] = sum(deltas)
        row["rare"] = row["train_n"] <= 25
        class_means.append(row)
        if row["rare"]:
            checks["rare_class_recall"].append({
                **{key: row[key] for key in ("scene", "class_id", "n", "train_n")},
                **contrast(before, after, RARE_RECALL_FLOOR),
            })
    admitted = (checks["macro_mean_gain"]["passed"] and checks["improving_seeds"]["passed"]
                and checks["honghu_oa"]["passed"] and all(row["passed"] for row in checks["scene_aa"].values())
                and all(row["passed"] for row in checks["rare_class_recall"]))
    summary = {
        "scope": "fixed fused validation, shared train/validation partition, three model seeds",
        "admitted": admitted, "checks": checks, "seeds": SEEDS,
        "macro_oa": {**distribution(macro_source, macro_candidate),
                     "by_seed": [{"seed": seed, **pair(x, y)}
                                 for seed, x, y in zip(SEEDS, macro_source, macro_candidate)]},
        "scene_means": {scene: {metric: distribution(*values) for metric, values in group.items()}
                        for scene, group in scene_groups.items()},
        "macro_oa_contributions": contributions(scene_groups),
    }
    return summary, scenes, classes, class_means


def contributions(groups):
    by_scene = {
        scene: [(right - left) / len(SCENES) for left, right in zip(*group["oa"])]
        for scene, group in groups.items()
    }

    def decompose(scene_values):
        honghu = scene_values[HONGHU]
        others = sum(value for scene, value in scene_values.items() if scene != HONGHU)
        total = honghu + others
        return {
            "scene_contribution_pp": {scene: float(value) for scene, value in scene_values.items()},
            "other_two_scenes_pp": float(others), "macro_delta_pp": float(total),
            "macro_delta_exact_pp": str(total),
            "other_scenes_oppose_honghu": honghu * others < 0,
            "honghu_gain_fully_offset": honghu > 0 and total <= 0,
            "honghu_loss_fully_offset": honghu < 0 and total >= 0,
        }

    return {
        "mean": decompose({scene: mean(values) for scene, values in by_scene.items()}),
        "by_seed": [{"seed": seed, **decompose({scene: values[idx] for scene, values in by_scene.items()})}
                    for idx, seed in enumerate(SEEDS)],
    }


def check_campaign_claims(decision, summary, scenes, classes):
    macro = summary["macro_oa"]
    claims = decision["seed_macro_oa"]
    require(set(claims) == {"step1503", "step1803"} and all(len(row) == 3 for row in claims.values())
            and len(decision["paired_delta_pp"]) == 3, "campaign macro coverage")
    for idx, row in enumerate(macro["by_seed"]):
        for published, expected in ((claims["step1503"][idx], row["source_percent"]),
                                    (claims["step1803"][idx], row["candidate_percent"]),
                                    (decision["paired_delta_pp"][idx], row["delta_pp"])):
            near(published, expected, f"seed {row['seed']}/macro OA")
    near(decision["mean_delta_pp"], macro["delta_mean"], "mean macro OA gain")
    near(decision["sample_sd_pp"], macro["delta_sample_sd"], "sample SD of macro OA gain")
    deltas = decision["per_scene_deltas_pp"]
    require(set(deltas) == set(SCENES), "campaign paired scene coverage")
    for scene, (size, _, _) in SCENES.items():
        group = deltas[scene]
        for metric in ("oa", "aa"):
            expected = [row[f"{metric}_delta_pp"] for row in scenes if row["scene"] == scene]
            require(len(group[metric]) == len(expected), f"{scene}: incomplete paired {metric} claim")
            for before, after in zip(group[metric], expected):
                near(before, after, f"{scene}/paired {metric}")
        require(len(group["recall"]) == len(SEEDS), f"{scene}: paired recall seed coverage")
        for idx, seed in enumerate(SEEDS):
            expected = [row["delta_pp"] for row in classes if row["scene"] == scene and row["seed"] == seed]
            require(len(group["recall"][idx]) == size, f"{scene}: paired recall class coverage")
            for class_id, (before, after) in enumerate(zip(group["recall"][idx], expected), 1):
                near(before, after, f"{scene}/{seed}/paired class-{class_id}")
    checks = summary["checks"]
    gates = {
        "positive_mean": checks["macro_mean_gain"]["passed"],
        "positive_seeds": checks["improving_seeds"]["passed"],
        f"{HONGHU}/oa": checks["honghu_oa"]["passed"],
        **{f"{scene}/aa": row["passed"] for scene, row in checks["scene_aa"].items()},
        **{f"{row['scene']}/class-{row['class_id']}": row["passed"] for row in checks["rare_class_recall"]},
    }
    disagreements = [key for key, value in gates.items() if decision["gates"].get(key) is not value]
    disagreements.extend(sorted(set(decision["gates"]) - set(gates)))
    return {"disagreeing_gates": disagreements,
            "admission_matches": decision["admitted"] is summary["admitted"]}


def baseline_summary(baseline, compared):
    rows = []
    for seed, case in baseline.items():
        oas = []
        for scene in SCENES:
            n, correct = case["counts"][scene]["val"]
            oas.append(Fraction(100 * sum(correct), sum(n)))
        rows.append(mean(oas))
    return {
        "source": "fixed step 1503 validation only",
        "qualification_summary_sha256": QUALIFICATION_PIN,
        "historical_cross_table_sha256": CLASSES_PIN,
        "matched_source_class_rows": compared,
        "macro_oa_by_seed": dict(zip(SEEDS, map(float, rows))),
        "macro_oa_mean": float(mean(rows)),
        "macro_oa_sample_sd": stdev(map(float, rows)),
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", required=True, type=Path, help="#550 receipt directory")
    parser.add_argument("--historical-class-csv", required=True, type=Path, help="#548 class-recall.csv")
    parser.add_argument("--candidate", type=Path, help="pinned, development-only candidate receipt")
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--replay-review", type=Path, help="separately reviewed replay receipt referenced by candidate")
    parser.add_argument("--replay-review-sha256")
    parser.add_argument("--producer-commit")
    parser.add_argument("--output", type=Path, help="new output directory for the complete comparison")
    args = parser.parse_args(argv)
    pin_args = (args.candidate_sha256, args.replay_review, args.replay_review_sha256,
                args.producer_commit, args.output)
    if args.candidate:
        if not all(pin_args):
            parser.error("--candidate requires both pins, --replay-review, --producer-commit and --output")
    elif any(pin_args):
        parser.error("candidate pins and --output require --candidate")
    try:
        baseline, compared = load_baseline(args.qualification, args.historical_class_csv)
        reference = baseline_summary(baseline, compared)
        if args.candidate is None:
            print(json.dumps(reference, indent=2))
            return 0
        candidate, receipt, replay = load_candidate(
            args.candidate, args.candidate_sha256, args.replay_review, args.replay_review_sha256,
            args.producer_commit, baseline,
        )
        summary, scenes, classes, class_means = compare(baseline, candidate)
        claims = check_campaign_claims(receipt["decision"], summary, scenes, classes)
        summary.update({
            "source_crosscheck": reference,
            "producer_commit": receipt["code"],
            "candidate_receipt_sha256": args.candidate_sha256,
            "replay_review_sha256": args.replay_review_sha256,
            "prepared_manifest_sha256": receipt["prepared"],
            "historical_role_identity": baseline[SEEDS[0]]["roles"],
            "published_gate_crosscheck": claims,
            "eval_environment": receipt["eval_environment"],
            "budget": {
                "historical_replay_updates": receipt["historical_replay_updates"],
                "new_committed_optimizer_updates": receipt["extension_updates"],
                "completed_reentry_optimizer_updates": None,
                "uncommitted_optimizer_updates": None,
                "source_deploy_forwards_per_seed_scene": 1, "candidate_deploy_forwards_per_seed_scene": 1,
                "test_label_reads": receipt["test_labels_read"], "query_label_reads": receipt["query_labels_read"],
                "per_seed": {
                    row["seed"]: {"replay_updates": replay[row["seed"]]["updates"],
                                  "new_committed_optimizer_updates": sum(row["train_readout"]["task_counts"].values()),
                                  "update_bearing_extension_invocations": row["train_readout"]["invocations"],
                                  "readout_analysis_optimizer_updates": row["training_updates_in_analysis"],
                                  "reference_readout_forwards": row["source_forwards"],
                                  "candidate_repeat_check_forwards": row["target_repeat_forwards"]}
                    for row in receipt["rows"]
                },
            },
            "historical_replay_checks": replay,
            "rolling_best_step_excluded_from_comparison": {
                row["seed"]: row["train_readout"]["first_maximum"] for row in receipt["rows"]
            },
        })
        args.output.mkdir()
        write_csv(args.output / "scenes.csv", scenes)
        write_csv(args.output / "classes.csv", classes)
        write_csv(args.output / "class-means.csv", class_means)
        with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        print(json.dumps(summary, indent=2))
        return 3 if claims["disagreeing_gates"] or not claims["admission_matches"] else 0
    except (OSError, TypeError, ValueError, KeyError, IndexError) as exc:
        print(f"Evidence incomplete or invalid: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
