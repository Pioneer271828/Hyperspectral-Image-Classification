"""Read published result receipts and compare only registered, fully bound pairs."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean, stdev, variance
import sys
from tempfile import TemporaryDirectory

from evaluation import wp12_classification_review as joint
from evaluation import wp12_release_results as legacy
from evaluation.classification_metrics import class_order, metrics_from_confusion
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code, write_json


PINS = {
    "light.json": "819ff966fe9e44ed0819e0421cf6f92d16f8f40736943fd594c144104abaab9b",
    "m4-checkpoint-links.json": "1d6f3512e0c50910d953206c67d79a352e2291ba1975eeed12a3807bd453354f",
    "native-cases.json": "0d71ead6e4d75e48327df4c3cd5d5f5bae7cdacdfe8701f76e9b46241335688a",
    "native-receipt.json": "8d9989070e91cbc5f4c83331b5df70215f1dfa3bc23fb50f6c3ad6e4ee8d9cda",
    "wp07.json": "08ff511a44732e7ec550cab6cb2d1883e1505ed8b50a051abf94733222af5bd1",
    "spatial.json": "ac2662450cd0ec5bde486815ab73eaeae4cdc699be4725c179a61e3f575d98cf",
    "spatial-comparison.json": "2ab088785bff14e50c6a4c1b16805a534fdf873d74513651e0707a32c8391b35",
    "spatial-receipt.json": "8f36de25dc106382265206c36435fc0ce594783aeeb7d9e660b6f90de86d42e5",
    "fixed-graph.json": "56faba27b8997fbfc70d21909c3606f2e7d818139581bc4f5eb4cfd68e43cf10",
    "donor.json": "a6653b908aaad44bdfdcffee4e8f931af6e66e625d3c74ad8fc6d2ef57cf2d50",
    "synthetic.json": "4d4ac2070dde05076fee2881fab5248e885feb02748a6084426cfc38d52626f2",
    "known-rejection.json": "df18844546ddab6c425ea4d0b16b9122db1980a35cfb0688064d81b488ca3c95",
    "fp32.json": "558fef998c2978e4441213a1939b0cea6d525aec0208da1ca0e79fd69e7b1cfc",
    "fp32-warm.json": "219cd6a26fe4264647129b438eb9821a4f7fa8bb443b7906bf1ec965b91a816b",
    "fp32-stream.json": "11e17a0dde42b68954a982f5facbf0465f9be54f76f4cfcf23a65c2e0cf28ef1",
}
P4_FRONT_BN_PRODUCER = "541c8d03078c283b345c324a0aa6ecdb6acd20b7"
P4_FRONT_BN_PINS = {
    "confirmation.json": "90603ef53ae373c566a2012cb6f6c2886c50fa3a8d175fc0c8de8f64ae930e7c",
    "cli-replay.json": "3d8b3815377287c840459da1d7808342772a479a34d9aa750dcf4150ffc53655",
    "synthetic-cuda.json": "c303e4f6797b43927bffbaed408c9635e40ac202d8c1ef455c5e125871ba7e9f",
}
HEADS = ("fused", "graph", "cnn")
SCENES = joint.SCENES
SEEDS = tuple(joint.SEEDS)
M4 = "m4_supervision_factorial_full_v1"
FINAL_ROLE = "historical_authorized_joint_aggregate"
PAIR_AXES = (
    "protocol", "split", "scene", "seed", "class_ids", "role", "actual_updates",
    "selection", "head", "view", "precision", "weight_family",
)
require = legacy.require


def load(root, name, pin=None):
    path = root / name
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
            f"Missing or unapproved receipt location: {name}")
    require(hash_file(path) == (PINS[name] if pin is None else pin), f"Receipt digest changed: {name}")
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    return json.loads(path.read_bytes())


def describe(values):
    values = list(values)
    complete = bool(values) and all(value is not None for value in values)
    return dict(values=values, n=len(values), mean=fmean(values) if complete else None,
                sample_sd=stdev(values) if complete and len(values) > 1 else None,
                sample_variance=variance(values) if complete and len(values) > 1 else None)


def count_metrics(axis, counts, *, kappa=None, macro_f1=None):
    axis = class_order(axis)
    counts = list(counts)
    require(len(counts) == len(axis) and all(type(n) is int and type(k) is int and 0 <= k <= n
                                           for n, k in counts), "Invalid class counts")
    recalls = [k / n if n else None for n, k in counts]
    supported = [value for value in recalls if value is not None]
    total = sum(n for n, _ in counts)
    correct = sum(k for _, k in counts)
    return dict(n=total, correct=correct, oa=correct / total if total else None,
                aa=fmean(supported) if len(supported) == len(axis) else None,
                aa_supported=fmean(supported) if supported else None, kappa=kappa, macro_f1=macro_f1,
                classes=[dict(class_id=cls, n=n, correct=k, recall=value)
                         for cls, (n, k), value in zip(axis, counts, recalls, strict=True)])


def from_confusion(matrix, axis):
    original = metrics_from_confusion(matrix, axis)
    return count_metrics(axis, [(entry["support"], matrix[i][i]) for i, entry in enumerate(original["per_class"])],
                         kappa=original["kappa"], macro_f1=original["macro_f1_full"])


def equivalent(value, archived):
    return value is archived is None or (None not in (value, archived) and
                                         math.isclose(value, archived, rel_tol=0, abs_tol=1e-12))


def present(value):
    return value is not None and value != ""


def strict_pair(candidate, reference, allowed):
    """Admit registered arms with the same measured population and trained budget."""
    require((candidate["arm"], reference["arm"]) in allowed and candidate["arm"] != reference["arm"],
            "Unregistered comparison arms")
    require(all(present(candidate[k]) and candidate[k] == reference[k] for k in PAIR_AXES),
            "Missing or different protocol, split, seed, class, role, step, head, view or weight family")
    require(candidate["weight"] is not None and reference["weight"] is not None, "Missing checkpoint identity")
    left, right = candidate["metrics"], reference["metrics"]
    require(left["n"] > 0 and left["n"] == right["n"], "Different or empty scoring population")
    changes = []
    for a, b in zip(left["classes"], right["classes"], strict=True):
        require((a["class_id"], a["n"]) == (b["class_id"], b["n"]), "Different class denominators")
        changes.append(dict(class_id=a["class_id"], n=a["n"], candidate_correct=a["correct"],
                            reference_correct=b["correct"], recall_delta=a["recall"]-b["recall"] if a["n"] else None))
    return dict(scene=candidate["scene"], seed=candidate["seed"], head=candidate["head"],
                n=left["n"], candidate_weight=candidate["weight"], reference_weight=reference["weight"],
                oa_delta=left["oa"]-right["oa"],
                aa_delta=left["aa"]-right["aa"] if None not in (left["aa"], right["aa"]) else None,
                classes=changes)


def joint_factorial(runs, receipts):
    # The existing reviewer first revalidates the historical all-arm archive, its aggregate and protections.
    data = joint.complete_factorial(runs)
    plan = legacy.document(runs, joint.pin(runs, "launch"))
    linked = load(receipts, "m4-checkpoint-links.json")
    splits = {Path(name).name: sha for name, sha in plan["inputs"].items() if name.endswith("-split.json")}
    rows = []
    selection = data["policy"]
    raw_audit = legacy.document(runs, joint.pin(runs, "audit"))
    verified = {}
    for case, audit in raw_audit["training_reviews"].items():
        review = legacy.document(runs, dict(path=str(runs / f"m4s2-issue135-full01/reviews/{case}.json"),
                                          sha256=linked[case]["receipt_sha256"]))
        require(review["selected_step"] == audit["selected_step"] and review["updates"] == audit["updates"]
                and review["artifacts"]["primary.pt"] == linked[case]["weights"]
                and review["artifacts"][f"state-{review['selected_step']:06d}.pt"] == linked[case]["selected_precursor"],
                "Selected checkpoint differs")
        verified[case] = review
    for item in data["saved_heads"]:
        scene, seed, precision = (item[k] for k in ("scene", "seed", "precision"))
        arm = f"{item['mode']}-{item['supervision']}"
        case = f"{arm}-{seed}"
        review = verified[case]
        axis = list(range(1, SCENES[scene] + 1))
        for head, values in item["heads"].items():
            metrics = from_confusion(values["confusion_matrix"], axis)
            rows.append(dict(protocol=M4, split=splits[f"{scene}-split.json"], class_ids=axis, scene=scene,
                seed=seed, support_seed=64, role=FINAL_ROLE, actual_updates=review["updates"],
                selected_step=review["selected_step"], selection=selection, head=head, view="full",
                precision=precision, weight_family="registered_m4s2_joint_factorial", weight=linked[case]["weights"],
                precursor_weight=linked[case]["selected_precursor"], arm=arm, metrics=metrics))
    require(len(rows) == 144, "Incomplete joint factorial")
    arms = ["-".join(arm) for arm in joint.ARMS]
    pick = {(row["arm"], row["scene"], row["seed"], row["precision"]): row for row in rows if row["head"] == "fused"}
    pairs = []
    # The approved primary protections are the two adjacent factorial controls. Retain the baseline as descriptive.
    registered = {(arms[-1], control) for control in arms[:-1]}
    rankings = {}
    for precision in ("fp32", "fp64"):
        order = []
        for arm in arms:
            scenes = {scene:{metric:describe(100 * pick[arm, scene, seed, precision]["metrics"][metric]
                                            for seed in SEEDS) for metric in ("oa", "aa")} for scene in SCENES}
            order.append(dict(arm=arm, scenes=scenes, **describe(100 * fmean(
                pick[arm, scene, seed, precision]["metrics"]["oa"] for scene in SCENES) for seed in SEEDS)))
        rankings[precision] = sorted(order, key=lambda row: -row["mean"])
        for candidate, control in sorted(registered):
            cells = [strict_pair(pick[candidate, scene, seed, precision], pick[control, scene, seed, precision], registered)
                     for scene, seed in product(SCENES, SEEDS)]
            delta = describe(100 * fmean(c["oa_delta"] for c in cells if c["seed"] == seed) for seed in SEEDS)
            pairs.append(dict(candidate=candidate, reference=control, precision=precision, cells=cells,
                              macro_oa_delta_pp=delta, comparison="descriptive_baseline" if control == arms[0] else
                              "registered_primary_protection"))
    return rows, dict(rank_by_precision=rankings, paired=pairs, original_class_protection=data["classes"])


def lightweight(receipts):
    record = load(receipts, "light.json")
    require(record["cases"] == 54 and record["optimizer_updates"] == 0 and record["support_seed_repetitions"] == 1,
            "Wrong lightweight formal aggregate")
    for item in record["primary"] + record["descriptive"]:
        old = item["equal_mode_equal_scene_fused_oa_delta_pp"]
        current = describe(old["seed_values"])
        require(tuple(old["seeds"]) == SEEDS and math.isclose(current["mean"], old["mean"], abs_tol=1e-12)
                and math.isclose(current["sample_sd"], old["sample_sd"], abs_tol=1e-12), "Lightweight aggregate changed")
        item["macro_delta_recount"] = current
    return dict(protocol="WP03_Issue505_formal_predeclared_K10_V5", split=record["plan_sha256"],
                role="historical_formal_aggregate_only", head="fused", class_ids={s:list(range(1,n+1)) for s,n in SCENES.items()},
                actual_updates_per_case=1500, published_cases=54, full_accuracy=None, class_rows=None,
                case_weight_ids=None, seed_pairs=record["primary"], descriptive=record["descriptive"],
                formal_receipt=record["formal_receipt_sha256"])


def native_results(receipts):
    baseline = load(receipts, "native-receipt.json")
    cases = load(receipts, "native-cases.json")
    require(len(cases) == 240 and baseline["files"]["cases.json"] == PINS["native-cases.json"],
            "Native review custody differs")
    rows = []
    for case in cases:
        for head, saved in case["heads"].items():
            metrics = from_confusion(saved["confusion_matrix"], saved["class_ids"])
            for field in ("oa", "aa_supported"):
                original = saved["oa" if field == "oa" else "aa"]
                value = metrics[field]
                require(equivalent(value, original), "Published native score changed")
            rows.append(dict(source=case["source"], protocol=case["protocol"], split=None,
                scene=case["scene"], seed=case["seed"], support=case["support"], role=case["role"],
                selected_step=None, actual_updates=None, endpoint=case["endpoint"],
                head=head, weight=case["model"], arm=case["arm"], method=case["method"], view=case["band"],
                class_ids=saved["class_ids"], metrics=metrics, cost=case["cost"]))
    return rows, baseline["coverage"]


def wp07(receipts):
    record = load(receipts, "wp07.json")
    require((record["original_cases"], record["same_endpoint_cost_views"], record["radius_scale16_cases"])
            == (114, 228, 6) and record["current_query_reads"] == record["current_optimizer_updates"] == 0,
            "WP07 parent cohort does not match archived exposure")
    tables = {name: load(receipts, name, record["files"][name]) for name in (
        "scale100-precision-cost.csv", "scale100-classes.csv", "scale100-condition-summary.csv",
        "scale100-condition-class-pairs.csv", "scale100-condition-historical-training-arm-reference.csv",
        "scale16-paired-heads.csv", "scale16-paired-classes.csv")}
    source = load(receipts, "wp07-source-manifest.json", record["sources"]["accuracy"])
    checkpoints = load(receipts, "accuracy-checkpoints.csv", source["files"]["accuracy-checkpoints.csv"]["sha256"])
    trained = {r["checkpoint_sha256"]: r for r in checkpoints}
    require(len(trained) == len(checkpoints) == 114, "Incomplete original training budget roster")
    axes = ("scene", "seed", "variant", "factor", "graph_scale", "step", "state", "band",
            "data_protocol", "population", "backend", "device", "checkpoint", "role", "head")
    key = lambda row: tuple(row[k] for k in axes)
    classes = defaultdict(dict)
    for line in tables["scale100-classes.csv"]:
        i = int(line["class_id"])
        require(i not in classes[key(line)], "Duplicate WP07 class")
        classes[key(line)][i] = int(line["n"]), int(line["correct"])
    rows = []
    for row in tables["scale100-precision-cost.csv"]:
        axis = list(range(1, SCENES[row["scene"]]+1))
        counts = classes.pop(key(row))
        fit = trained[row["checkpoint"]]
        require(all(fit[a] == row[b] for a,b in (("scene","scene"), ("model_seed","seed"), ("factor","factor"),
                ("arm","variant"), ("selected_step","step"), ("data_role","role"),
                ("selected_weights_sha256","state"))) and fit["K"] == fit["validation_points_per_class"] == "5"
                and fit["completed_resume_updates"] == "0", "WP07 training, population or model identity changed")
        require(set(counts) == set(axis), "Foreign WP07 class axis")
        metrics = count_metrics(axis, [counts[i] for i in axis])
        require(metrics["n"] == int(row["n"]) and metrics["correct"] == int(row["correct"])
                and math.isclose(metrics["oa"], float(row["oa"]), abs_tol=1e-12)
                and math.isclose(metrics["aa"], float(row["aa"]), abs_tol=1e-12), "WP07 aggregate differs from saved counts")
        rows.append(dict(protocol=row["data_protocol"], split=row["population"], role=row["role"], scene=row["scene"],
            seed=int(row["seed"]), class_ids=axis, selected_step=int(row["step"]), actual_updates=int(fit["steps"]),
            head=row["head"], weight=row["checkpoint"], state=row["state"], view=row["band"], arm=row["variant"],
            graph_scale=int(row["graph_scale"]), factor=int(row["factor"]), metrics=metrics,
            cost=dict(scope=row["boundary"], device=row["device"], repeats=int(row["repeats"]),
                      timed_blocks=int(row["timed_blocks"]), p50_ms=float(row["p50_ms"]), p95_ms=float(row["p95_ms"]))))
    require(not classes and len(rows) == 684 and len({row["weight"] for row in rows}) == 114,
            "Coverage missing or a case counted twice")
    # The radius producer binds the actual 62 updates and archived common-state run; re-count its paired outputs.
    pairs = tables["scale16-paired-heads.csv"]
    class_pairs = tables["scale16-paired-classes.csv"]
    for row in pairs:
        matching = [c for c in class_pairs if all(c[k] == row[k] for k in ("seed", "band", "head"))]
        for side in ("r1", "r2"):
            require(int(row[side+"_step"]) == 62 and int(row[side+"_correct"]) == sum(int(c[side+"_correct"]) for c in matching),
                    "Scale-16 paired count differs")
        require(len(matching) == 9 and sum(int(c["n"]) for c in matching) == int(row["n"]) == 45
                and math.isclose(100*(int(row["r2_correct"])-int(row["r1_correct"]))/45,
                                 float(row["delta_oa_pp"]), abs_tol=1e-10), "Scale-16 pair denominator differs")
    return rows, dict(cases=114, cost_views=228, original_actual_updates=sum(int(r["steps"]) for r in checkpoints),
                      six_scale16_pairs=pairs, scale16_classes=class_pairs,
                      conditioned_views=record["conditioned_views"],
                      tested_condition_summary=tables["scale100-condition-summary.csv"],
                      original_tables={name:record["files"][name] for name in tables},
                      colocated_train_pair_rows=len(tables["scale100-condition-historical-training-arm-reference.csv"]))


def spatial(receipts):
    release = load(receipts, "spatial-receipt.json")
    cases = load(receipts, "spatial.json")
    reference = load(receipts, "spatial-comparison.json")
    require(release["frozen_predictions"] == 10854 and release["independent_space_cells"] == 0,
            "Unexpected spatial role")
    rows = []
    for case, source in cases.items():
        scene = source["scene"]
        axis = list(range(1, SCENES[scene]+1))
        seed_token = case.split("__", 1)[1]
        seed = int(seed_token) if scene == "paviaU" else 512 if scene == "whu-honghu" else None
        for label, saved in source["metrics"].items():
            band, condition, head = label.split("/")
            metrics = count_metrics(axis, [(c["n"], c["correct"]) for c in saved["classes"]])
            require(metrics["n"] == saved["n"] and metrics["correct"] == saved["correct"]
                    and equivalent(metrics["aa"], saved["aa"]) and equivalent(metrics["oa"], saved["oa"]),
                    "Spatial score differs from released integers")
            rows.append(dict(protocol="released_three_scene_development", scene=scene, split=source["support_identity"],
                seed=seed, actual_updates=None, selected_step=None, role=source["role"], class_ids=axis, case=case,
                view=band, arm=condition, head=head, weight=None, metrics=metrics))
    return rows, dict(independent_confirmation_points=0, released_predictions=release["frozen_predictions"],
                      geometries=release["geometry_releases"], comparison_scopes=sorted(reference))


def known(receipts):
    record = load(receipts, "known-rejection.json")
    axis = list(range(1, 10))
    require(record["fixed_evaluation_unique"] == 18 and len(record["rows"]) == 324
            and not record["official_unknown_e4c_admitted"] and record["unknown_labels_or_query_reads"] == 0,
            "Expected supported-known source diagnosis")
    rows = []
    for item in record["rows"]:
        saved = item["metrics"]
        counts = [r["count"] for r in saved["per_class"]]
        require(counts == [3,3,3,0,1,2,0,3,3] and all(saved[name] is None for name in
            ("osstar", "known_macro_f1", "hos", "auroc", "fpr95", "unknown_recall")), "Invalid missing-class metric")
        metrics = count_metrics(axis, [(r["count"], r["accepted_correct"]) for r in saved["per_class"]])
        require(math.isclose(metrics["aa_supported"], saved["supported_class_osstar"], abs_tol=1e-12),
                "Supported recall differs")
        rows.append(dict(protocol="wp09_source_development_7_scored_classes", role="source_devval",
            split=record["protocol_sha256"], scene="paviaU", class_ids=axis, seed=item["model_seed"], selected_step=1200,
            actual_updates=1200, head=item["head"], weight=item["model_checkpoint"], calibration_seed=item["calibration_seed"],
            frozen_thresholds=item["frozen_thresholds_sha256"], goal=item["goal"], arm=item["method"], metrics=metrics,
            correct_before=saved["correct_closed"], correct_rejected=saved["correct_rejected"], rejected=saved["known_rejected"],
            wrong_rejected=saved["misclassified_rejected"], unknown_recall=None, hos=None, auroc=None, fpr95=None))
    return rows, dict(unique=18, seeds=record["calibration_overlap"], comparisons=record["disagreement"],
                      historical_score_points=record["history"]["historical_pavia"]["unique_eligible_score_points"],
                      unknown_metrics=None)


def added_evidence(receipts):
    fixed = load(receipts, "fixed-graph.json")
    donor = load(receipts, "donor.json")
    synth = load(receipts, "synthetic.json")
    fp = load(receipts, "fp32.json")
    warm = load(receipts, "fp32-warm.json")
    stream = load(receipts, "fp32-stream.json")
    require(not fixed["authorized_to_train"] and donor["real_updates"] == synth["real_updates"] == 0
            and not fp["optimized_default_promoted"] and stream["resume_exact"], "Invalid admission or default status")
    return dict(fixed_graph=dict(scheduled=fixed["planned_exposures"], denominator=fixed["denominator"],
                                allows_full_schedule=fixed["full_schedule_supported"], classified_gain=None),
                donor=dict(scope="frozen_layer2_released_development", scene_binding=donor["scene_binding"],
                           archived_selected_scale_comparison=donor["old_scale_results"], final_gain=None),
                synthetic=dict(updates=synth["total_synthetic_updates"], final_accuracy=None),
                costs=dict(scope="archived_same_device_development_batches",
                           wp10=warm["wp10"]["warm"], wp11=warm["wp11"]["warm"],
                           stream=stream["costs"], default=fp["production_default"], resumed=stream["resume_exact"]))


def p4_fitting(archive):
    from evaluation import wp12_p4_long_archive as p4_long

    audits, original, audit_pins = p4_long.load(archive)
    axis = list(range(1, 23))
    roster, rows, bands = {}, [], {}
    for (seed, arm), audit in audits.items():
        case = audit["case"]
        roster[case["id"]] = dict(seed=seed, arm=arm, host=p4_long.HOST[seed],
                                 selected_step=audit["selected_step"], actual_updates=audit["optimizer_updates"],
                                 initial=audit["state_sha256"]["initial"], last=audit["state_sha256"]["last"],
                                 selected=audit["state_sha256"]["selected"], audit_sha256=audit_pins[case["id"]],
                                 first_training_loss=audit["fitting"]["train_loss"]["first"]["total"],
                                 last_training_loss=audit["fitting"]["train_loss"]["last"]["total"],
                                 first_validation_step=p4_long.STEPS[0],
                                 first_validation_nll=audit["fitting"]["validation_nll"]["first"],
                                 last_validation_nll=audit["fitting"]["validation_nll"]["last"],
                                 cost={key: original["cases"][case["id"]][key] for key in
                                       ("train_wall_s", "audit_wall_s", "train_step_p50_ms", "train_step_p95_ms", "peak_cuda")})
        for view in p4_long.CONDITIONS:
            observation = audit["observations"][view]
            graph_roster = [(g["tile"], g["bands"], g["metadata_sha256"]) for g in observation["graphs"]]
            require(len(graph_roster) == len({row[0] for row in graph_roster}) == 10
                    and all(p4_long.pin(row[2]) for row in graph_roster), "Incomplete validation view")
            view_identity = digest(sorted(graph_roster))
            require(bands.setdefault(view, view_identity) == view_identity, "Mixed spectral observation axes")
            for head in HEADS:
                saved = observation["heads"][head]
                matrix = saved["confusion"]
                metric = from_confusion(matrix, axis)
                require(metric["n"] == 110 and saved["class_support"] == [5]*22
                        and [row["n"] for row in metric["classes"]] == [5]*22
                        and [row["recall"] for row in metric["classes"]] == saved["recall"]
                        and all(equivalent(metric[key], saved[key]) for key in ("oa", "aa", "kappa", "macro_f1"))
                        and saved["prediction_histogram"] == list(map(sum, zip(*matrix, strict=True)))
                        and math.isfinite(saved["nll"]) and saved["nll"] >= 0,
                        "Fitting metric or class counts differ from the frozen confusion table")
                rows.append(dict(protocol="wp05_issue470_honghu_k5_scratch_three_arm",
                                 scene="whu-honghu", split=audit["populations"]["val"]["sha256"],
                                 seed=seed, support_seed=case["support_seed"], k=case["k"], class_ids=axis,
                                 role="historical_development_validation_selected", actual_updates=audit["optimizer_updates"],
                                 selection="first_minimum_training_stride_fused_validation_nll",
                                 selected_step=audit["selected_step"], view=view, view_input_sha256=view_identity,
                                 head=head, arm=arm, precision=case["protocol"], weight_family="wp05_issue470_three_arm",
                                 weight=audit["state_sha256"]["selected"], initial_pair=case["pair_sha256"],
                                 host=p4_long.HOST[seed], metrics=dict(metric, nll=saved["nll"]), confusion_matrix=matrix))
    lookup = {(r["seed"], r["arm"], r["view"], r["head"]): r for r in rows}
    allowed = {("continuous", baseline) for baseline in ("none", "anchor_only")}
    pairs = []
    for (candidate, baseline), seed, view, head in product(sorted(allowed), p4_long.SEEDS, p4_long.CONDITIONS, HEADS):
        left, right = (lookup[seed, arm, view, head] for arm in (candidate, baseline))
        require(all(left[key] == right[key] for key in ("host", "initial_pair", "view_input_sha256", "support_seed", "k")),
                "Fitting pair host, input, initialization or supports differ")
        pair = strict_pair(left, right, allowed)
        net = [[a-b for a, b in zip(first, second, strict=True)]
               for first, second in zip(left["confusion_matrix"], right["confusion_matrix"], strict=True)]
        pairs.append(dict(pair, candidate=candidate, reference=baseline, view=view,
                          identical_confusion=not any(map(any, net)),
                          changed_confusion_cells=sum(value != 0 for row in net for value in row),
                          kappa_delta=left["metrics"]["kappa"]-right["metrics"]["kappa"],
                          macro_f1_delta=left["metrics"]["macro_f1"]-right["metrics"]["macro_f1"],
                          nll_delta=left["metrics"]["nll"]-right["metrics"]["nll"]))
    return rows, dict(scope="one_already_used_development_split", producer=p4_long.PRODUCER,
                      input_receipts=dict(review=p4_long.REVIEW, acceptance=p4_long.ACCEPTED, hosts=p4_long.RECEIPTS),
                      cases=roster, verified_historical_optimizer_updates=original["verified_updates"],
                      validation_points=110, validation_points_per_class=5, distinct_split_repetitions=1,
                      support_seed_repetitions=1, primary_conditions=original["primary_conditions"],
                      protection=original["protection"], hypothesis_supported=original["hypothesis_supported"],
                      original_comparisons=original["comparisons"], pairs=pairs,
                      identical_confusions=sum(row["identical_confusion"] for row in pairs),
                      pointwise_decision_agreement=None, independent_confirmation=None, new_real_updates=0)


def p4_front_bn_engineering(archive):
    from transfer import p4_front_bn as bn, p4_front_bn_confirmation as confirmation
    from transfer import p4_front_bn_window as window, p4_three_arm_contract as fit

    record, replay, cuda = (load(archive, name, sha) for name, sha in P4_FRONT_BN_PINS.items())
    require(all(item['commit'] == P4_FRONT_BN_PRODUCER for item in (record, replay, cuda))
            and record['schema'] == confirmation.SCORE and record['synthetic'] is cuda['synthetic'] is True
            and record['hypothesis_supported'] is None and record['optimizer_updates'] == 0
            and record['raw_gt_loaded'] is record['query_accessed'] is False
            and record['endpoint'] == confirmation.TERMINAL and record['primary_view'] == window.VIEWS[0]
            and record['supplemental_views'] == list(window.VIEWS[1:])
            and record['population']['per_class'] == [window.MINIMUM] * window.CLASSES
            and record['population']['count'] == window.MINIMUM * window.CLASSES,
            'Expected the accepted synthetic fixed-endpoint engineering receipt')
    require(replay['status'] == cuda['status'] == 'passed' and replay['real_updates'] == 0
            and replay['real_labels_opened'] is False
            and replay['ordered_replays_equal'] is replay['graph_replays_equal'] is True
            and replay['score_optimizer_updates'] == 0
            and (replay['endpoint'], replay['views'], replay['cases'], replay['population']) == (120, 6, 6, 1100)
            and cuda['optimizer_updates'] == 96 and cuda['post_switch_steps_verified'] == [31, 32]
            and cuda['updates_by_path'] == {'running': [32], 'split': [29, 1, 1, 1], 'full': [32]},
            'Expected the accepted synthetic CLI replay and incremental CUDA receipts')
    cases = record['cases']
    require([(case['seed'], case['policy']) for case in cases] == list(product(fit.SEEDS, bn.MODES))
            and all(case['step'] == confirmation.TERMINAL and set(case['views']) == set(window.VIEWS) for case in cases),
            'Synthetic fixed endpoint or paired case inventory differs')
    class_ids = list(range(1, window.CLASSES + 1))
    population = record['population']
    rows = []
    for case in cases:
        for view, result in case['views'].items():
            require(set(result['heads']) == set(result['ordered_score_sha256']) == set(HEADS)
                    and len(result['graphs']) == record['footprint']['blocks'], 'Incomplete synthetic observation replay')
            for head, saved in result['heads'].items():
                metric = from_confusion(saved['confusion'], class_ids)
                require(metric['n'] == population['count']
                        and [item['n'] for item in metric['classes']] == population['per_class']
                        and [item['recall'] for item in metric['classes']] == saved['recall']
                        and all(equivalent(metric[key], saved[key]) for key in ('oa', 'aa', 'kappa', 'macro_f1'))
                        and saved['prediction_histogram'] == list(map(sum, zip(*saved['confusion'], strict=True)))
                        and math.isfinite(saved['nll']) and saved['nll'] >= 0,
                        'Synthetic independent metric or class denominator differs')
                rows.append(dict(protocol='wp05_honghu_front_domainbn_fixed_120', scene='whu-honghu',
                    split=population['ordered_labeled_population_sha256'], role='synthetic_independent_development',
                    selection='fixed_endpoint', endpoint=confirmation.TERMINAL, actual_updates=confirmation.TERMINAL,
                    seed=case['seed'], arm=case['policy'], weight=case['model_sha256'],
                    head=head, view=view, class_ids=class_ids, metrics=dict(metric, nll=saved['nll']),
                    ordered_score_sha256=result['ordered_score_sha256'][head]))
    require(confirmation.comparison(cases) == record['primary'], 'Synthetic paired protection recount differs')
    return rows, dict(scope='synthetic_engineering_only', producer=P4_FRONT_BN_PRODUCER, input_receipts=P4_FRONT_BN_PINS,
        cpu_matrix_updates=720, cuda_incremental_updates=cuda['optimizer_updates'], endpoint=confirmation.TERMINAL,
        synthetic_replayed_points=population['count'], synthetic_points_per_class=population['per_class'],
        primary_view=record['primary_view'], supplemental_views=record['supplemental_views'],
        synthetic_primary_recount=record['primary'], real_trial=dict(status='unmeasured', planned_updates=720,
            verified_real_updates=0, independent_confirmation=None, hypothesis_supported=None,
            minimum_points_per_class=window.MINIMUM, minimum_points=window.CLASSES * window.MINIMUM),
        historical_fitting_table='p4_fitting.json uses the separately accepted 1500-update protocol')


def p4_short_queue_index(runs, pins):
    from transfer.p4_queue_inspection import inspect

    require(all(Path(pin["path"]).is_relative_to(runs) for pin in pins), "Queue receipts must be under the project runs root")
    status = inspect(*pins)
    marker = status.get("takeover")
    pin = status.get("acceptance")
    rows = [{k: row[k] for k in ("case", "state", "committed_updates")} for row in status["observed_cases"]]
    return rows, dict(protocol=status["protocol"], status=status["status"],
                      approved_updates=status["approved_updates"], committed_updates=status["committed_updates"],
                      authoritative_takeover=marker["migration"]["sha256"] if marker else None,
                      acceptance_sha256=pin["sha256"] if pin else None,
                      eligible_cases=status["eligible_cases"], counts=status.get("counts"),
                      scope="P4 paired 60-step development queue; excludes the #470 long fitting and DomainBN cohorts",
                      input_receipts=[p["sha256"] for p in pins], new_optimizer_updates=0)


def publish(runs, receipts, out, producer, p4_archive=None, *, front_bn_archive=None, wp04_duration_archive=None,
            p4_short_queue=None):
    factorial, matches = joint_factorial(runs, receipts)
    light = lightweight(receipts)
    legacy_rows, legacy_coverage = native_results(receipts)
    bands, conditional = wp07(receipts)
    space, geometry = spatial(receipts)
    known_rows, rejection = known(receipts)
    added = added_evidence(receipts)
    cohorts = dict(joint=factorial, legacy_native=legacy_rows, wp07_scale100=bands, spatial=space, known_rejection=known_rows)
    details = dict(schema="wp12_classification_batch2_v1", producer=producer, row_counts={k:len(v) for k,v in cohorts.items()},
        joint=matches, lightweight=light, wp07=conditional, spatial=geometry, known=rejection, added=added,
        legacy_coverage=legacy_coverage, global_ranking=None, new_query_reads=0, new_real_updates=0)
    if p4_archive is not None:
        cohorts["p4_fitting"], details["p4_fitting"] = p4_fitting(p4_archive)
        details["row_counts"]["p4_fitting"] = len(cohorts["p4_fitting"])
    if front_bn_archive is not None:
        cohorts['p4_front_bn_engineering'], details['p4_front_bn_engineering'] = p4_front_bn_engineering(front_bn_archive)
        details['row_counts']['p4_front_bn_engineering'] = len(cohorts['p4_front_bn_engineering'])
    if wp04_duration_archive is not None:
        from evaluation import wp12_wp04_duration as duration

        record = load(wp04_duration_archive, duration.NAME, duration.PIN)
        cohorts["wp04_duration"], details["wp04_duration"] = duration.recount(record, count_metrics)
        details["row_counts"]["wp04_duration"] = len(cohorts["wp04_duration"])
    if p4_short_queue is not None:
        cohorts["p4_short_queue"], details["p4_short_queue"] = p4_short_queue_index(runs, p4_short_queue)
        details["row_counts"]["p4_short_queue"] = len(cohorts["p4_short_queue"])
    out.mkdir()
    outputs = {"summary.json": details, "index.json": dict(pins=PINS, legacy_joint=joint.RAW_PINS,
        tables={k:f"{k}.json" for k in cohorts}, retained_wp07_members=conditional["original_tables"],
        final_ranking="summary.json#joint.rank_by_precision",
        legacy_existing_tables="evaluation/wp12_classification_review.py and ingest_wp12_evidence.py",
        missing_means="unavailable or undefined in the authorized receipt; no ranking or imputation")}
    if p4_archive is not None:
        outputs["index.json"]["p4_fitting_source"] = details["p4_fitting"]["input_receipts"]
    if front_bn_archive is not None:
        outputs['index.json']['p4_front_bn_engineering_source'] = details['p4_front_bn_engineering']['input_receipts']
    if wp04_duration_archive is not None:
        outputs["index.json"]["wp04_duration_source"] = details["wp04_duration"]["input_receipts"]
    if p4_short_queue is not None:
        outputs["index.json"]["p4_short_queue_source"] = details["p4_short_queue"]["input_receipts"]
    outputs.update({f"{k}.json": v for k,v in cohorts.items()})
    for name,value in outputs.items():
        write_json(out / name, value)
    return {name:hash_file(out/name) for name in outputs}


def main(argv=None):
    parser = ArgumentParser(description="Index authorized WP12 classification aggregates")
    parser.add_argument("--classification-index", required=True, action="store_true")
    for flag in ("runs", "receipts", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--p4-fitting-archive", type=Path, help="Add the accepted HongHu #470 development fitting archive")
    parser.add_argument('--p4-front-bn-engineering', type=Path,
                        help='Add the sealed synthetic fixed-120 DomainBN engineering evidence')
    parser.add_argument("--wp04-duration-archive", type=Path,
                        help="Add the accepted Xuzhou 12/24-update development comparison")
    parser.add_argument("--p4-short-queue-scope", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--p4-short-queue-release", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args(argv)
    code = code_snapshot()
    require_frozen_code(code)
    runs, receipts = args.runs.resolve(strict=True), args.receipts.resolve(strict=True)
    out = external_directory(args.out)
    fitting = args.p4_fitting_archive.resolve(strict=True) if args.p4_fitting_archive else None
    front_bn = args.p4_front_bn_engineering.resolve(strict=True) if args.p4_front_bn_engineering else None
    duration = args.wp04_duration_archive.resolve(strict=True) if args.wp04_duration_archive else None
    queue_args = (args.p4_short_queue_scope, args.p4_short_queue_release)
    require(all(queue_args) or not any(queue_args), "Bind both the P4 origin and its original release")
    p4_queue = tuple(dict(path=str(Path(path).resolve(strict=True)), sha256=sha) for path, sha in queue_args) \
        if all(queue_args) else None
    input_roots = (runs, receipts, *(path for path in (fitting, front_bn, duration) if path is not None))
    require(sys.platform == "linux" and code["commit"] == args.expected_commit and not out.exists()
            and all(out != root and root not in out.parents and out not in root.parents for root in input_roots),
            "Use the clean expected Linux checkout and a fresh output outside the archive roots")
    with TemporaryDirectory(prefix=".wp12-index-", dir=out.parent) as scratch:
        result = Path(scratch) / "result"
        pins = publish(runs, receipts, result, code["commit"], fitting, front_bn_archive=front_bn,
                       wp04_duration_archive=duration, p4_short_queue=p4_queue)
        require_frozen_code(code)
        result.rename(out)
    print(json.dumps(pins, sort_keys=True))
    return pins
