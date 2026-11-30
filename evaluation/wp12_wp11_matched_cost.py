"""Review the WP11 paired real development timings and original devval counts."""

import argparse
from collections import Counter, defaultdict
import csv
import io
from pathlib import Path
import sys

from evaluation.classification_metrics import metrics_from_confusion
from evaluation.wp11_matched_quality import CLASS_IDS, VIEWS
from evaluation.wp11_released_stream import comparison_roster
from evaluation.wp12_cost_primitives import read_pinned, timing_summary
from inference.wp11_call_budget import authenticated, require
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code, write_json


FROZEN_CSV = "32f6f775ef6a4d7412d7dc8703b8f73fb1c49cf0f2359389e03a5b09774ed623"
RESIDENT = "GPU-229ce2eb-b675-cdfb-f7a7-d871f8200709"
END_TO_END = "GPU-2cbff259-d7db-32cf-b267-8f296e34b1d5"
COLD = "cold_process_first_prediction"
WARM = "warm_end_to_end"
ARMS = ("full", "direct")
PHASES = ("end_to_end_ms", "preprocessing_ms", "placement_and_runtime_ms",
          "synchronized_model_and_graph_ms", "cuda_event_ms", "service_ms")


def review_frozen54(path):
    raw = authenticated(path, FROZEN_CSV)
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    identities = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in ("case", "checkpoint", "evaluation", "workload", "scene", "seed", "arm"))
        scope = row["scope"]
        require(scope in (COLD, WARM) and scope not in identities[key], "Duplicate or foreign frozen measurement")
        identities[key][scope] = row
    require(len(identities) == 54 and len(rows) == 108 and all(set(v) == {COLD, WARM} for v in identities.values()),
            "Frozen54 roster has an open phase")
    samples = Counter()
    coverage = Counter()
    for key, phase in identities.items():
        row, warm = phase[COLD], phase[WARM]
        coverage[key[-3]] += 1
        require(all(row[name] == warm[name] for name in ("inference_pixels", "original_gpu7_resident_p50_ms",
                                                         "original_gpu7_resident_p95_ms"))
                and float(row["original_gpu7_resident_p50_ms"]) > 0
                and (int(row["measured"]), int(row["warmups"])) == (3, 0)
                and (int(warm["measured"]), int(warm["warmups"])) == (6, 2),
                "Frozen scopes do not bind the original paired model/input/role")
        samples.update(resident=12, cold=3, warm=6)
    require(sorted(coverage.values()) == [18, 18, 18], "Frozen54 scene coverage differs")
    return dict(registered_cases=54, resident_accepted=54, cold_accepted=54, warm_accepted=54,
                missing_cases=0, coverage=dict(coverage), timing_samples=dict(samples),
                resident_physical_gpu=RESIDENT, end_to_end_physical_gpu=END_TO_END,
                input_csv_sha256=FROZEN_CSV, reruns=0)


def check_quality(quality):
    require(quality["scope"] == "original_existing_devval_only" and quality["scored_unique_points"] == 45
            and set(quality["views"]) == set(VIEWS)
            and all(quality[k] == 0 for k in ("new_labels_read", "raw_gt_reads", "query_reads", "optimizer_updates")),
            "Expected original development labels without confirmation or query")
    rows = []
    for band in VIEWS:
        view = quality["views"][band]
        full, direct = (view["measured"][name] for name in ARMS)
        for candidate in view["measured"].values():
            recounted = metrics_from_confusion(candidate["confusion"], CLASS_IDS)
            require(candidate["oa"] == recounted["oa"] and candidate["aa"] == recounted["aa"]
                    and candidate["per_class_support"] == [5] * 9
                    and [r["support"] for r in recounted["per_class"]] == [5] * 9
                    and candidate["per_class_correct"] == [candidate["confusion"][i][i] for i in range(9)]
                    and candidate["per_class_recall"] == [r["recall"] for r in recounted["per_class"]],
                    "Published quality is inconsistent with the confusion counts")
        paired = view["paired_classes"]
        require([row["class_id"] for row in paired] == CLASS_IDS, "Paired class roster differs")
        for i, row in enumerate(paired):
            left, right = full["per_class_correct"][i], direct["per_class_correct"][i]
            require(row["support"] == 5 and row["full_correct"] == left and row["routed_correct"] == right
                    and all(type(row[k]) is int and 0 <= row[k] <= 5 for k in ("gained_correct", "lost_correct"))
                    and row["gained_correct"] - row["lost_correct"] == right - left,
                    "Paired transition counters differ")
            rows.append(dict(view=band, **row, recall_delta_pp=20*(right-left),
                             oa_delta_pp=100*(direct["oa"]-full["oa"]), aa_delta_pp=100*(direct["aa"]-full["aa"])))
    return rows


def run_summary(entry, roster, source):
    expected = roster["cases"][entry["case_id"]]
    require(entry["commit"] == source and entry["inputs"] == roster["input_sha256"]
            and entry["model_sha256"] == expected["full_weight_sha256"]
            and (entry["model_seed"], entry["method"]) == (expected["model_seed"], expected["method"])
            and entry["precision"]["qualified_qat_transfer"] is False
            and entry["model_sha256"] != roster["qat_fp32_weights_sha256"]
            and all(entry[field] == 0 for field in ("raw_gt_reads", "query_reads", "new_training")),
            "Case release, FP32 eligibility, or role differs")
    pairs = entry["rounds"]
    warmups, repeats = (roster["timing"][k] for k in ("warmup_pairs", "measured_pairs"))
    require([p["warmup"] for p in pairs] == [True]*warmups + [False]*repeats,
            "Cost warm-up and measurement boundaries changed")
    for pair in pairs:
        require(set(pair["lanes"]) == set(pair["order"]) == set(ARMS), "Expected paired FP32 policies")
        full, direct = (pair["lanes"][mode] for mode in ARMS)
        require([r["input_sha256"] for r in full["request_timings"]] ==
                [r["input_sha256"] for r in direct["request_timings"]],
                "Paired input identity differs")
        for lane in (full, direct):
            counts = lane["counts"]
            require(lane["device"] == entry["device"] and lane["published"] == 20
                    and counts["full_calls"] == counts["graph_builds"] and counts["graph_reuses"] == 0
                    and counts["full_calls"]+counts["light_calls"] == len(lane["request_timings"]) == 20
                    and lane["labels_read"] == lane["query_reads"] == 0,
                    "Route work, graph calls, or device binding differs")
        require(full["counts"]["full_calls"] == 20 and 0 < direct["counts"]["full_calls"] <= 10,
                "A hash-direct route violated its preregistered budget")

    measured = pairs[warmups:]
    count = repeats*roster["routing"]["unique_requests"]
    costs = {}
    for arm in ARMS:
        lanes = [p["lanes"][arm] for p in measured]
        requests = [r for lane in lanes for r in lane["request_timings"]]
        costs[arm] = dict(
            phases={phase: timing_summary([r[phase] for r in requests], repeats=count, blocks=1) for phase in PHASES},
            process=timing_summary([lane["process_ms"] for lane in lanes], repeats=repeats, blocks=20),
            peak_allocated_bytes=max(lane["allocator_peak"]["allocated"] for lane in lanes),
            peak_reserved_bytes=max(lane["allocator_peak"]["reserved"] for lane in lanes),
            heavy_per_20=lanes[0]["counts"]["full_calls"])
    return costs


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--expected-commit", required=True)
    cli.add_argument("--campaign", type=Path, required=True)
    cli.add_argument("--campaign-sha256", required=True)
    cli.add_argument("--frozen54", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    source = code_snapshot()
    require_frozen_code(source)
    require(sys.platform == "linux" and source["commit"] == args.expected_commit, "Expected clean Linux evidence checkout")
    value = read_pinned(args.campaign, args.campaign_sha256)
    roster = comparison_roster()
    require(value["source"] == source["commit"] and len(value["cases"]) == len(roster["cases"])
            and sorted(r["case_id"] for r in value["cases"]) == sorted(roster["cases"]),
            "Completed campaign does not match the pinned nine-case roster")
    frozen = review_frozen54(args.frozen54)
    output = external_directory(args.out)
    rows, quality, result = [], [], []
    for item in value["cases"]:
        costs = run_summary(item, roster, source["commit"])
        classes = check_quality(item["quality"])
        by_id = dict(case_id=item["case_id"], model_seed=item["model_seed"], method=item["method"], gpu=item["device"])
        quality.extend(dict(by_id, **row) for row in classes)
        result.append(dict(by_id, timing=costs))
        for arm, summary in costs.items():
            for name, metric in dict(summary["phases"], process_ms=summary["process"]).items():
                rows.append(dict(by_id, arm=arm, scope=name, n=len(metric["wall_ms"]),
                                 p50_ms=metric["p50_ms"], p95_ms=metric["p95_ms"],
                                 peak_allocated_bytes=summary["peak_allocated_bytes"],
                                 peak_reserved_bytes=summary["peak_reserved_bytes"],
                                 full_calls_per_20=summary["heavy_per_20"]))
    output.mkdir()
    summary = dict(source=source["commit"], campaign_sha256=args.campaign_sha256, frozen54=frozen,
                   eligible_model_view_pairs=len(value["cases"])*len(VIEWS), distinct_development_points=45,
                   scopes="one original native view or three frozen retained-column views; same devval centers",
                   mixed_precision="no qualified QAT capsule for these frozen weights", independent_confirmation=False,
                   results=result, query_reads=0, new_labels=0, optimizer_updates=0)
    write_json(output / "summary.json", summary)
    write_csv(output / "cost.csv", rows)
    write_csv(output / "quality.csv", quality)
    require_frozen_code(source)
    write_json(output / "receipt.json", dict(commit=source["commit"], cases=len(value["cases"]),
        evidence={name: hash_file(output / name) for name in ("summary.json", "cost.csv", "quality.csv")}))
