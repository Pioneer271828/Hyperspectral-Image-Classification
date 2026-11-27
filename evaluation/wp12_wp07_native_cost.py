"""Pair WP07 frozen-view timing with the original scored development endpoints."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from statistics import median

from evaluation.wp12_cost_primitives import pin, timing_summary
from evaluation.wp12_wp07_quality_cost import (
    HEADS, PRODUCER, VIEWS, files, read_csv, require, strict_pairs, unique, wp07_quality,
)

BOUNDARY = "synchronized_native_forward_graph_and_trace_from_fixed_host_view"
GPUS = {"xuzhou": "GPU-0c958696-3721-4009-628f-befb0ef9b867",
        "whu-honghu": "GPU-1c123d1c-2962-6a75-ca3a-b2f13a09e964"}
GPU_LABELS = {"xuzhou": "LXC GPU0", "whu-honghu": "LXC GPU6"}
HISTORICAL_JOURNAL = "a0ffda3c740b53e6b98a8d9c313e20a235fbe5f0688ba6ba051b2023c6e56c76"
NON_JOINT_ARMS = ("fixed", "mean", "content", "metadata", "cnn_content", "graph_content", "constant_joint")


def endpoint(row):
    return (row["scene"], row["seed"], row["factor"], row["variant"], row["band"])


def old_key(row):
    return (row["scene"], int(row["model_seed"]), int(row["factor"]), row["arm"], row["view"], row["head"])


def table(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def measurements(capture, expected, roster):
    plan_bytes = (capture / "plan.json").read_bytes()
    require(pin(expected) and sha256(plan_bytes).hexdigest() == expected, "Timing plan digest mismatch")
    plan = json.loads(plan_bytes)
    require(plan["producer"] == PRODUCER and plan["journal"] == HISTORICAL_JOURNAL and
            plan["boundary"] == BOUNDARY and plan["bands"] == list(VIEWS) and
            plan["warmups"] == 2 and plan["repeats"] == 5 and plan["forward_budget"] == 1824 and
            plan["optimizer_updates"] == plan["query_reads"] == plan["raw_gt_reads"] == 0,
            "Timing plan does not bind the admitted original read-only cases")
    planned = unique(plan["cases"], lambda row: row["case"])
    require(len(planned) * len(VIEWS) == len(roster), "Timing plan case inventory differs")
    costs, missing = [], {}
    for scene, gpu in GPUS.items():
        lane = [row for row in plan["cases"] if row["device"] == gpu]
        require(len(lane) == 57 and all(row["scene"] == scene for row in lane), "Original device split differs")
        for index, case in enumerate(lane):
            require(case["case"] == f'{scene}/{case["seed"]}/{case["factor"]}/{case["variant"]}' and
                    type(case["pixels"]) is int and case["pixels"] > 0, "Malformed registered case")
            path = capture / gpu / f"{index:03d}.json"
            panel_bytes = path.read_bytes() if path.is_file() else None
            panel = json.loads(panel_bytes) if panel_bytes is not None else None
            if panel is not None:
                require(panel["case"] == case["case"] and panel["status"] in ("verified", "failed"),
                        "Timing receipt does not bind its planned case")
            verified = panel is not None and panel["status"] == "verified"
            if verified:
                require(panel["plan_sha256"] == expected and panel["graph_scale"] == 100,
                        "Timing belongs to a different plan or graph program")
                views = unique(panel["results"], lambda row: row["band"])
                require(set(views) == set(VIEWS), "Incomplete paired receipt")
            for band in VIEWS:
                key = endpoint(dict(case, band=band))
                quality = roster[key]
                require(all(case[k] == quality[k] for k in ("step", "state", "checkpoint")),
                        "Timing checkpoint and independently audited accuracy differ")
                if not verified:
                    missing[key] = "frozen_view_verification_failed" if panel else "original_gpu_measurement_unavailable"
                    continue
                raw = views[band]
                require(all(raw[k] == case[k] for k in case if k != "tile") and
                        all(pin(raw[k]) for k in ("observation", "graph", "heads")) and
                        raw["boundary"] == BOUNDARY and raw["blocks"] == 1 and
                        raw["warmups"] == plan["warmups"] and raw["repeat_count"] == plan["repeats"],
                        "Raw timing does not bind the frozen case/view")
                samples = raw["samples"]
                stat = timing_summary([entry["ms"] for entry in samples], repeats=plan["repeats"], blocks=1)
                require(all(math.isclose(raw[k], stat[k]) for k in ("p50_ms", "p95_ms", "blocks_per_second")),
                        "Raw samples do not reproduce the published timing")
                for snapshot in (raw["before"], raw["after"]):
                    require(snapshot["physical_uuid"] == gpu and 0 <= snapshot["utilization"] <= 100
                            and snapshot["free_mib"] >= 0, "Device sample differs from the paired physical GPU")
                entry = {**quality, "boundary": "fixed_host_view", "timed_blocks": 1, "pixels": case["pixels"],
                         "repeats": plan["repeats"], "p50_ms": stat["p50_ms"], "p95_ms": stat["p95_ms"],
                         "samples_ms": json.dumps(stat["wall_ms"], separators=(",", ":")),
                         "capture_sha256": sha256(panel_bytes).hexdigest(),
                         "throughput": stat["blocks_per_second"], "throughput_unit": "blocks/s (1000 / median ms)",
                         **{k: raw[k] for k in ("observation", "graph", "heads")},
                         "driver": raw["before"]["driver"], "free_before_mib": raw["before"]["free_mib"],
                         "free_after_mib": raw["after"]["free_mib"], "util_before": raw["before"]["utilization"],
                         "util_after": raw["after"]["utilization"]}
                for field in ("resident_allocated_bytes", "resident_reserved_bytes",
                              "peak_allocated_bytes", "peak_reserved_bytes"):
                    require(all(type(sample[field]) is int and sample[field] >= 0 for sample in samples),
                            "CUDA memory counters must be nonnegative integer bytes")
                    entry[field] = max(sample[field] for sample in samples)
                costs.append(entry)
    return costs, missing


def paired_rows(matches, heads, classes):
    matched, comparisons, protected = [], [], []
    by_endpoint = unique(matches, lambda pair: endpoint(pair[0]))
    for q, cost in matches:
        key = endpoint(q)
        scene, seed, factor, arm, band = key
        refs = ()
        if arm == "joint":
            refs = ("off", *NON_JOINT_ARMS)
        elif arm in NON_JOINT_ARMS:
            refs = ("off",)
        for head in HEADS:
            score = heads[(*key, head)]
            quality = {metric: float(score[metric]) for metric in ("oa", "aa", "nll")}
            matched.append({**cost, "head": head, "accuracy_points": int(score["n"]), **quality})
            for other in refs:
                reference = (scene, seed, factor, other, band)
                if reference not in by_endpoint:
                    continue
                base, base_cost = by_endpoint[reference]
                require(q["device"] == base["device"] and cost["pixels"] == base_cost["pixels"],
                        "Paired latency requires the same GPU and native block geometry")
                base_score = heads[(*reference, head)]
                common = dict(scene=scene, seed=seed, factor=factor, band=band, head=head,
                              candidate=arm, reference=other, device=q["device"])
                comparisons.append({**common, "candidate_p50_ms": cost["p50_ms"],
                                    "reference_p50_ms": base_cost["p50_ms"],
                                    "p50_delta_ms": cost["p50_ms"] - base_cost["p50_ms"],
                                    "p95_delta_ms": cost["p95_ms"] - base_cost["p95_ms"],
                                    "throughput_delta_blocks_per_s": cost["throughput"] - base_cost["throughput"],
                                    "oa_delta_pp": 100 * (quality["oa"] - float(base_score["oa"])),
                                    "aa_delta_pp": 100 * (quality["aa"] - float(base_score["aa"])),
                                    "nll_delta": quality["nll"] - float(base_score["nll"])})
                left, right = classes[(*key, head)], classes[(*reference, head)]
                require(left.keys() == right.keys(), "Compared class inventories differ")
                for class_id, left_row in left.items():
                    right_row = right[class_id]
                    n = int(left_row["denominator"])
                    require(n == int(right_row["denominator"]) == 5, "Class denominators differ")
                    new, old = int(left_row["correct"]), int(right_row["correct"])
                    protected.append({**common, "class_id": class_id, "denominator": n, "candidate_correct": new,
                                      "reference_correct": old, "delta_recall_pp": 100 * (new - old) / n,
                                      "below_historical_minus_2pp": (new - old) / n < -.02})
    return matched, comparisons, protected


def mode_costs(comparisons):
    groups = defaultdict(list)
    axes = ("scene", "factor", "band", "candidate", "reference", "device")
    for row in comparisons:
        if row["head"] == "fused":
            groups[tuple(row[field] for field in axes)].append(row)
    return [{**dict(zip(axes, key, strict=True)), "seed_pairs": len(rows),
             "candidate_median_p50_ms": median(row["candidate_p50_ms"] for row in rows),
             "reference_median_p50_ms": median(row["reference_p50_ms"] for row in rows),
             "median_paired_p50_delta_ms": median(row["p50_delta_ms"] for row in rows),
             "median_paired_p95_delta_ms": median(row["p95_delta_ms"] for row in rows),
             "median_paired_throughput_delta_blocks_per_s": median(
                 row["throughput_delta_blocks_per_s"] for row in rows),
             "p50_faster_pairs": sum(row["p50_delta_ms"] < 0 for row in rows)}
            for key, rows in sorted(groups.items())]


def publish(root, manifest_sha, capture, plan_sha, out, producer):
    _, blobs = files(root, root / "source-manifest.json", manifest_sha)
    plan = json.loads((capture / "plan.json").read_bytes())
    require(plan["checkpoint_table"] == sha256(blobs["accuracy-checkpoints.csv"]).hexdigest(),
            "Registered checkpoint roster and pinned accuracy archive differ")
    quality, historical_gates = wp07_quality(blobs)
    roster = unique((dict(row, device=GPU_LABELS[row["scene"]], backend="LXC CUDA deterministic original",
                          population=sha256(f'{manifest_sha}/{row["scene"]}/devval'.encode()).hexdigest())
                     for row in quality), endpoint)
    costs, missing = measurements(capture, plan_sha, roster)
    matches = strict_pairs(roster.values(), costs, boundary="fixed_host_view")
    require(len(matches) == len(costs) and len(costs) + len(missing) == 228, "Unmatched or omitted original views")
    heads = unique(read_csv(blobs["accuracy-heads.csv"]), old_key)
    class_rows = unique(read_csv(blobs["accuracy-classes.csv"]), lambda row: (*old_key(row), int(row["class_id"])))
    classes = {}
    for token, row in class_rows.items():
        classes.setdefault(token[:-1], {})[token[-1]] = row
    matched, comparisons, protected = paired_rows(matches, heads, classes)
    coverage = [{**row, "cost_coverage": missing.get(key, "original_same_device_verified")}
                for key, row in roster.items()]
    counts = Counter((row["scene"], row["seed"], row["factor"], row["band"], row["cost_coverage"])
                     for row in coverage)
    summary = [dict(scene=scene, seed=seed, factor=factor, band=band, status=status, views=count)
               for (scene, seed, factor, band, status), count in sorted(counts.items())]
    out.mkdir()
    table(out / "coverage.csv", coverage, list(coverage[0]))
    table(out / "coverage-summary.csv", summary, list(summary[0]))
    for name, rows in (("costs.csv", costs), ("matched-heads.csv", matched), ("paired.csv", comparisons),
                       ("mode-costs.csv", mode_costs(comparisons)),
                       ("paired-classes.csv", protected), ("historical-gates.csv", historical_gates)):
        if rows:
            table(out / name, rows, list(rows[0]))
    receipt = dict(schema="wp07_wp12_native_fixed_host_cost_v1", producer=producer, plan_sha256=plan_sha,
                   original_accuracy_manifest_sha256=manifest_sha, registered_views=len(coverage),
                   verified_same_device_views=len(matches), unavailable_original_views=len(missing),
                   other_device_views=0, matched_heads=len(matched), paired_rows=len(comparisons),
                   paired_class_rows=len(protected), optimizer_updates=0, raw_gt_reads=0, query_reads=0,
                   files={path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(out.glob("*.csv"))})
    (out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt
