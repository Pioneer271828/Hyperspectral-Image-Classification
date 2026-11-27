"""WP12 validation and publication of frozen WP07 selector interventions."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from statistics import median

from evaluation.wp12_cost_primitives import read_pinned
from evaluation.wp12_wp07_native_cost import GPUS, GPU_LABELS, endpoint, old_key, table
from evaluation.wp12_wp07_quality_cost import HEADS, PRODUCER, VIEWS, files, read_csv, require, unique, wp07_quality

MODES = ("missing", "fixed", "same_descriptor_permuted")
SENSITIVE = ("metadata", "joint", "constant_joint")


def verified_costs(source, receipt_sha):
    receipt = read_pinned(source / "receipt.json", receipt_sha)
    require(receipt["schema"] == "wp07_wp12_native_fixed_host_cost_v1" and
            receipt["verified_same_device_views"] == receipt["registered_views"] == 228,
            "Cost source must be the previous independently checked 228-view receipt")
    data = (source / "costs.csv").read_bytes()
    require(sha256(data).hexdigest() == receipt["files"]["costs.csv"], "Original cost evidence bytes differ")
    rows = {}
    for record in read_csv(data):
        key = (record["scene"], int(record["seed"]), int(record["factor"]), record["variant"], record["band"])
        require(key not in rows, "Duplicate original cost identity")
        rows[key] = record
    require(len(rows) == 228, "Original cost roster differs")
    return rows


def summarize_view(blocks, original, classes):
    block_ids = tuple(block["ordinal"] for block in blocks)
    require(block_ids == tuple(raw["ordinal"] for raw in original) and len(set(block_ids)) == len(block_ids),
            "Conditions do not cover the same registered development blocks")
    result = {}
    for head in HEADS:
        rows = [block["heads"][head] for block in blocks]
        base = [block["heads"][head] for block in original]
        support = [sum(values) for values in zip(*(row["support"] for row in rows), strict=True)]
        correct = [sum(values) for values in zip(*(row["correct"] for row in rows), strict=True)]
        old_correct = [sum(values) for values in zip(*(row["correct"] for row in base), strict=True)]
        require(len(support) == len(correct) == len(old_correct) == classes
                and all(row["support"] == ref["support"] for row, ref in zip(rows, base, strict=True))
                and all(0 <= a <= n and 0 <= b <= n for a, b, n in zip(correct, old_correct, support, strict=True))
                and sum(support) == sum(row["n"] for row in rows) > 0, "Released integer class coverage differs")
        n = sum(support)
        nll = sum(row["nll_sum"] for row in rows) / n
        old_nll = sum(row["nll_sum"] for row in base) / n
        result[head] = (dict(n=n, correct=sum(correct), oa=sum(correct)/n, original_correct=sum(old_correct),
                             oa_delta_pp=100*(sum(correct)-sum(old_correct))/n, nll=nll, nll_delta=nll-old_nll,
                             changed_points=sum(row["changed_points"] for row in rows),
                             max_probability_delta=max(row["max_output_delta"] for row in rows)),
                        support, correct, old_correct)
    return result


def group_head_pairs(rows):
    axes = ("scene", "factor", "band", "variant", "scope", "condition", "original_condition", "head")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in axes)].append(row)
    return [{**dict(zip(axes, key, strict=True)),
             "seed_pairs": len(group), "changed_decisions": sum(row["changed_points"] for row in group),
             "correct_delta": sum(row["correct"] - row["original_correct"] for row in group),
             "median_paired_oa_delta_pp": median(row["oa_delta_pp"] for row in group),
             "median_paired_nll_delta": median(row["nll_delta"] for row in group),
             "max_probability_delta": max(row["max_probability_delta"] for row in group)}
            for key, group in sorted(groups.items())]


def historical_training_pairs(records, roster):
    """Keep prior separate-weight fit comparisons alongside the frozen interventions."""
    contrasts = {"metadata": ("mean",), "joint": ("content", "constant_joint", "off"),
                 "constant_joint": ("content",)}
    for case, historical in roster.items():
        scene, seed, factor, arm, band = case
        for reference in contrasts.get(arm, ()):
            counterpart = (scene, seed, factor, reference, band)
            original = roster[counterpart]
            for head in HEADS:
                candidate = records[(*case, head)]
                base = records[(*counterpart, head)]
                require(candidate["n"] == base["n"] == str(historical["n"]), "Historical comparison points differ")
                yield dict(scene=scene, seed=seed, factor=factor, band=band, head=head, candidate=arm,
                           reference=reference, n=int(candidate["n"]), candidate_correct=int(candidate["correct"]),
                           reference_correct=int(base["correct"]),
                           oa_delta_pp=100*(float(candidate["oa"])-float(base["oa"])),
                           nll_delta=float(candidate["nll"])-float(base["nll"]),
                           same_weights=historical["state"] == original["state"],
                           comparison_scope="historical_separate_training_arms")


def publish(root, manifest_sha, capture, plan_sha, cost_source, cost_receipt_sha, out, producer):
    _, blobs = files(root, root / "source-manifest.json", manifest_sha)
    plan = read_pinned(capture / "plan.json", plan_sha)
    require(plan["schema"] == "wp07_frozen_selector_study_v1" and plan["producer"] == PRODUCER and
            plan["modes"] == list(MODES) and
            plan["replayed_training_updates"] == plan["query_reads"] == plan["raw_gt_reads"] == 0 and
            plan["accuracy_table_sha256"] == sha256(blobs["accuracy-checkpoints.csv"]).hexdigest(),
            "Study is outside the admitted original checkpoints and fixed conditions")
    roster = unique(wp07_quality(blobs)[0], endpoint)
    historical_heads = unique(read_csv(blobs["accuracy-heads.csv"]), old_key)
    historical_classes = unique(read_csv(blobs["accuracy-classes.csv"]),
                                lambda row: (*old_key(row), int(row["class_id"])))
    costs = verified_costs(cost_source, cost_receipt_sha)
    heads, classes, scales, encoders, coverage, original_cost = [], [], [], [], [], []
    plan_cases = unique(plan["cases"], lambda row: row["case"])
    require(len(plan_cases) == 114 and set(plan_cases) == set(plan["panels"]), "Original cases are missing from the plan")
    forwards = 0
    for scene, gpu in GPUS.items():
        lane = [row for row in plan["cases"] if row["device"] == gpu]
        require(len(lane) == 57 and all(row["scene"] == scene for row in lane), "Original GPU roster differs")
        for index, case in enumerate(lane):
            cid = case["case"]
            row_path = capture / gpu / f"{index:03d}.json"
            payload = row_path.read_bytes() if row_path.is_file() else None
            summary = None if payload is None else json.loads(payload)
            band_plan = Counter(band for _, band in plan["panels"][cid]["events"])
            design = "all_development_blocks" if case["variant"] in SENSITIVE else "representative_negative"
            require(plan["panels"][cid]["coverage"] == design and set(band_plan) == set(VIEWS)
                    and len(set(band_plan.values())) == 1, "Band coverage or condition-sensitive cohort differs")
            require(summary is None or (summary["case"] == cid and summary["status"] in {"verified", "failed"}),
                    "Intervention receipt is unrelated to the selected case")
            verified = summary is not None and summary["status"] == "verified"
            if verified:
                require(summary["plan_sha256"] == plan_sha and summary["coverage"] == design and
                        all(summary[field] == case[field] for field in ("state", "checkpoint", "step", "variant")),
                        "Selector receipt does not bind its original endpoint")
                view_data = unique(summary["views"], lambda row: (row["band"], row["condition"]))
                require(set(view_data) == {(band, mode) for band in VIEWS for mode in MODES},
                        "Case is missing its three same-view conditions")
            for band in VIEWS:
                identity = endpoint(dict(case, band=band))
                historical = roster[identity]
                cost = costs[identity]
                shared = dict(scene=scene, seed=case["seed"], factor=case["factor"], variant=case["variant"],
                              band=band, device=GPU_LABELS[scene], step=case["step"], scope=design)
                require(all(case[field] == historical[field] == cost[field] for field in ("checkpoint", "state"))
                        and int(cost["step"]) == historical["step"] == case["step"]
                        and cost["device"] == shared["device"], "Timing or accuracy references a different endpoint")
                coverage.append(dict(**shared, status=summary["status"] if summary else "unavailable",
                                     planned_blocks=band_plan[band], completed_blocks=band_plan[band] if verified else 0))
                if not verified:
                    continue
                original_mode = "fixed" if case["variant"] == "constant_joint" else "missing"
                require(summary["original"] == original_mode, "Original trained condition differs")
                original_cost.append(dict(**shared, state=case["state"], checkpoint=case["checkpoint"],
                                          original_condition=original_mode, original_boundary=cost["boundary"],
                                          original_p50_ms=cost["p50_ms"], original_p95_ms=cost["p95_ms"],
                                          original_throughput=cost["throughput"], original_cost_receipt=cost_receipt_sha))
                base = view_data[band, original_mode]["blocks"]
                fixed = view_data[band, "fixed"]["blocks"]
                permutation = view_data[band, "same_descriptor_permuted"]["blocks"]
                require(fixed == permutation and (design != "representative_negative" or
                        view_data[band, "missing"]["blocks"] == fixed), "No-effect control differs from its matched view")
                for mode in MODES:
                    rows = view_data[band, mode]["blocks"]
                    require(len(rows) == band_plan[band], "Actual block count differs from the registration")
                    forwards += len(rows)
                    readouts = summarize_view(rows, base, 9 if scene == "xuzhou" else 22)
                    common = dict(**shared, condition=mode, original_condition=original_mode,
                                  blocks=len(rows), capture_sha256=sha256(payload).hexdigest())
                    for head, (scores, ns, correct, baseline) in readouts.items():
                        historic = historical_heads[(*identity, head)]
                        if design == "all_development_blocks" and mode == original_mode:
                            require(scores["n"] == int(historic["n"]) and scores["correct"] == int(historic["correct"])
                                    and math.isclose(scores["nll"], float(historic["nll"]), rel_tol=1e-12),
                                    "Replayed development scores differ from original receipt")
                        heads.append(dict(**common, head=head, **scores))
                        for class_id, (n, a, b) in enumerate(zip(ns, correct, baseline, strict=True), start=1):
                            if design == "all_development_blocks" and mode == original_mode:
                                rec = historical_classes[(*identity, head, class_id)]
                                require(a == b == int(rec["correct"]) and n == int(rec["denominator"]) == 5,
                                        "Replayed class integers differ from the original receipt")
                            classes.append(dict(**common, head=head, class_id=class_id, denominator=n, correct=a,
                                                original_correct=b, delta_correct=a-b,
                                                recall_delta_pp=None if n == 0 else 100*(a-b)/n,
                                                below_historical_minus_2pp=None if n == 0 else (a-b)/n < -.02))
                    for block in rows:
                        require(set(block["encoder"]) == ({"cnn", "graph"} if case["variant"] in SENSITIVE else set()),
                                "An intervention entered the wrong selector branches")
                        for branch, route in block["branches"].items():
                            for scale in route["scale_rows"]:
                                scales.append(dict(**common, block_ordinal=block["ordinal"], branch=branch, **scale,
                                                   weights_l1=route["weights_l1"], mixed_delta_l2=route["delta_l2"],
                                                   native_branch_mix_l2=route["branch_mix_l2"],
                                                   candidate_scales_equal=route["endpoint_candidates_equal"]))
                        for branch, v in block["encoder"].items():
                            encoders.append(dict(**common, block_ordinal=block["ordinal"], branch=branch, **v))
    require(len(coverage) == 228 and forwards <= plan["expected_forwards"], "Registered intervention coverage differs")
    training_context = list(historical_training_pairs(historical_heads, roster))
    out.mkdir()
    for name, records in (("coverage.csv", coverage), ("head-pairs.csv", heads), ("class-pairs.csv", classes),
                          ("paired-condition-summary.csv", group_head_pairs(heads)),
                          ("historical-training-arm-reference.csv", training_context),
                          ("scale-contributions.csv", scales), ("encoder-audit.csv", encoders),
                          ("original-cost-reference.csv", original_cost)):
        if records:
            table(out / name, records, list(records[0]))
    verified_counts = Counter(row["scope"] for row in coverage if row["status"] == "verified")
    receipt = dict(schema="wp07_wp12_frozen_selector_v1", producer=producer, plan_sha256=plan_sha,
                   original_accuracy_manifest_sha256=manifest_sha, original_cost_receipt_sha256=cost_receipt_sha,
                   registered_case_views=len(coverage), verified_case_views=sum(verified_counts.values()),
                   verified_coverage=dict(verified_counts), expected_forwards=plan["expected_forwards"],
                   verified_forwards=forwards, unavailable=plan["unavailable"], optimizer_updates=0,
                   query_reads=0, raw_gt_reads=0,
                   files={path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(out.glob("*.csv"))})
    (out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt
