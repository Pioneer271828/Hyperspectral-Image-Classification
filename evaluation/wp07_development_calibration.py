"""Review archived WP07 development probabilities without running models."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from math import fsum, isclose, isfinite, log
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


HEADS = ("fused", "graph", "cnn")
BANDS = ("full", "even_retained_positions")
SEEDS = (64, 512, 2048)
SCENES = {"xuzhou": (9, 62), "whu-honghu": (22, 132)}
ACCURACY = {
    "accuracy-heads.csv": "bc4ae13f2ed737c266b2e3778606eb2071ee06f5f2cc0fcb323d6d74405f74fe",
    "accuracy-checkpoints.csv": "c7a7ebbf768a637e4baf2af41e20b976ccd1b1a4d299aa387ba24a2ffcf591ae",
    "accuracy-receipt.json": "7d47cf238e03a2259d224ce1b0974792294587d7ff7617a8b44a29ab4333f83e",
}
REVIEWED = {
    "scale100-condition-heads.csv": "56468cc066611a9042511ad804b97a573e765807eef041572a7bd9b5e8c17c7f",
    "scale100-condition-class-pairs.csv": "2d038740c9f0d244132d68d246d8459e75f2a9c16c7a3a2a6c0d9c47352100b8",
    "scale100-condition-historical-training-arm-reference.csv": "a93b27dd8f0b86a378eb4930d2b7e56115b8e6076ddabc54b8504d8cffd5b227",
    "scale16-paired-heads.csv": "090580415fcc256e9087840a58067a4dceff41f4323c8fe65a0ea891510fad36",
}
FOCUS = {
    "xuzhou": ("9501787b0e27fad18291059531c06c0d201f04c4af1a94ec0967ef0e923fa8f6", (5, 6)),
    "whu-honghu": ("c135dc35688627762d40cf16b32ec44669a6d2d9e9f83537854f4119d7775c1b", (15, 21)),
}
ATTRIBUTION_SUMMARY = "1f3b2029215fb480eae6c98786c640b3a97372f97aeda07f0b951ce514602d12"
CONFIDENCE_EDGES = tuple(i / 10 for i in range(11))
HIGH_CONFIDENCE = 0.8
FLOOR = 1e-8
TOL = 1e-12


def need(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, expected):
    data = path.read_bytes()
    need(sha256(data).hexdigest() == expected, f"Pinned input differs: {path.name}")
    return data


def verified_rows(folder, name, pins):
    return list(csv.DictReader(StringIO(pinned(folder / name, pins[name]).decode("utf-8"))))


def unique(rows, key):
    indexed = {}
    for row in rows:
        identity = key(row)
        need(identity not in indexed, "Duplicate released observation or endpoint")
        indexed[identity] = row
    return indexed


def close(left, right):
    return isclose(left, right, rel_tol=0, abs_tol=TOL)


def score_panel(rows, classes):
    """Validate original float64-cast softmax values and independently score each point."""
    keys = sorted(rows)
    need(bool(keys), "Empty probability panel")
    truth = []
    scalars = []
    for key in keys:
        label, values = rows[key]
        need(type(label) is int and 1 <= label <= classes, "Invalid class axis")
        need(len(values) == classes and all(type(p) in (int, float) and isfinite(p) and 0 <= p <= 1
                                            for p in values), "Invalid original probabilities")
        need(abs(fsum(values) - 1) <= 2e-6, "Original probability mass differs")
        true = label - 1
        pred = max(range(classes), key=values.__getitem__)
        confidence = values[pred]
        binned = min(bisect_right(CONFIDENCE_EDGES, confidence) - 1, 9)
        right = pred == true
        scalars.append((pred, right, confidence, binned, not right and confidence >= HIGH_CONFIDENCE,
                        -log(max(FLOOR, values[true])),
                        fsum((p - (i == true)) ** 2 for i, p in enumerate(values))))
        truth.append(true)

    probabilities = np.array([rows[key][1] for key in keys], dtype=np.float64)
    labels = np.array(truth, dtype=np.int64)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == labels
    bins = np.minimum(np.searchsorted(CONFIDENCE_EDGES, confidence, side="right") - 1, 9)
    risks = ~correct & (confidence >= HIGH_CONFIDENCE)
    nll = -np.log(np.maximum(FLOOR, probabilities[np.arange(len(labels)), labels]))
    brier = np.square(probabilities - (labels[:, None] == np.arange(classes))).sum(axis=1)
    for index, scalar in enumerate(scalars):
        need(tuple(scalar[:5]) == (predictions[index], correct[index], confidence[index],
                                  bins[index], risks[index])
             and close(scalar[5], nll[index]) and close(scalar[6], brier[index]),
             "Independent scalar and array scores disagree")
    matrix = np.bincount(labels * classes + predictions, minlength=classes**2).reshape(classes, classes)
    scalar_matrix = Counter((label, entry[0]) for label, entry in zip(truth, scalars, strict=True))
    need(all(matrix[i, j] == scalar_matrix[i, j] for i in range(classes) for j in range(classes)),
         "Independent integer confusions disagree")

    def summarize(indices):
        count = len(indices)
        hits = int(correct[indices].sum())
        high_errors = int(risks[indices].sum())
        need(hits == sum(scalars[i][1] for i in indices) and high_errors == sum(scalars[i][4] for i in indices),
             "Independent integer counters disagree")
        values = {}
        for name, array, column in (("confidence", confidence, 2), ("nll", nll, 5), ("brier", brier, 6)):
            total = fsum(scalars[i][column] for i in indices)
            need(close(total, fsum(array[indices])), "Independent score sums disagree")
            values[name] = total / count if count else None
        return dict(n=count, correct=hits, oa=hits / count if count else None,
                    high_confidence_errors=high_errors,
                    max_confidence=float(confidence[indices].max()) if count else None, **values)

    by_bin = [summarize(np.flatnonzero(bins == i)) for i in range(10)]
    by_class = {str(i + 1): summarize(np.flatnonzero(labels == i)) for i in sorted(set(truth))}
    total = summarize(np.arange(len(labels)))
    need(sum(item["n"] for item in by_bin) == total["n"]
         and sum(item["correct"] for item in by_class.values()) == total["correct"],
         "Released denominator does not close")
    return {**total, "bins": by_bin, "by_class": by_class}, matrix.tolist(), scalars


def pair_scores(reference, candidate, classes, metadata, rows, tables):
    need(reference.keys() == candidate.keys()
         and all(reference[k][0] == candidate[k][0] for k in reference),
         "Same-point pairing or fixed labels differ")
    before, before_cm, old = score_panel(reference, classes)
    after, after_cm, new = score_panel(candidate, classes)
    counts = Counter((a[1], b[1]) for a, b in zip(old, new, strict=True))
    pair = dict(**metadata, n=before["n"], reference_correct=before["correct"], candidate_correct=after["correct"],
                wrong_to_correct=counts[False, True], correct_to_wrong=counts[True, False],
                changed_predictions=sum(a[0] != b[0] for a, b in zip(old, new, strict=True)))
    pair.update({f"delta_{k}": after[k] - before[k] for k in ("oa", "nll", "brier", "confidence",
                                                            "high_confidence_errors")})
    rows.append(pair)
    tables.append(dict(pair=pair, reference=before, candidate=after))
    return before, before_cm, after, after_cm


def legacy_focus(folder, pairs, tables):
    sources = {}
    for scene, (digest, classes) in FOCUS.items():
        archived = json.loads(pinned(folder / f"{scene}.json", digest))
        need(archived["scene"] == scene and archived["role"] == "devval"
             and not any(archived[k] for k in ("real_updates", "raw_gt_loaded", "query_accessed")),
             "Focus release identity differs")
        panels = defaultdict(dict)
        for entry in archived["rows"]:
            event = entry["event"]
            identity = (event["factor"], event["band"], event["policy"])
            for head in HEADS:
                point_map = unique(zip(entry["points"], entry["labels"], entry["probabilities"][head], strict=True),
                                   lambda row: row[0])
                panel = panels[(*identity, head)]
                need(not panel.keys() & point_map.keys(), "Duplicated original point across blocks")
                panel.update({pt: (label, p) for pt, (_, label, p) in point_map.items()})
        for panel in panels.values():
            need(Counter(label for label, _ in panel.values()) == dict.fromkeys(classes, 5),
                 "Focus panel lacks its registered five points per class")
        sources[scene] = {k: archived[k] for k in ("model", "model_seed", "architecture", "checkpoint",
                                                 "selected_step", "preflight_population")}
        for (factor, band, policy, head), exact in sorted(panels.items()):
            options = []
            if policy != "native":
                options.append(("frozen_policy", (factor, band, "native", head), policy, "native"))
            if band == "central_gap":
                options.append(("paired_band", (factor, "full", policy, head), band, "full"))
            for comparison, ref, candidate, control in options:
                pair_scores(panels[ref], exact, SCENES[scene][0],
                            dict(protocol="legacy_focus", comparison=comparison, scene=scene,
                                 factor=factor, head=head, band=band, policy=policy, seed=archived["model_seed"],
                                 selected_step=archived["selected_step"], candidate=candidate, reference=control),
                            pairs, tables)
    return sources


def fine16(attribution, original, pairs, tables):
    summary = json.loads(pinned(attribution / "reduction-v3/summary.json", ATTRIBUTION_SUMMARY))
    need(summary["status"] == "passed" and summary["unique_validation_points"] == 90
         and summary["optimizer_updates"] == summary["new_classifier_evaluations"] == 0,
         "Prior WP07 attribution failed qualification")
    root = original.parent.resolve()
    pins = {Path(row["path"]): row["sha256"] for row in summary["inputs"]}

    def known(path):
        path = path.resolve(strict=True)
        need(path.is_relative_to(root) and path in pins, "Unregistered WP07 attribution source")
        return json.loads(pinned(path, pins[path]))

    capture = known(attribution / "capture-v2-output/receipt.json")
    need(capture["status"] == "passed" and not any(capture[k] for k in
         ("query_accessed", "raw_GT_opened", "new_labels", "optimizer_updates")), "Wrong attribution release")
    captures = {}
    for item in capture["cases"]:
        path = Path(item["path"])
        need(path.resolve().is_relative_to((attribution / "capture-v2-output/_private").resolve())
             and pins[path] == item["sha256"], "Wrong private capture source")
        saved = known(path)
        key = saved["scene"], saved["seed"]
        need(key not in captures, "Duplicate coefficient capture")
        captures[key] = saved
    sources = []
    band_descriptors = known(attribution / "capture-v2-output/band-descriptors.json")
    for scene in ("paviaU", "xuzhou"):
        plan = known(original / scene / "pair/plan.json")
        need(not (plan["query_accessed"] or plan["raw_gt_loaded"]), "Wrong original fine16 role")
        indexed = unique(plan["cases"], lambda case: (case["seed"], case["arm"]))
        band_positions = {}
        for band in BANDS:
            descriptor = band_descriptors[f"{scene}/{band}"]
            positions = descriptor["original_positions"]
            need(len(positions) == descriptor["actual_band_count"] and positions == sorted(set(positions)),
                 "Archived band descriptor is malformed")
            band_positions[band] = positions
        need(band_positions[BANDS[0]][::2] == band_positions[BANDS[1]],
             "Archived retained band identities changed")
        fixed_roster = None
        for seed in SEEDS:
            captured = captures[scene, seed]
            need(captured["checkpoint_model_optimizer_RNG_unchanged"] and captured["optimizer_updates"] == 0,
                 "Frozen weights changed")
            panels, provenance, metrics, exposure_contract = {}, {}, {}, []
            for arm in ("content", "mean"):
                case = indexed[seed, arm]
                destination = Path(case["destination"])
                endpoint = known(destination / "independent.json")
                complete = json.loads((destination / "completed.json").read_bytes())
                spec = json.loads(pinned(destination / "registration.json", complete["registration"]["sha256"]))
                need(endpoint["case"] == case["id"] and endpoint["independent_process_replay"]
                     and endpoint["selected_step"] == case["updates"] == complete["selected"] == spec["steps"]
                     and complete["phase"] == "completed" and complete["updates"] == 0
                     and (spec["seed"], spec["arm"], spec["registered_graph_scale"]) == (seed, arm, 16)
                     and not spec["synthetic"] and spec["source_state"] == endpoint["source_state"]
                     and endpoint["training_exposures_per_class"] == [10] * 9
                     and not any(endpoint[k] for k in ("audit_optimizer_updates", "query_accessed", "raw_gt_loaded")),
                     "Wrong selected development model, update budget or exposure")
                if arm == "content":
                    need(complete["checkpoint"] == captured["checkpoint"]
                         and complete["registration"] == captured["registration"],
                         "Coefficient intervention is bound to another model")
                exposure_contract.append((
                    [(r["step"], r["tile"], r["band"], r["factor"]) for r in spec["training"]],
                    [(r["tile"], r["band"], r["factor"]) for r in spec["validation"]],
                    spec["source_state"],
                ))
                selected = endpoint["endpoints"]["selected"]
                panels[arm] = selected["original_point_predictions"]
                metrics[arm] = selected["metrics"]
                provenance[arm] = dict(initial_state=endpoint["source_state"],
                                       checkpoint_sha256=complete["checkpoint"]["sha256"], updates=case["updates"],
                                       selected_step=endpoint["selected_step"])
            need(provenance["content"]["updates"] == provenance["mean"]["updates"]
                 and exposure_contract[0] == exposure_contract[1],
                 "Fine16 initial state, training budget, exposure or validation order differs")
            sources.append(dict(scene=scene, seed=seed, preflight=plan["preflight"]["sha256"],
                                band_counts={key: len(value) for key, value in band_positions.items()},
                                frozen_content_state=captured["checkpoint_state"], **provenance))
            panels["fixed_mean"] = captured["points"]
            metrics["fixed_mean"] = captured["metrics"]
            for band in BANDS:
                for head in HEADS:
                    points = {}
                    for arm, panel in panels.items():
                        subset = unique((r for r in panel if r["band"] == band and r["head"] == head),
                                        lambda r: (r["tile"], r["released_ordinal"]))
                        points[arm] = {k: (r["class_id"], r["probabilities"]) for k, r in subset.items()}
                        roster = {k: r[0] for k, r in points[arm].items()}
                        need(Counter(roster.values()) == dict.fromkeys(range(1, 10), 5),
                             "Fine16 original point denominator differs")
                        fixed_roster = roster if fixed_roster is None else fixed_roster
                        need(roster == fixed_roster, "Fine16 changed fixed release across seeds, heads or bands")
                    for ref, comparison in (("mean", "trained_content_vs_mean"),
                                            ("fixed_mean", "frozen_learned_vs_mean")):
                        before, ref_cm, after, cand_cm = pair_scores(
                            points[ref], points["content"], 9,
                            dict(protocol="fine16_attribution", comparison=comparison, scene=scene, seed=seed,
                                 head=head, band=band, candidate="content", reference=ref), pairs, tables)
                        for name, stats, mat in ((ref, before, ref_cm), ("content", after, cand_cm)):
                            original_metrics = metrics[name][head][band]
                            need(mat == original_metrics["confusion_matrix"] and close(stats["nll"], original_metrics["nll"]),
                                 "Archived three-head confusion or NLL differs")
    return sources


def historical_training(accuracy, reviewed):
    receipt = json.loads(pinned(accuracy / "accuracy-receipt.json", ACCURACY["accuracy-receipt.json"]))
    need(receipt["selected_weight_states_verified"] == receipt["cases"] == 114
         and receipt["query_reads"] == receipt["raw_gt_reads"] == receipt["new_updates"] == 0,
         "WP07 original independent audit differs")
    model_fields = ("scene", "model_seed", "factor", "arm")
    checkpoints = unique(verified_rows(accuracy, "accuracy-checkpoints.csv", ACCURACY),
                         lambda r: tuple(r[k] for k in model_fields))
    original = unique(verified_rows(accuracy, "accuracy-heads.csv", ACCURACY),
                      lambda r: tuple(r[k] for k in (*model_fields, "view", "head")))
    pairs = []
    filename = "scale100-condition-historical-training-arm-reference.csv"
    for r in verified_rows(reviewed, filename, REVIEWED):
        scene, seed, factor, band, head = (r[k] for k in ("scene", "seed", "factor", "band", "head"))
        classes, steps = SCENES[scene]
        need(int(seed) in SEEDS and int(factor) in (2, 4) and band in BANDS and head in HEADS
             and r["same_weights"] == "False", "Unregistered training contrast")
        before, after = (original[scene, seed, factor, r[k], band, head] for k in ("reference", "candidate"))
        provenance = []
        for entry in (before, after):
            model = checkpoints[tuple(entry[k] for k in model_fields)]
            need(entry["data_role"] == model["data_role"] == "devval"
                 and int(entry["n"]) == int(entry["unique_validation_points"]) == 5 * classes
                 and int(entry["steps"]) == int(model["steps"]) == steps
                 and entry["selected_step"] == model["selected_step"]
                 and int(model["selected_step"]) in (0, steps // 2, steps)
                 and int(model["completed_resume_updates"]) == 0, "Training or selected-step link differs")
            provenance.append({k: model[k] for k in ("checkpoint_sha256", "selected_weights_sha256", "selected_step")})
        n, old, new = (int(before["n"]), int(before["correct"]), int(after["correct"]))
        delta_nll = float(after["nll"]) - float(before["nll"])
        need(n == int(r["n"]) and old == int(r["reference_correct"]) and new == int(r["candidate_correct"])
             and close(delta_nll, float(r["nll_delta"]))
             and close(100 * (new - old) / n, float(r["oa_delta_pp"])), "Training pair does not close")
        pairs.append(dict(protocol="scale100_training", scene=scene, seed=int(seed), factor=int(factor),
                          head=head, band=band, candidate=r["candidate"], reference=r["reference"], n=n,
                          historical_updates=steps, historical_exposures_per_class=10,
                          reference_model=provenance[0], candidate_model=provenance[1],
                          reference_correct=old, candidate_correct=new, delta_oa=(new-old)/n, delta_nll=delta_nll))
    need(len(pairs) == 360 and len(checkpoints) == 114, "WP07 original training audit incomplete")
    return pairs


def frozen_conditions(reviewed):
    all_heads = verified_rows(reviewed, "scale100-condition-heads.csv", REVIEWED)
    keys = ("scene", "seed", "factor", "variant", "band", "head")
    indexed = unique(all_heads, lambda r: tuple(r[k] for k in (*keys, "condition")))
    per_class = Counter()
    for row in verified_rows(reviewed, "scale100-condition-class-pairs.csv", REVIEWED):
        key = tuple(row[k] for k in (*keys, "condition"))
        base = indexed[key]
        need(row["capture_sha256"] == base["capture_sha256"] and row["scope"] == base["scope"],
             "Class-to-head intervention identity differs")
        per_class[key, "n"] += int(row["denominator"])
        per_class[key, "candidate_correct"] += int(row["correct"])
        per_class[key, "reference_correct"] += int(row["original_correct"])
    pairs = []
    for key, row in indexed.items():
        scene, seed, factor, arm, band, head, condition = key
        before = indexed[(*key[:-1], row["original_condition"])]
        scope = row["scope"]
        fields = ("capture_sha256", "step", "scope", "device", "blocks", "n")
        need(all(row[k] == before[k] for k in fields), "Frozen intervention identity differs")
        n, old, new = int(row["n"]), int(before["correct"]), int(row["correct"])
        need((n, new, old) == tuple(per_class[key, k] for k in ("n", "candidate_correct", "reference_correct")),
             "Independent intervention integers do not close")
        nll = float(row["nll"]) - float(before["nll"])
        moves = int(row["changed_points"])
        need(close(nll, float(row["nll_delta"])) and close(100 * (new - old) / n, float(row["oa_delta_pp"])),
             "Independent intervention scalar replay differs")
        if scope == "representative_negative":
            need(old == new and nll == moves == float(row["max_probability_delta"]) == 0,
                 "A representative negative changed")
            continue
        need(scope == "all_development_blocks" and n == 5 * SCENES[scene][0], "Wrong full-development population")
        if condition == "same_descriptor_permuted":
            fixed = indexed[(*key[:-1], "fixed")]
            metrics = ("correct", "nll", "changed_points", "max_probability_delta")
            need(all(row[k] == fixed[k] for k in metrics), "Descriptor permutation differs")
        if condition != row["original_condition"] and condition != "same_descriptor_permuted":
            pairs.append(dict(protocol="scale100_conditions", scene=scene, seed=int(seed), factor=int(factor),
                              band=band, head=head, candidate=f"{arm}:{condition}",
                              reference=f"{arm}:{row['original_condition']}", selected_step=int(row["step"]),
                              capture_sha256=row["capture_sha256"], n=n, changed_predictions=moves,
                              reference_correct=old, candidate_correct=new, delta_oa=(new-old)/n, delta_nll=nll))
    scopes = Counter(r["scope"] for r in indexed.values())
    need(len(pairs) == 216 and scopes == {"representative_negative": 1404, "all_development_blocks": 648},
         "Frozen intervention archive incomplete")
    return pairs, dict(representative_negative_endpoints=156, full_development_endpoints=72,
                       descriptor_permutation_reconstructed_rows=684)


def radius_pairs(reviewed):
    rows = verified_rows(reviewed, "scale16-paired-heads.csv", REVIEWED)
    need(len(rows) == 18, "Wrong fine16 radius denominator")
    result = []
    for r in rows:
        old, new = int(r["r1_correct"]), int(r["r2_correct"])
        n = int(r["n"])
        need(n == 45 and int(r["r1_step"]) == int(r["r2_step"]) == 62
             and close(100 * (new - old) / n, float(r["delta_oa_pp"])), "Radius budget or integers differ")
        result.append(dict(protocol="scale16_radius", scene="xuzhou", seed=int(r["seed"]), factor=1,
                           band=r["band"], head=r["head"], candidate="radius2", reference="radius1",
                           selected_step=62, historical_updates=62, n=n,
                           reference_correct=old, candidate_correct=new, delta_oa=(new-old)/n,
                           delta_nll=float(r["delta_nll"])))
    return result


def grouped(rows):
    features = ("protocol", "comparison", "scene", "factor", "band", "head", "candidate", "reference")
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in features)].append(r)
    results = []
    for key, group in groups.items():
        # Different legacy policies can share the same band comparison labels.
        if key[0] == "legacy_focus":
            continue
        seeds = sorted(r["seed"] for r in group)
        need(seeds == list(SEEDS), "Incomplete three-seed paired group")
        row = dict(zip(features, key, strict=True), seeds=seeds, per_seed_n=group[0]["n"])
        for metric in ("delta_oa", "delta_nll", "delta_brier"):
            if metric in group[0]:
                observed = [r[metric] for r in sorted(group, key=lambda r: r["seed"])]
                row[metric] = dict(per_seed=observed, mean=fsum(observed)/3,
                                   lower=sum(v < -TOL for v in observed), higher=sum(v > TOL for v in observed))
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accuracy", "reviewed", "legacy", "attribution", "fine16", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    frozen, coverage = frozen_conditions(args.reviewed)
    aggregate = historical_training(args.accuracy, args.reviewed) + frozen + radius_pairs(args.reviewed)
    pairs, metrics = [], []
    focus_identity = legacy_focus(args.legacy, pairs, metrics)
    fine16_identity = fine16(args.attribution, args.fine16, pairs, metrics)
    result = dict(schema="wp07_development_calibration_v1",
                  registration_sha256=sha256(Path(__file__).with_name(
                      "wp07_development_calibration_protocol.json").read_bytes()).hexdigest(),
                  original_vectors_for_scale100=False, original_vectors_for_new_radius=False,
                  unavailable_metrics_for_aggregate=["brier", "confidence_bins", "high_confidence_errors"],
                  coverage=coverage, bands_and_points=dict(legacy_focus=focus_identity, fine16=fine16_identity),
                  reference_pairs=aggregate, probability_pairs=pairs, probability_panels=metrics,
                  three_seed_groups=grouped(aggregate + pairs),
                  optimizer_updates=0, model_forwards=0, query_reads=0, raw_gt_reads=0)
    # An interrupted generation leaves no completed report. Re-entry verifies identical bytes.
    payload = (json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        need(args.out.read_bytes() == payload, "Existing calibration report differs")
    else:
        with NamedTemporaryFile(dir=args.out.parent, delete=False) as stream:
            stream.write(payload)
            pending = Path(stream.name)
        try:
            try:
                args.out.hardlink_to(pending)
            except FileExistsError:
                need(args.out.read_bytes() == payload, "Concurrently published calibration report differs")
        finally:
            pending.unlink()
    print(f"reference_pairs={len(aggregate)} point_pairs={len(pairs)} sha256={sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
