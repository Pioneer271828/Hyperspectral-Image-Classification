"""Analyze paired ridge fits on the approved XuZhou step-347 feature archive."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation import wp06_capacity_released as capacity
from evaluation.frozen_training_stages import json_pin, pinned, require
from evaluation.retained_spectral_evidence import ReleasedBlocks, fit_support
from research_runtime import code_snapshot, require_frozen_code


SOURCE = ("wp02-wp05-wp06-real-readiness-20261120-qa/native/selected.json",
          "24a43448d8878ba140cfda6397c738cd443dcf2e259aa26244e6dc5e23721e62")
PACK_SHA = "46973a0a0ad7c1f641013d878a4e28d39dbedeeed698717298a3ef93950f5a47"
VIEWS = {"D": "matched_dispersed", "C": "central_gap"}
CELLS = ("DD", "DC", "CD", "CC")
FOCUS = (5, 6)


def score_cell(support, features, y):
    require(support.shape == (len(y), capacity.WIDTH) and np.isfinite(support).all()
            and all(v.ndim == 2 and v.shape[1] == capacity.WIDTH and np.isfinite(v).all()
                    for v in features.values()), "Cross-view fit needs the same registered feature width")
    fit = ReleasedBlocks("devtrain", 9, layers=("current",))
    fit.truth = y.tolist()
    fit.identities = list(range(len(y)))
    fit.labels = {"current": [support]}
    _, classes, intercept, body, _ = fit_support(fit)
    center, scale, design, _, dual = body["current"]
    require(np.array_equal(classes, np.arange(1, 10)), "A compared fit lost a released class")
    scores = {key: (((values-center)/scale) @ design.T) @ dual + intercept
              for key, values in features.items()}
    return scores, center, scale


def decisions(values, labels):
    require(values.shape == (len(labels), 9) and np.isfinite(values).all(), "Invalid nine-class score rows")
    require(np.issubdtype(labels.dtype, np.integer) and ((1 <= labels) & (labels <= 9)).all(),
            "Invalid released label axis")
    row = np.arange(len(labels))
    ranked = np.round(values, 12)
    pred = ranked.argmax(1) + 1
    ranked[row, labels-1] = -np.inf
    rival = ranked.argmax(1) + 1
    return pred, rival, values[row, labels-1] - values[row, rival-1]


def geometry(supports, evaluations, y, label, focus, center, scale):
    """Use one fixed dispersed-support scaler for geometry in both views."""
    centers, results = {}, {}
    true = y == label
    for key, values in supports.items():
        support = (values-center)/scale
        held = (evaluations[key][focus]-center)/scale
        centers[key] = support[true].mean(0)
        distances = np.sqrt(np.square(held[:, None] - support).mean(2))
        results[key] = [
            np.sqrt(np.square(support[true]-centers[key]).mean()),
            np.sqrt(np.square(held-centers[key]).mean(1)).mean(),
            distances[:, true].min(1).mean(),
            distances[:, ~true].min(1).mean(),
        ]
    return dict(center_shift=float(np.sqrt(np.square(centers["D"]-centers["C"]).mean())),
                columns=["within_class_rms", "target_to_true_center", "nearest_true_support", "nearest_other_support"],
                views={k:[float(x) for x in row] for k,row in results.items()})


def coverage(selections, draws, labels, parents):
    totals = {}
    all_ids = set(selections["all"])
    for name, mask in selections.items():
        require(len(set(mask)) == len(mask) and set(mask) <= all_ids, "Repeated or foreign support row")
        totals[name] = {str(c): [int((labels[list(mask)] == c).sum()),
                                len(set(parents[list(mask)][labels[list(mask)] == c]))] for c in FOCUS}
    overlap = {}
    for k in (1, 5):
        overlap[str(k)] = {}
        for c in FOCUS:
            tallies = Counter(i for tag, name in draws.items() if tag.startswith(f"k{k}-")
                              for i in selections[name] if labels[i] == c)
            overlap[str(k)][str(c)] = dict(unique=len(tallies), memberships=sum(tallies.values()),
                                           occurrences=dict(Counter(tallies.values())))
    for draw in capacity.DRAWS:
        require(set(selections[draws[f"k1-d{draw}"]]) <= set(selections[draws[f"k5-d{draw}"]]),
                "Original K1 and K5 draws are no longer nested")
    return dict(support_sets=totals, per_class_columns=["points", "parents"], reused_across_draws=overlap)


def compare(arrays, old):
    require(capacity.score(arrays, "selected", independent=True) == old["results"],
            "Frozen point order, axes, labels or original diagonal decisions differ")
    y, truth = (arrays[f"{key}_y"] for key in ("devtrain", "devval"))
    masks, draws, _ = capacity.sample_design(y, arrays["devtrain_parents"], FOCUS)
    info = coverage(masks, draws, y, arrays["devtrain_parents"])
    info["held_parents_by_class"] = {str(c): len(set(arrays["devval_parents"][truth == c])) for c in FOCUS}
    output = {}
    for name, mask in masks.items():
        idx = list(mask)
        rows = {}
        for layer in capacity.LAYERS:
            supports = {key: arrays[f"{view}_devtrain_{layer}"][idx] for key,view in VIEWS.items()}
            held = {key: arrays[f"{view}_devval_{layer}"] for key,view in VIEWS.items()}
            d, center, scale = score_cell(supports["D"], held, y[idx])
            c, _, _ = score_cell(supports["C"], held, y[idx])
            scores = dict(DD=d["D"], DC=d["C"], CD=c["D"], CC=c["C"])
            stats = {key:decisions(values, truth) for key,values in scores.items()}
            for key in ("DD", "CC"):
                original = old["results"]["views"][VIEWS[key[0]]]["matched"][name][layer]
                require(capacity.tally(truth, stats[key][0], FOCUS, 9) == original,
                        "Original diagonal differs from prior released receipt")
            rows[layer] = {}
            for category in FOCUS:
                focus = np.flatnonzero(truth == category)
                ref_rival = stats["DD"][1][focus]
                fixed = {key: values[focus, category-1]-values[focus, ref_rival-1]
                         for key, values in scores.items()}
                feature_shift = fixed["DC"]-fixed["DD"]
                refit_shift = fixed["CC"]-fixed["DC"]
                require(np.allclose(fixed["CC"]-fixed["DD"], feature_shift+refit_shift, rtol=0, atol=1e-12),
                        "Fixed-rival decomposition differs")
                cells = {
                    key: dict(correct=int((pred[focus]==category).sum()),
                              errors=dict(Counter(str(x) for x in pred[focus] if x!=category)),
                              points=[[int(p), int(r), round(float(m), 9)] for p,r,m in
                                      zip(pred[focus], rival[focus], margin[focus], strict=True)])
                    for key,(pred,rival,margin) in stats.items()
                }
                rows[layer][str(category)] = dict(n=len(focus), cells=cells, geometry=geometry(
                    supports, held, y[idx], category, focus, center, scale),
                    baseline_competitor_means=dict(feature_shift=float(feature_shift.mean()),
                                                   refit_shift=float(refit_shift.mean()),
                                                   total=float((fixed["CC"]-fixed["DD"]).mean())))
        output[name] = rows
    return dict(support=info, draws=draws, selections=output)


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    root = args.runs.resolve(strict=True)
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == args.expected_commit, "Unexpected source commit")
    relative, expected = SOURCE
    source = json_pin(root, dict(path=str(root/relative), sha256=expected))
    require(source["schema"] == capacity.SCHEMA and source["case"] == "selected"
            and source["optimizer_updates"] == 0 and source["query_accessed"] is source["raw_gt_loaded"] is False,
            "Foreign capacity receipt or prohibited data role")
    old = source["result"]
    require(old["scene"] == "xuzhou" and old["stage"] == 347 and old["protocol"] == capacity.capacity_protocol()
            and old["feature_pack"]["sha256"] == PACK_SHA, "Foreign feature archive, endpoint or numerical protocol")
    axes = {key: old["capture"][view]["retained_ids"] for key,view in VIEWS.items()}
    full = old["capture"]["full"]["retained_ids"]
    require(len(axes["C"]) == len(axes["D"]) and axes["C"] != axes["D"]
            and all(axis == [i for i in full if i in set(axis)] for axis in axes.values()),
            "Retained-band view axis changed")
    with np.load(pinned(root, old["feature_pack"]), allow_pickle=False) as arrays:
        result = compare(arrays, old)
    print(json.dumps(dict(commit=code["commit"], source=expected, pack=PACK_SHA, stage=347,
                          feature_seconds=perf_counter()-start, real_optimizer_updates=0,
                          model_forwards=0, query_reads=0, **result), sort_keys=True))


if __name__ == "__main__":
    main()
