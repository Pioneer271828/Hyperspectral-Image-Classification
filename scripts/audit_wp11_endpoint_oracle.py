"""Read only accepted WP11 fixed endpoints and compute post-hoc bounds."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path
from statistics import median, quantiles
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.wp11_endpoint_oracle import endpoint_frontiers, independent_exact, within_budget
from evaluation.wp11_matched_quality import CLASS_IDS, VIEWS, original_devval, probabilities
from evaluation.wp11_released_stream import archives, comparison_roster
from research_runtime import code_snapshot, external_directory, require_frozen_code, write_json


CAMPAIGN_PIN = "348114f8e6736c373e58c8428ae64c0f668388ab5939068eb7f998b5c16b66be"
CAMPAIGN_SOURCE = "64991501fdc57aa860daad93a9299864c6b72613"
ARMS = ("full", "light", "direct", "support")
FIXED = ("full", "light")
CAP = 10
ORDERS = ("original", "reversed", "sparse_last")


def pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected released receipt identity")
    return json.loads(raw)


def signature_and_rows(order, name):
    rows = [lane["lanes"][name]["request_timings"] for lane in order["rounds"] if not lane["warmup"]]
    by_input = lambda batch: {r["input_sha256"]: r["heads"] for r in batch}
    signature = by_input(rows[0])
    assert len(rows) == 6 and len(signature) == 20 and all(by_input(batch) == signature for batch in rows)
    return signature, rows[0]


def fixed_endpoints(case, paper, lanes):
    model_id = case["case_id"]
    setup, _ = archives(paper / model_id)
    masks = original_devval(setup)
    assert [r["order"] for r in case["orders"]] == list(ORDERS)
    evidence = case["orders"][0]
    paths = list(lanes.glob(f"*/{model_id}/original/attempt-*/receipt.json"))
    assert len(paths) == 1
    original = pinned(paths[0], evidence["raw_receipt_sha256"])
    assert original["commit"] == CAMPAIGN_SOURCE
    fixed = {}
    for arm in FIXED:
        signature, rows = signature_and_rows(original, arm)
        assert all(signature_and_rows(alt, arm)[0] == signature for alt in case["orders"])
        journal = paths[0].parent / f"round-01-{arm}"
        fixed[arm] = [probabilities(journal, i, row)[0] for i, row in enumerate(rows)]
    requests = setup["requests"]
    assert len(requests) == 20
    indices = {name: i for i, name in enumerate(VIEWS)}
    masks_and_support = []
    request_counts = np.zeros((20, 2, 4, 9), dtype=np.int16)
    intersection = np.zeros((20, 4, 9, 4), dtype=np.int16)
    for i, request in enumerate(requests):
        positions, labels, pixels = masks[str(request["parent"])]
        assert all(tuple(fixed[arm][i].shape) == (pixels, 9) for arm in FIXED)
        truth = labels.numpy() - 1
        right = [(fixed[arm][i][positions].argmax(dim=1).numpy() == truth) for arm in FIXED]
        view = indices[request["band"]]
        for j, mask in enumerate(right):
            request_counts[i, j, view] = np.bincount(truth[mask], minlength=9)
        # 0=both wrong, 1=light only, 2=full only, 3=both correct.
        kind = 2 * right[0].astype(np.int8) + right[1]
        for value in range(4):
            intersection[i, view, :, value] = np.bincount(truth[kind == value], minlength=9)
        masks_and_support.append((rows[i]["input_sha256"], request["band"], len(labels)))
    fixed_counts = request_counts.sum(axis=0)
    assert np.all(intersection.sum(axis=(0, 3)) == 5)
    for view_idx, view in enumerate(VIEWS):
        for lane, arm in enumerate(FIXED):
            assert list(fixed_counts[lane, view_idx]) == original["quality"]["views"][view][arm]["per_class_correct"]
    return masks_and_support, request_counts, intersection


def stats(values):
    return (len(values), median(values), quantiles(values, n=100, method="inclusive")[94] if len(values)>1 else values[0])


def timing_diagnostics(cases):
    """Summarize associations with route and view, and retain paired contexts."""
    by_type = defaultdict(list)
    pairs = defaultdict(list)
    for case in cases:
        for order in case["orders"]:
            for round_ in order["rounds"]:
                if round_["warmup"]:
                    continue
                for arm, lane in round_["lanes"].items():
                    for r in lane["request_timings"]:
                        scope = (order["order"], arm, r["band"], r["route"], bool(r["heavy_weight_reads_ms"]))
                        by_type[scope].append(r)
                left, right = (round_["lanes"][a]["request_timings"] for a in ("direct", "support"))
                for h, s in zip(left, right, strict=True):
                    assert h["input_sha256"] == s["input_sha256"] and h["band"] == s["band"]
                    scope = (order["order"], h["band"], h["route"], s["route"],
                             bool(h["heavy_weight_reads_ms"]), bool(s["heavy_weight_reads_ms"]))
                    pairs[scope].append(s["end_to_end_ms"] - h["end_to_end_ms"])
    fields = ("end_to_end_ms", "preprocessing_ms", "synchronized_model_and_graph_ms", "graph_ms",
              "placement_and_runtime_ms", "cuda_event_ms", "selector_ms")
    typed = []
    for (order, arm, view, route, lazy), rows in sorted(by_type.items()):
        for key in fields:
            values = [r[key] for r in rows if r[key] is not None]
            if values:
                n, p50, p95 = stats(values)
                typed.append(dict(order=order, arm=arm, view=view, route=route, lazy_weight_load=lazy,
                                  stage=key, n=n, p50_ms=p50, p95_ms=p95))
    paired = []
    for (order, view, left, right, l_load, r_load), diff in sorted(pairs.items()):
        n, p50, p95 = stats(diff)
        paired.append(dict(order=order, view=view, hash_route=left, support_route=right, hash_lazy_load=l_load,
                           support_lazy_load=r_load, n=n, paired_delta_p50_ms=p50, paired_delta_p95_ms=p95,
                           support_slower=sum(v > 0 for v in diff)))
    return typed, paired


def save_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--lanes", type=Path, required=True)
    parser.add_argument("--paper-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    code = code_snapshot()
    require_frozen_code(code)
    assert code["commit"] == args.expected_commit and sys.platform == "linux"
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()

    campaign = pinned(args.campaign, CAMPAIGN_PIN)
    cases = campaign["cases"]
    roster = comparison_roster()
    assert campaign["commit"] == CAMPAIGN_SOURCE and [r["case_id"] for r in cases] == list(roster["cases"])
    counts, overlap = [], []
    source_rows = None
    for case in cases:
        rows, observations, intersection = fixed_endpoints(case, args.paper_root, args.lanes)
        if source_rows is None:
            source_rows = rows
        assert rows == source_rows and all(r["device"] == case["orders"][0]["device"] for r in case["orders"])
        counts.append(observations)
        overlap.append(intersection)
    counts = np.stack(counts, axis=1).reshape(20, len(cases), 2, 36)
    full = counts[:, :, 0, :].sum(axis=0)
    light = counts[:, :, 1, :].sum(axis=0)
    delta = counts[:, :, 0, :] - counts[:, :, 1, :]
    common, separate = endpoint_frontiers(light, full, delta)
    independent_common, independent_separate = independent_exact(light, full, delta, CAP)
    for a, b in [(common[CAP], independent_common), *zip((rows[CAP] for rows in separate), independent_separate)]:
        assert a == b and a["assignments"] == comb(20, 10)
    assert sum(r["assignments"] for r in common) == 2**20
    assert common[-1]["max_protected_correct"] == full.sum()
    classes = []
    for i, case in enumerate(cases):
        splits = overlap[i].sum(axis=0)
        bounds = light[i] + np.sort(delta[:, i], axis=0)[-CAP:].sum(axis=0)
        for j, (view, class_id) in enumerate(product(VIEWS, CLASS_IDS)):
            other = splits.reshape(36, 4)[j]
            classes.append(dict(case_id=case["case_id"], view=view, class_id=class_id, support=5,
                                both_wrong=int(other[0]), light_only=int(other[1]), full_only=int(other[2]),
                                both_correct=int(other[3]), fixed_full_correct=int(full[i,j]),
                                fixed_light_correct=int(light[i,j]), individually_attainable_correct=int(bounds[j]),
                                per_pixel_both_endpoints_upper_correct=5-int(other[0])))
    costs, pairs = timing_diagnostics(cases)
    out = external_directory(args.out)
    out.mkdir()
    save_csv(out/"endpoint-classes.csv", classes)
    save_csv(out/"tail-by-type.csv", costs)
    save_csv(out/"tail-paired.csv", pairs)
    write_json(out/"oracle.json", dict(commit=code["commit"], frozen_campaign=CAMPAIGN_PIN,
               role="posthoc_original_devval_only", is_deployment_policy=False, development_labels=45,
               common=dict(fixed_full_correct=int(full.sum()), fixed_light_correct=int(light.sum()),
                           support=180*len(cases), exact_10=common[CAP], at_most_10=within_budget(common,CAP),
                           by_heavy_count=common),
               separate=[dict(case_id=id_["case_id"], fixed_full_correct=int(full[i].sum()),
                              fixed_light_correct=int(light[i].sum()), support=180, exact_10=rows[CAP],
                              at_most_10=within_budget(rows,CAP), by_heavy_count=rows)
                         for i, (id_, rows) in enumerate(zip(cases,separate,strict=True))],
               requests_by_view=dict(Counter(r[1] for r in source_rows)),
               devval_points_by_view={view: sum(n for _, name, n in source_rows if name == view) for view in VIEWS},
               independently_enumerated_exact_10=comb(20,10), total_assignments=2**20,
               repeated_orders=3, fixed_prediction_identity_all_orders=True, new_labels=0, query_reads=0,
               optimizer_updates=0))
    require_frozen_code(code)


if __name__ == "__main__":
    main()
