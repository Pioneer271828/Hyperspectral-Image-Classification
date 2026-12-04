"""Read frozen intervention heads and refit matched 500-step development probes."""

import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch

from evaluation import linear_probe
from evaluation.k10_matched_edges import ARMS, require
from loadData.dataset_registry import file_hash
from scripts.audit_wp06_k10_fixed_step import SCENES, SEEDS, SPLITS, numpy_audit, paired_counts


HEADS = ("fused", "graph", "cnn")
CONTRASTS = (
    ("important_minus_original", "original", "important"),
    ("low_minus_original", "original", "low_weight"),
    ("random_minus_original", "original", "matched_random"),
    ("important_minus_low", "low_weight", "important"),
    ("important_minus_random", "matched_random", "important"),
)


def load_case(root, scene, split, seed):
    key = f"{scene}-{seed}-{split}"
    path = root / key
    receipt = json.loads((path / "receipt.json").read_text(encoding="utf-8"))
    require((receipt["scene"], receipt["support_split"], receipt["model_seed"]) == (scene, split, seed)
            and receipt["identity"]["role"] == key, "Incorrect replay case")
    feature_file = path / "selected-roles.pt"
    require(file_hash(feature_file) == receipt["feature_sha256"], "Replay feature receipt mismatch")
    value = torch.load(feature_file, map_location="cpu", weights_only=True)
    require(set(value) == {"features", "labels", "row_ids", "predictions"} and
            tuple(value["predictions"]) == tuple(receipt["arms"]) and
            tuple(receipt["arms"]) in (ARMS, ("original",)), "Unexpected replay artifact schema")
    return receipt, value


def predictions_from_probes(pack, roles, steps):
    selected = {key: pack[key] for key in ("features", "labels", "row_ids")}
    selected["identity"] = {**roles, "query_labels_accessed": False}
    fingerprint = linear_probe.fingerprint(selected)
    state, receipt = linear_probe.advance(selected, steps)
    require(state["cursor"] == steps["steps"] and receipt["input_identity"] == fingerprint,
            "Unexpected fixed-budget probe readout")
    features, labels, normalization = linear_probe.prepare(selected, steps)
    estimates = {}
    error = 0.0
    for name, head in state["layers"].items():
        estimates[name] = (features[name]["val"] @ head["weight"].T + head["bias"]).argmax(1)
        independent, state_error, _ = numpy_audit(selected["features"][name], labels,
                                                   normalization[name]["columns"], head, steps)
        np.testing.assert_array_equal(estimates[name].numpy(), independent["fixed500"])
        error = max(error, state_error)
    returns = {}
    for arm in pack["predictions"]:
        returns[arm] = torch.stack([estimates[f"{arm}:fused"], estimates[f"{arm}:graph"], estimates["cnn"]])
    return returns, int(receipt["probe_updates_this_call"]), error


def summarize_case(base, truth, fit, kind, classes, data):
    labels = truth.numpy()
    for arm, prediction in fit.items():
        require(prediction.shape == (len(HEADS), len(labels)) and
                ((prediction >= 0) & (prediction < classes)).all().item(), "Class axis changed")
        for name, predicted in zip(HEADS, prediction.numpy(), strict=True):
            correct = predicted == labels
            support = np.bincount(labels, minlength=classes)
            recalls = [float(correct[labels == i].mean()) for i in range(classes)]
            data["metrics"].append(dict(base, readout=kind, arm=arm, head=name,
                                        correct=int(correct.sum()), total=len(truth),
                                        oa=float(correct.mean()), aa=mean(recalls)))
            for i in range(classes):
                data["classes"].append(dict(base, readout=kind, arm=arm, head=name,
                                            **{"class": i + 1}, correct=int((correct & (labels == i)).sum()),
                                            total=int(support[i])))
    for contrast, first, second in CONTRASTS:
        if second not in fit:
            continue
        for name, old, new in zip(HEADS, fit[first].numpy(), fit[second].numpy(), strict=True):
            template = dict(base, readout=kind, contrast=contrast, head=name)
            for i in range(-1, classes):
                ordinal = "all" if i < 0 else i + 1
                choose = np.ones(len(labels), dtype=bool) if i < 0 else labels == i
                counts = paired_counts(old[choose] == labels[choose], new[choose] == labels[choose])
                data["paired"].append(dict(template, **{"class": ordinal}, total=int(choose.sum()), **counts))
            changed = old != new
            # No row identifiers, probabilities or feature values leave the private archive.
            for (truth_class, before, after), count in sorted(Counter(zip(
                    labels[changed] + 1, old[changed] + 1, new[changed] + 1, strict=True)).items()):
                data["transitions"].append(dict(template, truth=int(truth_class),
                                                before=int(before), after=int(after), count=count))


def summarize_seeds(rows):
    keys = ("scene", "support_split", "readout", "contrast", "head", "class")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    output = []
    for group, values in groups.items():
        deltas = [100 * (v["newly_correct"] - v["newly_wrong"]) / v["total"] for v in values]
        output.append(dict(zip(keys, group, strict=True), models=len(deltas), delta_pp=mean(deltas),
                           sample_sd_pp=stdev(deltas) if len(deltas) > 1 else None,
                           increases=sum(d > 0 for d in deltas), ties=deltas.count(0),
                           decreases=sum(d < 0 for d in deltas)))
    return output


def write_csv(path, rows):
    if rows:
        with path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "protocol", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--only", action="append")
    args = p.parse_args()
    require(not args.out.exists() and not args.out.resolve().is_relative_to(args.capture.resolve()),
            "Use a new result directory outside the capture")
    torch.set_num_threads(1)
    started = perf_counter()
    contract = json.loads(args.protocol.read_text(encoding="utf-8"))
    data = {k: [] for k in ("metrics", "classes", "paired", "transitions")}
    run_identity = None
    roster = set()
    identities = {}
    probe_updates, audit_error = 0, 0.0
    captures = []
    for scene, split, seed in product(SCENES, SPLITS, SEEDS):
        key = f"{scene}-{seed}-{split}"
        if args.only and key not in args.only:
            continue
        roster.add(key)
        receipt, pack = load_case(args.capture, scene, split, seed)
        run_identity = run_identity or receipt["identity"]["run_sha256"]
        require(receipt["identity"]["run_sha256"] == run_identity, "Replay protocol changed between cases")
        classes = SCENES[scene]
        identity = linear_probe.fingerprint([pack["row_ids"], pack["labels"]])
        require(identities.setdefault((scene, split), identity) == identity, "Model seeds have different labels")
        phase_counts = ((phase, torch.bincount(pack["labels"][phase], minlength=classes).tolist(), number)
                        for phase, number in (("train", 10), ("val", 5)))
        for phase, support, number in phase_counts:
            require(support == [number] * classes, f"Denominator differs for {phase}")
        fields = dict(scene=scene, support_split=split, model_seed=seed)
        summarize_case(fields, pack["labels"]["val"], pack["predictions"], "frozen_head", classes, data)
        steps = dict(contract["readout"], policy=linear_probe.POLICY_V2, classes=classes)
        probing = perf_counter()
        fit, updates, error = predictions_from_probes(pack, receipt["identity"], steps)
        probe_updates += updates
        audit_error = max(audit_error, error)
        summarize_case(fields, pack["labels"]["val"], fit, "fixed500_refit", classes, data)
        capture = {k: v for k, v in receipt.items() if k not in ("feature_sha256",)}
        capture["graph_probe_updates"] = updates
        capture["graph_probe_and_audit_seconds"] = perf_counter() - probing
        for arm in pack["predictions"]:
            before, after = (pack["features"][f"{name}:graph"]["val"] for name in ("original", arm))
            capture["arms"][arm]["changed_development_graph_rows"] = int((before != after).any(1).sum())
        captures.append(capture)
        print(key, len(receipt["arms"]), updates, f"{capture['graph_probe_and_audit_seconds']:.2f}s", flush=True)
    require(roster and (not args.only or roster == set(args.only)), "Foreign or empty replay case list")
    args.out.mkdir(parents=True)
    data["seed_summary"] = summarize_seeds(data["paired"])
    for table, rows in data.items():
        write_csv(args.out / f"{table}.csv", rows)
    result = dict(cases=captures, role_count=len(roster), probe_updates=probe_updates,
                  independent_updates=probe_updates, max_independent_parameter_error=audit_error,
                  query_reads=0, raw_gt_reads=0, backbone_updates=0, fit_seconds=perf_counter() - started)
    (args.out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
