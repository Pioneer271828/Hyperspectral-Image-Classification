"""Audit matched-step WP06 readouts on the already released K10 feature cohort."""

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch

from evaluation import linear_probe
from model.research_config import digest


SOURCE_DIGESTS = {
    "registration.json": "750b03f417e26de77532114339e20b5046eed1a4afd1a7bae4f4a9cf77cdc35e",
    "capture.json": "5f397f817489bfbae2d0811ecf0ac87ef52fd2d7b09443546d3058213fa751ee",
    "per-seed-metrics.json": "21ff3e22f3e0f833ef13d85f678c52c9514da2bc99248e8f98389ae7cb9c9601",
}
SCENES = {"paviaU": 9, "xuzhou": 9, "whu-honghu": 22}
SEEDS = (64, 512, 2048)
SPLITS = (512, 2048)
LAYERS = ("cnn_stage1", "graph_stage1", "cnn_stage2", "graph_stage2")
CONTRASTS = (
    ("cnn_depth", "cnn_stage1", "cnn_stage2"),
    ("graph_depth", "graph_stage1", "graph_stage2"),
    ("shallow_graph_minus_cnn", "cnn_stage1", "graph_stage1"),
    ("deep_graph_minus_cnn", "cnn_stage2", "graph_stage2"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, expected):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(
            hashlib, "file_digest"
        ) else hashlib.sha256(handle.read()).hexdigest()
    require(actual == expected, f"Archive digest mismatch: {path.name}")
    return path


def archive_rows(source):
    docs = {
        name: json.loads(verified(source / name, sha).read_text(encoding="utf-8"))
        for name, sha in SOURCE_DIGESTS.items()
    }
    reg = docs["registration.json"]
    capture = docs["capture.json"]
    require(reg["query_access"] is reg["raw_gt_access"] is capture["query_access"] is False,
            "Released train/development access only")
    require(capture["backbone_updates"] == 0, "Historical capture must be frozen")
    expected = {f"{scene}-{seed}-{split}" for scene, split, seed in product(SCENES, SPLITS, SEEDS)}
    collections = (capture["rows"], docs["per-seed-metrics.json"])
    for rows in collections:
        require(len(rows) == len(expected) and {r["role"] for r in rows} == expected,
                "Incomplete or duplicate K10 archive roles")
    return reg, *({r["role"]: r for r in rows} for rows in collections)


def load_case(source, historical_capture, historical_readout, plan, role):
    for row in (historical_capture, historical_readout):
        require(role == f"{row['scene']}-{row['seed']}-{row['split']}", "K10 role mismatch")
    pack = torch.load(verified(source / f"{role}-features.pt", historical_capture["capture_sha256"]),
                      map_location="cpu", weights_only=True)
    state = torch.load(verified(source / f"{role}-heads.pt", historical_readout["checkpoint_sha256"]),
                       map_location="cpu", weights_only=True)
    require(pack["identity"]["role"] == role and
            pack["identity"]["frozen_state"] == historical_capture["frozen"], "Frozen identity mismatch")
    identity = digest({"policy": plan["policy"], "plan": plan, "input": linear_probe.fingerprint(pack)})
    require(state["identity"] == identity and state["cursor"] == plan["steps"] and
            state["checksum"] == linear_probe.fingerprint({k: v for k, v in state.items() if k != "checksum"}),
            "Frozen readout state mismatch")
    require(set(pack["features"]) == set(state["layers"]) == set(historical_readout["layers"]) == set(LAYERS),
            "Exact four-layer cohort required")
    prepared, labels, normalization = linear_probe.prepare(pack, plan)
    for name in LAYERS:
        require(normalization[name]["original_width"] == (128 if name.endswith("1") else 64),
                "Frozen layer width changed")
    for partition, count in (("train", 10), ("val", 5)):
        require(torch.bincount(labels[partition], minlength=plan["classes"]).tolist() == [count] * plan["classes"],
                "Released class axis or denominator changed")
    return pack, state, prepared, labels, normalization


def numpy_audit(raw, labels, columns, head, plan):
    """Independently refit explicit multiclass gradients on shifted FP64 features."""
    train, dev = (raw[role][:, columns].numpy().astype(np.float64) for role in ("train", "val"))
    anchor = train[0].copy()
    center = (train - anchor).mean(0)
    train, dev = (value - anchor - center for value in (train, dev))
    scale = np.sqrt((train ** 2).mean(0))
    scale = np.where(scale > plan["scale_floor"], scale, 1.0)
    train, dev = train / scale, dev / scale
    y, dev_y = (labels[role].numpy() for role in ("train", "val"))
    take_train = np.arange(len(y))
    take_dev = np.arange(len(dev_y))
    weight = np.zeros_like(head["weight"].numpy())
    bias = np.zeros_like(head["bias"].numpy())
    selected_step = head["best"]["step"]
    nlls = []
    decisions = {}
    maximum_state_error = 0.0
    for step in range(1, plan["steps"] + 1):
        logits = train @ weight.T + bias
        probability = np.exp(logits - logits.max(1, keepdims=True))
        probability /= probability.sum(1, keepdims=True)
        probability[take_train, y] -= 1
        weight -= plan["lr"] * (probability.T @ train / len(train) + plan["l2"] * weight)
        bias -= plan["lr"] * probability.mean(0)
        logits = dev @ weight.T + bias
        shifted = logits - logits.max(1, keepdims=True)
        nlls.append(float((np.log(np.exp(shifted).sum(1)) - shifted[take_dev, dev_y]).mean()))
        for endpoint, expected_step, target in (
            ("selected", selected_step, head["best"]), ("fixed500", plan["steps"], head),
        ):
            if step == expected_step:
                decisions[endpoint] = logits.argmax(1)
                for name, value in (("weight", weight), ("bias", bias)):
                    expected = target[name].numpy()
                    np.testing.assert_allclose(value, expected, rtol=1e-10, atol=1e-11)
                    maximum_state_error = max(maximum_state_error, float(np.max(np.abs(value - expected))))
    stored_nlls = [row["val_nll"] for row in head["history"]]
    np.testing.assert_allclose(nlls, stored_nlls, rtol=1e-10, atol=1e-11)
    require(int(np.argmin(nlls)) + 1 == selected_step, "Independent first minimum differs")
    return decisions, maximum_state_error, float(np.max(np.abs(np.subtract(nlls, stored_nlls))))


def paired_counts(before, after):
    return {
        "both_correct": int((before & after).sum()),
        "newly_correct": int((~before & after).sum()),
        "newly_wrong": int((before & ~after).sum()),
        "both_wrong": int((~before & ~after).sum()),
    }


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def seed_summary(paired):
    groups = {}
    for row in paired:
        keys = ("scene", "support_seed", "endpoint", "contrast", "class")
        key = tuple(row[field] for field in keys)
        groups.setdefault(key, []).append(row)
    output = []
    for key, rows in groups.items():
        require(len(rows) == 3 and {r["model_seed"] for r in rows} == set(SEEDS), "Seed group incomplete")
        values = [(r["newly_correct"] - r["newly_wrong"]) / r["denominator"] for r in rows]
        output.append(dict(zip(keys, key, strict=True), mean_delta_pp=100 * mean(values),
                           sample_sd_pp=100 * stdev(values), min_delta_pp=100 * min(values),
                           max_delta_pp=100 * max(values), positive=sum(v > 0 for v in values),
                           zero=sum(v == 0 for v in values), negative=sum(v < 0 for v in values)))
    return output


def run(source, output):
    started = perf_counter()
    require(not output.exists(), "Use a new output directory")
    require(not output.resolve().is_relative_to(source.resolve()), "Never write into the source archive")
    reg, captures, readouts = archive_rows(source)
    require(reg["plan"] == {"policy": linear_probe.POLICY_V2, "width": 64, "seed": 64,
                            "steps": 500, "lr": 0.1, "l2": 0.0001, "scale_floor": 1e-12},
            "Unexpected historical probe protocol")
    metrics, per_class, paired = [], [], []
    development, supports, development_points = {}, {}, {}
    reference_errors, trajectory_errors = [], []
    independent_seconds = 0.0
    audited_decisions = 0
    for scene, split, seed in product(SCENES, SPLITS, SEEDS):
        role = f"{scene}-{seed}-{split}"
        plan = dict(reg["plan"], classes=SCENES[scene])
        pack, state, prepared, labels, normalization = load_case(source, captures[role], readouts[role], plan, role)
        scope = dict(scene=scene, support_seed=split, model_seed=seed)
        identity = {part: linear_probe.fingerprint([pack["row_ids"][part], labels[part]])
                    for part in ("train", "val")}
        cohort = scene, split
        require(development.setdefault(cohort, identity["val"]) == identity["val"] and
                supports.setdefault(cohort, identity["train"]) == identity["train"],
                "Ordered development or support cohort differs")
        development_points.setdefault(cohort, dict(zip(pack["row_ids"]["val"].tolist(),
                                                       labels["val"].tolist(), strict=True)))
        predictions = {}
        for layer in LAYERS:
            head = state["layers"][layer]
            begin = perf_counter()
            decisions, state_error, trajectory_error = numpy_audit(
                pack["features"][layer], labels, normalization[layer]["columns"], head, plan,
            )
            independent_seconds += perf_counter() - begin
            reference_errors.append(state_error)
            trajectory_errors.append(trajectory_error)
            for endpoint, target in (("selected", head["best"]), ("fixed500", head)):
                step = head["best"]["step"] if endpoint == "selected" else plan["steps"]
                predictions[endpoint, layer] = (
                    prepared[layer]["val"] @ target["weight"].T + target["bias"]
                ).argmax(1).numpy()
                np.testing.assert_array_equal(predictions[endpoint, layer], decisions[endpoint])
                audited_decisions += len(labels["val"])
                value = linear_probe.metrics(prepared[layer]["val"], labels["val"], target["weight"], target["bias"])
                if endpoint == "selected":
                    prior = readouts[role]["layers"][layer]
                    require(prior["selected_step"] == step and
                            prior["metrics"]["val"]["confusion"] == value["confusion"], "Archived metrics disagree")
                correct = sum(row[i] for i, row in enumerate(value["confusion"]))
                fields = dict(scope, layer=layer, endpoint=endpoint, step=step)
                metrics.append(dict(fields, correct=correct, denominator=len(labels["val"]), oa=value["oa"],
                                    aa=value["aa"], nll=value["nll"], width=plan["width"],
                                    parameters=normalization[layer]["parameters"]))
                for index, support in enumerate(value["support"]):
                    per_class.append(dict(fields, **{"class": index + 1}, correct=value["confusion"][index][index],
                                          denominator=support, recall=value["recall"][index]))
        truth = labels["val"].numpy()
        for endpoint in ("selected", "fixed500"):
            for contrast, first, second in CONTRASTS:
                before, after = (predictions[endpoint, layer] == truth for layer in (first, second))
                for index in range(-1, SCENES[scene]):
                    mask = np.ones(len(truth), dtype=bool) if index < 0 else truth == index
                    counts = paired_counts(before[mask], after[mask])
                    denominator = int(mask.sum())
                    require(sum(counts.values()) == denominator, "Paired counts failed to reconcile")
                    paired.append(dict(scope, endpoint=endpoint, contrast=contrast,
                                       **{"class": "all" if index < 0 else index + 1}, denominator=denominator,
                                       first_correct=int(before[mask].sum()), second_correct=int(after[mask].sum()),
                                       **counts))
    development_overlap = {}
    for scene in SCENES:
        first, second = (development_points[scene, split] for split in SPLITS)
        common = first.keys() & second.keys()
        require(all(first[index] == second[index] for index in common), "Shared development label differs")
        development_overlap[scene] = dict(first_rows=len(first), second_rows=len(second), shared_rows=len(common),
                                          identical_order=development[scene, SPLITS[0]] ==
                                          development[scene, SPLITS[1]])
    output.mkdir(parents=True)
    for name, rows in (("endpoints", metrics), ("classes", per_class), ("paired", paired),
                       ("seed_summary", seed_summary(paired))):
        write_table(output / f"{name}.csv", rows)
    receipt = dict(source_sha256=SOURCE_DIGESTS, feature_packs=len(captures), archived_heads=4 * len(captures),
                   steps=reg["plan"]["steps"], primary_probe_updates=0,
                   independent_probe_updates=reg["plan"]["steps"] * 4 * len(captures),
                   independently_checked_predictions=audited_decisions,
                   max_parameter_error=max(reference_errors), max_trajectory_nll_error=max(trajectory_errors),
                   backbone_forwards=0, backbone_updates=0, query_reads=0, raw_gt_reads=0,
                   development_overlap=development_overlap,
                   independent_seconds=independent_seconds, total_seconds=perf_counter() - started)
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.source, args.out)


if __name__ == "__main__":
    main()
