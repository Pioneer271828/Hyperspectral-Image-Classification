"""Replay the accepted Xuzhou K5/V5 curriculum histories without data or model forwards."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

import torch

from compression.precision_recovery_audit import HEADS, _guard
from evaluation.classification_metrics import classification_metrics, metrics_from_confusion
from model.research_config import digest
from research_runtime import external_directory, require_frozen_code
from transfer.curriculum_cli import _code
from transfer.curriculum_factorial_real import ACCEPTED, ARMS, BUDGET, CASES, ORDER, SEEDS
from transfer.curriculum_observation_admission import CONDITIONS
from transfer.curriculum_real_audit import fp32
from transfer.xuzhou_multiscale import LR


ARCHIVE_PINS = {
    "SHA256SUMS": "704d0520bc68ae96bb2fb8da0077b7feee6ac4545d5ebeb34804b4d5f6f30274",
    "real/registration.json": "601c577f7ba221448b281714ffcad3971456c3dd2a662c3c6ca7f0faddf83923",
    "frozen/audit.json": "b9199f314ba54edff278386aec6267a1b1446a257a06c525a3aba10f9769b4b3",
    "table/production-evidence.json": "e8a32058047a4f744ba618189aba68f3bbe5c54f654af0f1bcac6f340ded9c9b",
    "table/real-factorial-effects.csv": "c209b10800512d91344b88aa5b6424623de9494caa45a80a86aef308144a4db0",
}
PAIR_ARMS = (("none", "s_only"), ("o_only", "s_plus_o"))
ENDPOINTS = ("selected", "last")
SELECTION = "first_min_full_devval_fused_NLL_each_update"


def pinned_bytes(pin, suffix):
    path = Path(pin["path"])
    if path.suffix != suffix:
        raise ValueError("Unexpected artifact format")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError("Artifact SHA-256 differs")
    return raw


def read(pin):
    return json.loads(pinned_bytes(pin, ".json"))


def archive_receipts(archive):
    payload = {
        name: pinned_bytes(dict(path=archive / name, sha256=sha), Path(name).suffix)
        for name, sha in ARCHIVE_PINS.items()
    }
    return json.loads(payload["real/registration.json"]), json.loads(payload["frozen/audit.json"])


def frozen_inputs(reg, audit):
    if (reg["protocol"] != "wp01_xuzhou_k5_v5" or reg["budget"] != BUDGET
            or reg["selection"] != SELECTION or reg["all_cases"] != list(CASES)
            or audit["producer"] != reg["commit"] or audit["status"] != "passed_real_mixed_factorial"
            or audit["registration"]["sha256"] != ARCHIVE_PINS["real/registration.json"]
            or any(receipt[key] for receipt in (reg, audit) for key in ("gt", "query", "optimizer_updates"))):
        raise ValueError("Different cohort, authorization, selection protocol or audit")
    cases = {case["case"]: case for case in CASES}
    if set(audit["cases"]) != set(cases):
        raise ValueError("Cohort has missing or unpaired cases")

    request = read(reg["request"])
    for group, key in (("sample", "registration"), ("observation", "registration")):
        if request[group][key]["sha256"] != ACCEPTED[group][key]:
            raise ValueError("Original registration identity differs")
    sample = read(request["sample"]["registration"])
    obs = read(request["observation"]["registration"])
    if (sample["source"] != reg["source"] or obs["source"] != reg["source"]
            or sample["support"] != reg["support"] or obs["train_support"] != reg["support"]
            or sample["validation"] != reg["validation"] or obs["validation"] != reg["validation"]
            or sample["selection"] != SELECTION or obs["selection"] != SELECTION
            or sample["exposures"] != obs["exposures"] or obs["validation_identity"] != reg["validation_identity"]):
        raise ValueError("Source, train support, exposure plan, development role or selection differs")
    plans = sample["exposures"]
    if {seed: p["plan_hash"] for seed, p in plans.items()} != reg["plan_hashes"]:
        raise ValueError("Frozen sample plan hashes differ")
    for seed, plan in plans.items():
        if (str(plan["seed"]) != seed or plan["updates"] != BUDGET or len(plan["events"]) != BUDGET
                or digest({k: v for k, v in plan.items() if k != "plan_hash"}) != plan["plan_hash"]):
            raise ValueError("Invalid frozen exposure schedule")

    admission = read(obs["prior"])
    policy = read(admission["policies"][ORDER])
    observations = policy["training"]
    if (policy["policy_hash"] != reg["observation_policy"] or len(observations) != BUDGET
            or obs["policy_hashes"][ORDER] != reg["observation_policy"]
            or sample["policies"][ORDER] != reg["sample_policy"]):
        raise ValueError("Frozen curriculum policy differs")
    bands = tuple(admission["original_band_ids"])
    if len(set(bands)) != len(bands) or len(bands) != 436:
        raise ValueError("Original band IDs differ")
    for record in observations:
        selected = tuple(record["selected_band_ids"])
        ordered = tuple(bands[position] for position in record["selected_positions"])
        if (selected != ordered or len(set(selected)) != len(selected)
                or record["source_band_count"] != len(bands)
                or digest({k: v for k, v in record.items() if k != "record_hash"}) != record["record_hash"]):
            raise ValueError("Frozen original band order or observation record differs")

    origin = read(reg["source"]["origin"])
    geometry_pin, = (
        pin for pin in origin["protected"].values() if Path(pin["path"]).name == "xuzhou-plan.json"
    )
    geometry = read(geometry_pin)
    if geometry["plan_hash"] != reg["preprocessing"]["plan"]:
        raise ValueError("Original tile geometry identity differs")
    tile_pixels = {}
    for tile in geometry["tiles"]:
        y0, y1, x0, x1 = tile["box"]
        tile_pixels[tile["id"]] = (y1 - y0) * (x1 - x0)
    return plans, policy, bands, tile_pixels, read(reg["controls"])


def authenticate_case(design, entry, controls, producer):
    name, arm = design["case"], design["arm"]
    if entry["case"] != design or entry["new"] != (arm == "s_plus_o"):
        raise ValueError("Unpaired case identity")
    if arm == "s_plus_o":
        if entry["producer"] != producer:
            raise ValueError("Unexpected combination producer")
        return entry["attempts"]
    control = controls["cases"][name]
    expected_order = "off" if arm == "none" else ORDER
    category = "observation" if arm == "o_only" else "sample"
    if (entry["original_case"] != control["original_case"]
            or control["original_case"] != f"s{design['seed']}-{expected_order}"
            or entry["producer"] != control["producer"]
            or entry["history_sha256"] != control["history_sha256"]
            or control["registration"]["sha256"] != ACCEPTED[category]["registration"]
            or control["audit"]["sha256"] != ACCEPTED[category]["audit"]):
        raise ValueError("Unpaired or unauthenticated historical control")
    return control["attempts"]


def checkpoint_contract(attempts, history, reg, plan):
    checkpoints = {}
    for stage, end in (("prefix", reg["prefix"]), ("full", BUDGET)):
        status = read(attempts[stage])
        raw = pinned_bytes(status["checkpoint"], ".pt")
        packet = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        spec = packet["spec"]
        selected = min(history[:end], key=lambda row: row["validation"]["nll"])["step"]
        if (status["status"] != "passed" or status["new_updates"] != end
                or spec["scheduler"] is not None or spec["lr"] != LR
                or [group["lr"] for group in packet["optimizer"]["param_groups"]] != [LR]
                or spec["selection"] != SELECTION or spec["source_state"] != reg["state"]
                or spec["exposure_hash"] != plan["plan_hash"] or spec["torch_seed"] != plan["seed"]
                or packet["selected_step"] != selected or digest(packet["history"]) != digest(history[:end])):
            raise ValueError("Archived optimizer, selection or checkpoint history differs")
        checkpoints[stage] = status["checkpoint"]["sha256"]
    return checkpoints


def scores(row, classes, support):
    actual = metrics_from_confusion(row["confusion"], classes)
    recall = [part["recall"] for part in actual["per_class"]]
    counts = [part["support"] for part in actual["per_class"]]
    if (row["oa"] != actual["oa"] or row["count"] != actual["count"]
            or row["support"] != counts or row["recall"] != recall
            or counts != support or not math.isfinite(row["nll"]) or row["nll"] < 0):
        raise ValueError("Development confusion, support or metrics differ")
    return actual


def replay_case(design, entry, plan, policy, bands, tile_pixels, labels, support):
    history = entry["history"]
    if len(history) != BUDGET or digest(history) != entry["history_sha256"]:
        raise ValueError("Missing events or unsealed history")
    seed, arm = design["seed"], design["arm"]
    restricted = arm in ("o_only", "s_plus_o")
    reweighted = arm in ("s_only", "s_plus_o")
    events, classes = [], sorted(set(labels.values()))
    seen, visits, band_visits, joint, condition_counts = (Counter() for _ in range(5))
    masses, weight_changes = defaultdict(list), defaultdict(list)
    support_band_visits, distinct_tiles = Counter(), set()
    band_total = pixel_total = 0
    aligned = zip(history, plan["events"], policy["training"], strict=True)
    for number, (row, event, obs) in enumerate(aligned, 1):
        if event["step"] != number or any(row[k] != v for k, v in event.items()):
            raise ValueError("Missing or reordered training sample event")
        ids = tuple(event["support_ids"])
        tile = event["tile_id"]
        selected = bands
        if restricted:
            selected = tuple(obs["selected_band_ids"])
            observed = row["observation"]
            forward = row["forward_evidence"]
            if (observed["policy_hash"] != policy["policy_hash"] or observed["record_hash"] != obs["record_hash"]
                    or observed["selected_band_count"] != len(selected)
                    or tuple(forward["band_ids"]) != selected or forward["band_count"] != len(selected)):
                raise ValueError("Executed original band IDs differ")
        elif "observation" in row:
            raise ValueError("Unexpected restricted observation in full-band arm")
        if ("applied_weights" in row) != (arm != "o_only"):
            raise ValueError("Missing or foreign FP32 loss-mask evidence")
        applied = row.get("applied_weights", row["weights"])
        class_step = defaultdict(list)
        for support_id, weight, used in zip(ids, row["weights"], applied, strict=True):
            if (not math.isfinite(weight) or weight <= 0 or fp32(weight) != used
                    or (not reweighted and used != 1.0)):
                raise ValueError("Invalid archived FP32 supervision mass")
            class_id = labels[support_id]
            class_step[class_id].append(used)
            visits[class_id] += 1
            masses[class_id].append(used)
            weight_changes[class_id].append(abs(used - 1.0))
            support_band_visits[class_id] += len(selected)
            seen[support_id] += 1
        if any(abs(math.fsum(values) - len(values)) > 2e-7 * len(values) for values in class_step.values()):
            raise ValueError("Class normalization differs")
        if not math.isfinite(row["loss"]):
            raise ValueError("Non-finite archived training loss")
        val = scores(row["validation"], classes, support)
        band_visits.update(selected)
        joint[tile, ids, selected] += 1
        distinct_tiles.add(tile)
        count = len(selected)
        condition_counts[count] += 1
        band_total += count
        pixel_total += count * tile_pixels[tile]
        events.append(dict(
            seed=seed, arm=arm, step=number, ordered_band_ids_sha256=digest(selected),
            active_bands=count, cumulative_bands=band_total,
            cumulative_pixel_bands=pixel_total, cumulative_support_visits=seen.total(),
            cumulative_distinct_support=len(seen), cumulative_distinct_tiles=len(distinct_tiles),
            training_loss=row["loss"], fused_oa=val["oa"], fused_aa=val["aa"], fused_nll=row["validation"]["nll"],
            fused_confusion=val["confusion_matrix"],
            exposure={cls: dict(raw=visits[cls], effective=math.fsum(masses[cls]),
                                weight_deviation=math.fsum(weight_changes[cls]), band_visits=support_band_visits[cls])
                      for cls in classes},
        ))
    selected_step = min(events, key=lambda e: e["fused_nll"])["step"]
    if any(entry["endpoints"][which]["step"] != step
           for which, step in (("selected", selected_step), ("last", BUDGET))):
        raise ValueError("Archived first-minimum selection differs")
    return events, band_visits, joint, condition_counts, selected_step


def exposures_equal(left, right):
    return left[1] == right[1] and left[2] == right[2]


def compare_exposures(replayed, require_equal):
    pairs = {}
    blocked = []
    for seed in SEEDS:
        arms = {arm: replayed[f"s{seed}-{arm}"] for arm in ARMS}
        for left, right in PAIR_ARMS:
            if (not exposures_equal(arms[left], arms[right])
                    or any(a["ordered_band_ids_sha256"] != b["ordered_band_ids_sha256"]
                           for a, b in zip(arms[left][0], arms[right][0], strict=True))):
                raise ValueError("Unequal actual exposure within the sample contrast")
            pairs[(seed, left, right)] = (arms[left][0], arms[right][0])
        if not exposures_equal(arms["none"], arms["o_only"]):
            blocked.append(seed)
    if require_equal and blocked:
        raise ValueError("Equal-exposure factorial refused: actual joint sample and band exposure differs")
    return pairs, blocked


def endpoint_rows(audit, reg, replayed, classes):
    rows = []
    for name, entry in audit["cases"].items():
        for which in ENDPOINTS:
            end = entry["endpoints"][which]
            if set(end["conditions"]) != set(CONDITIONS):
                raise ValueError("Incomplete set of archived endpoint conditions")
            for cond, record in end["conditions"].items():
                original = audit["source"][cond]
                if (record["condition_record"] != reg["validation_identity"][cond]
                        or record["blocks"] != original["blocks"] or record["targets"] != original["targets"]
                        or set(record["predictions"]) != set(HEADS)):
                    raise ValueError("Development endpoint membership, condition or head differs")
                for head in HEADS:
                    actual = classification_metrics(record["targets"], record["predictions"][head], classes)
                    proved = record["metrics"][head]
                    if any(actual[k] != proved[k] for k in ("confusion_matrix", "oa", "aa", "per_class")):
                        raise ValueError("Archived endpoint classifications differ from predictions")
                    event = replayed[name][0][end["step"] - 1]
                    if cond == "full" and head == "fused" and (
                        event["fused_confusion"] != actual["confusion_matrix"] or event["fused_nll"] != proved["nll"]
                    ):
                        raise ValueError("Full-view fusion endpoint disagrees with event")
                    for label, part in zip(classes, actual["per_class"], strict=True):
                        rows.append(dict(case=name, endpoint=which, step=end["step"], condition=cond, head=head,
                                         oa=actual["oa"], aa=actual["aa"], nll=proved["nll"],
                                         correct=actual["confusion_matrix"][label - 1][label - 1], **part))
    return rows


def endpoint_guards(audit, classes):
    rows = []
    cases = audit["cases"]
    for seed in SEEDS:
        name = f"s{seed}-s_plus_o"
        for point in ENDPOINTS:
            for condition in CONDITIONS:
                for arm in ("none", "s_only", "o_only"):
                    before = cases[f"s{seed}-{arm}"]["endpoints"][point]["conditions"][condition]
                    after = cases[name]["endpoints"][point]["conditions"][condition]
                    result = _guard(before, after, classes, audit["small_classes"])
                    if result != audit["guards"][name][point][condition][arm]:
                        raise ValueError("Archived three-head endpoint protection differs")
                    rows.append(dict(seed=seed, point=point, condition=condition, control=arm, heads=result))
    return rows


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--require-equal-factorial", action="store_true")
    args = parser.parse_args()
    code = _code(args.expected_commit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Run this archive review on CPU only")
    out = external_directory(args.out)
    archive = args.archive.resolve(strict=True)
    if out.exists() or archive in out.parents:
        raise ValueError("A new output directory outside the original archive is required")

    reg, audit = archive_receipts(archive)
    plans, policy, bands, tile_pixels, controls = frozen_inputs(reg, audit)
    labels = {row["index"]: row["label"] for row in reg["support"]}
    classes = sorted(set(labels.values()))
    validation = Counter(reg["validation"]["labels"])
    support = [validation[c] for c in classes]
    if len(labels) != 45 or classes != list(range(1, 10)) or support != [5] * len(classes):
        raise ValueError("Unexpected Xuzhou K5/V5 class support")
    replayed, checkpoints = {}, {}
    for design in CASES:
        name = design["case"]
        entry = audit["cases"][name]
        attempts = authenticate_case(design, entry, controls, reg["commit"])
        plan = plans[str(design["seed"])]
        replay = replay_case(design, entry, plan, policy, bands, tile_pixels, labels, support)
        checkpoints[name] = checkpoint_contract(attempts, entry["history"], reg, plan)
        replayed[name] = replay
    pairs, blocked = compare_exposures(replayed, args.require_equal_factorial)
    endpoints = endpoint_rows(audit, reg, replayed, classes)
    guards = endpoint_guards(audit, classes)

    events, class_events, paired = [], [], []
    totals = {}
    for name, (trajectory, _, _, conditions, selected) in replayed.items():
        for row in trajectory:
            events.append({k: v for k, v in row.items() if k not in ("fused_confusion", "exposure")}
                          | dict(selected=int(row["step"] == selected)))
            for index, label in enumerate(classes):
                class_events.append(dict(seed=row["seed"], arm=row["arm"], step=row["step"], class_id=label,
                                         fused_correct=row["fused_confusion"][index][index], dev_support=support[index],
                                         **row["exposure"][label]))
        last = trajectory[-1]
        totals[name] = dict(selected_step=selected, final_step=BUDGET,
                            active_band_histogram=dict(sorted(conditions.items())),
                            bands=last["cumulative_bands"], pixel_bands=last["cumulative_pixel_bands"],
                            support_visits=last["cumulative_support_visits"],
                            distinct_support=last["cumulative_distinct_support"])
    for (seed, base, arm), (before, after) in pairs.items():
        for a, b in zip(before, after, strict=True):
            paired.append(dict(seed=seed, control=base, arm=arm, step=a["step"],
                               fused_oa_delta=b["fused_oa"] - a["fused_oa"],
                               fused_aa_delta=b["fused_aa"] - a["fused_aa"],
                               fused_nll_delta=b["fused_nll"] - a["fused_nll"],
                               **{f"class_{label}_correct_delta": b["fused_confusion"][i][i] - a["fused_confusion"][i][i]
                                  for i, label in enumerate(classes)}))

    summary = dict(
        status="passed_archive_review", commit=code["commit"], archive_pins=ARCHIVE_PINS,
        archive_producer=reg["commit"], audit_producer=audit["adapter"], selection=SELECTION,
        original_checkpoint_pins=checkpoints, adam_lr=LR, lr_evidence_steps=[reg["prefix"], BUDGET],
        schedule="constant_no_scheduler", real_events=len(events), matched_sample_events=len(paired),
        fused_class_events=len(class_events), endpoint_class_rows=len(endpoints),
        endpoint_three_head_guard_rows=len(guards), cases=totals,
        strict_equal_exposure_factorial_seed_eligible=[seed for seed in SEEDS if seed not in blocked],
        unequal_exposure_factorial_seeds=blocked, intermediate_heads=["fused"],
        individual_small_class_events_available=False, endpoint_heads=list(HEADS),
        optimizer_updates=0, model_forwards=0, gt=0, query=0,
    )
    require_frozen_code(code)
    out.mkdir()
    write_csv(out / "event-trajectory.csv", events)
    write_csv(out / "fused-class-trajectory.csv", class_events)
    write_csv(out / "paired-sample-trajectory.csv", paired)
    write_csv(out / "three-head-endpoints.csv", endpoints)
    for name, value in (("summary.json", summary), ("endpoint-protection.json", guards)):
        (out / name).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
