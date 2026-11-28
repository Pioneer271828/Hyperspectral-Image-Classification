"""Read-only WP01 analysis of joint exposure, chronology and historical difficulty."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from model.research_config import digest
from research_runtime import external_directory, write_json
from scripts.review_wp01_k5v5_trajectory import (
    archive_receipts, compare_exposures, frozen_inputs, read, replay_case, scores,
)
from transfer.curriculum_cli import _code
from transfer.curriculum_factorial_real import ARMS, SEEDS
from transfer.curriculum_joint_order import OrderedExposure, OrderedObservation, build_orders
from transfer.curriculum_observation_admission import RestrictedObservation


OBS_REGISTRATION = "45f5badb8579413cd1b28cfc74949420d8d2150b251a64e8e86a0fbd0747cd11"
OBS_AUDIT = "1ccf81149b4fcc17d9e95cd5515368e4cfff8565e65871e480a2158f28a43eaf"
ORDERS = ("fixed", "random", "easy_to_hard", "hard_to_easy")
CLASSES = list(range(1, 10))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pin_at(folder, name, sha):
    return read({"path": folder / name, "sha256": sha})


def identity(event, mask, metadata):
    return event["tile_id"], event["anchor"], tuple(event["support_ids"]), tuple(mask), metadata


def rank(values):
    ranks = [0.] * len(values)
    groups = defaultdict(list)
    for i, value in enumerate(values):
        groups[value].append(i)
    cursor = 0
    for _, indexes in sorted(groups.items()):
        center = cursor + (len(indexes) - 1) / 2
        for i in indexes:
            ranks[i] = center
        cursor += len(indexes)
    return ranks


def spearman(x, y):
    require(len(x) == len(y), "Association columns differ")
    if len(x) < 2:
        return None
    a, b = rank(x), rank(y)
    u, v = mean(a), mean(b)
    norm = math.sqrt(sum((z-u)**2 for z in a) * sum((z-v)**2 for z in b))
    return sum((p-u)*(q-v) for p, q in zip(a, b, strict=True)) / norm if norm else None


def grouped(rows):
    values = defaultdict(list)
    for event, columns in rows:
        values[event].append(columns)
    return values


def difficulty_summary(rows):
    groups = grouped(rows)
    event_means = [list(map(mean, zip(*visits, strict=True))) for visits in groups.values()]
    predictors = [row[0] for row in event_means]
    outcomes = ("loss", "fused_errors", *(f"class_{i}_errors" for i in CLASSES))
    repeat_differences = [mean(v[1] for v in visits[1:]) - visits[0][1]
                          for visits in groups.values() if len(visits) > 1]
    return {
        "events": len(rows), "unique_joint_events": len(groups), "repeat_events": len(rows) - len(groups),
        "repeated_joint_keys": len(repeat_differences),
        "repeat_minus_first_loss": mean(repeat_differences) if repeat_differences else None,
        "teacher_difficulty_rank_association": {
            name: spearman(predictors, [row[i] for row in event_means])
            for i, name in enumerate(outcomes, 1)
        },
    }


def compare_prefixes(left, right):
    """A strict chronological comparison needs the same accumulated full event bag."""
    balance = Counter()
    same_slot = different_band = 0
    orders_differ = False
    strict = []
    matched = []
    substituting = defaultdict(list)
    for step, (a, b) in enumerate(zip(left, right, strict=True), 1):
        (ka, la, na, ca), (kb, lb, nb, cb) = a, b
        balance[ka] += 1
        balance[kb] -= 1
        for k in (ka, kb):
            if balance[k] == 0:
                balance.pop(k, None)
        orders_differ |= ka != kb
        delta = [y-x for x, y in zip(ca, cb, strict=True)]
        if not balance and orders_differ:
            strict.append({"step": step, "fused_nll_delta": nb-na, "correct_delta": delta})
        if ka == kb:
            same_slot += 1
            matched.append((ka, [lb-la, nb-na, *delta]))
        if ka[:3] == kb[:3] and len(ka[3]) != len(kb[3]):
            different_band += 1
            wider_minus_narrower = lb-la if len(kb[3]) > len(ka[3]) else la-lb
            key = (ka[:3], *sorted((ka[3], kb[3])))
            substituting[key].append(wider_minus_narrower)
    matches = grouped(matched)
    exact = [list(map(mean, zip(*values, strict=True))) for values in matches.values()]
    return {
        "same_joint_multiset_at_end": not balance, "same_joint_event_same_step": same_slot,
        "unique_same_step_joint_keys": len(matches), "strict_equal_bag_different_order": strict,
        "same_joint_event_matched_means": (
            dict(zip(("training_loss_delta", "fused_nll_delta", *(f"class_{i}_correct_delta" for i in CLASSES)),
                     map(mean, zip(*exact, strict=True)), strict=True)) if exact else None
        ),
        "same_sample_different_band_step": different_band, "distinct_band_substitution_keys": len(substituting),
        "wider_minus_narrower_training_loss": (
            mean(mean(v) for v in substituting.values()) if substituting else None
        ),
    }


def observation_panel(folder, factorial, plans, bands):
    reg = pin_at(folder, "registration.json", OBS_REGISTRATION)
    audit = pin_at(folder, "audit.json", OBS_AUDIT)
    require(reg["state"] == factorial["state"] and reg["source"] == factorial["source"]
            and reg["validation"] == factorial["validation"] and reg["validation_identity"] == factorial["validation_identity"]
            and reg["selection"] == factorial["selection"] and reg["exposures"] == plans
            and not any(v[k] for v in (reg, audit) for k in ("gt", "query", "optimizer_updates"))
            and audit["registration"]["sha256"] == OBS_REGISTRATION
            and audit["status"] == "passed_independent_real_observation", "Observation cohort differs")
    prior = read(reg["prior"])
    policies = {name: read(prior["policies"][name]) for name in ORDERS}
    require(set(audit["cases"]) == {f"s{seed}-{name}" for seed in SEEDS for name in ORDERS},
            "Incomplete observation cases")
    trajectories = {}
    spectra = {}
    for seed in SEEDS:
        plan = plans[str(seed)]
        for name, policy in policies.items():
            require(reg["policy_hashes"][name] == policy["policy_hash"]
                    and digest({k:v for k,v in policy.items() if k != "policy_hash"}) == policy["policy_hash"],
                    "Observation policy differs")
            entry = audit["cases"][f"s{seed}-{name}"]
            require(entry["case"] == dict(case=f"s{seed}-{name}", seed=seed, order=name)
                    and entry["updates"] == 2*reg["budget"]
                    and {k:v["new_updates"] for k,v in entry["stage_costs"].items()} == dict(
                        full=reg["budget"], prefix=reg["prefix"], resume=reg["budget"]-reg["prefix"], completed=0),
                    "Wrong observation case or registered update counts")
            output = []
            for step, (event, executed, mask) in enumerate(
                    zip(plan["events"], entry["history"], policy["training"], strict=True), 1):
                ids = tuple(mask["selected_band_ids"])
                evidence = executed["forward_evidence"]
                require(all(executed[k] == v for k,v in event.items()) and event["step"] == step
                        and all(w == 1.0 for w in executed["weights"])
                        and tuple(bands[i] for i in mask["selected_positions"]) == ids
                        and digest({k:v for k,v in mask.items() if k != "record_hash"}) == mask["record_hash"]
                        and executed["observation"]["policy_hash"] == policy["policy_hash"]
                        and executed["observation"]["record_hash"] == mask["record_hash"]
                        and tuple(evidence["band_ids"]) == ids and evidence["band_count"] == len(ids)
                        and evidence["metadata_sha256"] == mask["selected_metadata_hash"]
                        and math.isfinite(executed["loss"]), "Executed observation differs")
                joint = identity(event, ids, mask["selected_metadata_hash"])
                fingerprint = evidence["spectral_sha256"]
                require(spectra.setdefault(joint, fingerprint) == fingerprint,
                        "Repeated joint event has a different executed spectrum")
                validation = executed["validation"]
                stats = scores(validation, CLASSES, [5]*9)
                counts = [row[i] for i,row in enumerate(stats["confusion_matrix"])]
                output.append((joint, executed["loss"], validation["nll"], counts))
            require(min(entry["history"], key=lambda row: row["validation"]["nll"])["step"] == entry["selected"]["step"],
                    "Original observation selection differs")
            trajectories[seed, name] = output
    return trajectories, audit


def design_audit(plans, native, teacher, observations, mixed_audit):
    design = []
    policy = RestrictedObservation(native)
    masks = policy.to_dict()["training"]
    for seed in SEEDS:
        raw = plans[str(seed)]
        plan = SimpleNamespace(to_dict=lambda: deepcopy(raw), updates=raw["updates"])
        orders, witness = build_orders(plan, policy, teacher)
        orders["original"] = list(range(plan.updates))
        o_case = mixed_audit["cases"][f"s{seed}-o_only"]
        archived = observations[seed, "easy_to_hard"]
        exact_keys = [identity(e, m["selected_band_ids"], m["selected_metadata_hash"])
                      for e,m in zip(raw["events"], masks, strict=True)]
        require([r[0] for r in archived] == exact_keys
                and len(o_case["history"]) == len(archived)
                and all(a[1] == b["loss"] and a[2] == b["validation"]["nll"]
                        for a,b in zip(archived, o_case["history"], strict=True)
                        ), "Published original order is not the archived O-only trajectory")
        for name, order in orders.items():
            e = OrderedExposure(plan, order).to_dict()["events"]
            v = OrderedObservation(policy, order).to_dict()["training"]
            got = [identity(row, m["selected_band_ids"], m["selected_metadata_hash"])
                   for row,m in zip(e, v, strict=True)]
            require(got == [exact_keys[i] for i in order] and Counter(got) == Counter(exact_keys)
                    and [row["step"] for row in e] == list(range(1, plan.updates+1)),
                    "Ordered worker preflight changed the joint multiset or cursor")
        design.append(dict(seed=seed, original_archived=True, original_slot_sha256=digest(orders["original"]),
                           executable_arms=list(ARMS), **witness))
    return design


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expected-commit", required=True)
    p.add_argument("--factorial", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    code = _code(args.expected_commit)
    out = external_directory(args.out)
    require(not out.exists(), "Use a fresh output directory")
    reg, audit = archive_receipts(args.factorial)
    plans, policy, bands, areas, _ = frozen_inputs(reg, audit)
    request = read(reg["request"])
    sample = read(request["sample"]["registration"])
    teacher = read(sample["teacher"])
    require(teacher["teacher_state"] == reg["state"]
            and digest({k:v for k,v in teacher.items() if k != "score_hash"}) == teacher["score_hash"],
            "Frozen training-support teacher differs")
    scores_by_id = dict(zip(teacher["support"]["indices"], teacher["losses"], strict=True))
    labels = {row["index"]: row["label"] for row in reg["support"]}
    require(scores_by_id.keys() == labels.keys() and all(math.isfinite(v) and v >= 0 for v in scores_by_id.values()),
            "Teacher scores must cover exactly the released training support")
    replayed = {}
    difficulties = []
    for seed in SEEDS:
        plan = plans[str(seed)]
        for arm in ARMS:
            name = f"s{seed}-{arm}"
            entry = audit["cases"][name]
            replayed[name] = replay_case(dict(case=name, seed=seed, arm=arm), entry, plan, policy, bands, areas, labels, [5]*9)
            rows = []
            for e, obs, trace in zip(plan["events"],policy["training"],replayed[name][0],strict=True):
                masked = arm in ("o_only", "s_plus_o")
                ids = obs["selected_band_ids"] if masked else bands
                key = identity(e, ids, obs["selected_metadata_hash"] if masked else "full")
                class_errors = [5-row[i] for i,row in enumerate(trace["fused_confusion"])]
                difficulty = mean(scores_by_id[i] for i in e["support_ids"])
                rows.append((key,[difficulty,trace["training_loss"],sum(class_errors),*class_errors]))
            difficulties.append(dict(seed=seed, arm=arm, **difficulty_summary(rows)))
    _, blocked = compare_exposures(replayed, require_equal=False)
    observed, _ = observation_panel(args.observations, reg, plans, bands)
    pairs = [dict(seed=seed, control=a, arm=b, **compare_prefixes(observed[seed,a], observed[seed,b]))
             for seed in SEEDS for a,b in combinations(ORDERS,2)]
    design = design_audit(plans, policy, teacher, observed, audit)
    out.mkdir()
    write_json(out/"order-identifiability.json", dict(commit=code["commit"], executed_updates=0, forwards=0, query=0, gt=0,
               design=design, historical_factorial_unequal_exposure=blocked,
               historical_teacher_difficulty=difficulties, historical_observation_order=pairs))


if __name__ == "__main__":
    main()
