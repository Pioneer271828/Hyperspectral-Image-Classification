"""Read the accepted HongHu #470 fitting archive without opening predictions or weights."""

from itertools import product
import json
import math
import re

from research_runtime import hash_file
from transfer.p4_three_arm_contract import ARMS, CONDITIONS, PROTECTION, SEEDS, UNSEEN
from transfer.p4_three_arm_review import HEADS, paired_outcomes


PRODUCER = "dda35af86a5ca10955caf8057918cd84151f2188"
PROTOCOL = "cuda_deterministic_fp64_sparse_weight_accum_v4"
REVIEW = "496771cb1d047cb710026f20428ab4ccf546ac64420a5e3615de50df3b8a597b"
ACCEPTED = "cfaf44742c364bd5bca800a505481976a9ef7672cb4caacf7b72fba61c406b21"
TICKET = "e6a4da06c98bfaa4e1586ef59e8ee93cde9f80e5047c575abc52fb0c30a41f62"
APPROVAL = "03bc1d5a9873036c80d641f79abc9a9567a5c8093b6f31bb1ef4358540133935"
RECEIPTS = {"lxc": "6c4b442a60d6393d80ab94331f01a5e6382d172d679e4ad49b8fdf11626184cc",
            "rmvision": "aa886841a1da1f174b17621b5b8cf34cbd00ff23e986f26b7e7ffc57a2881fb2"}
HOST = {64: "lxc", 512: "rmvision", 2048: "lxc"}
STEPS = list(range(30, 1501, 30))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pin(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def read(root, name, checksum):
    path = root / name
    require(path.is_file() and path.resolve() == path and path.is_relative_to(root) and pin(checksum)
            and hash_file(path) == checksum, f"Changed or missing fitting evidence: {name}")
    data = json.loads(path.read_bytes())
    require(hash_file(path) == checksum, f"Fitting evidence changed while opening: {name}")
    return data


def case_id(seed, arm):
    return f"s2048-k5-scratch-m{seed}-{arm}"


def population(observed):
    require(set(observed) == {"train", "val"}
            and all(row["labels"] == 110 and row["per_class"] == 5 and pin(row["sha256"])
                    for row in observed.values())
            and observed["train"]["sha256"] != observed["val"]["sha256"], "Fitting population or role differs")
    return observed["train"]["sha256"], observed["val"]["sha256"]


def verify_case(audit, seed, arm, host, published):
    case = audit["case"]
    require(case["id"] == case_id(seed, arm) and case["arm"] == arm and case["model_seed"] == seed
            and case["support_seed"] == 2048 and case["sampler_seed"] == 64 and case["k"] == 5
            and case["method"] == "scratch" and case["protocol"] == PROTOCOL
            and case["physical_uuid"] == host["uuid"] and audit["numeric"]["physical_uuid"] == host["uuid"]
            and audit["numeric"]["protocol"] == PROTOCOL and audit["scope_sha256"] == host["scope"]["sha256"],
            "Fitting case, host, support or numerical contract differs")
    require(audit["status"] == "passed" and audit["class_count"] == 22
            and audit["optimizer_updates"] == 1500 and audit["completed_resume_updates"] == 0
            and audit["audit_optimizer_updates"] == 0 and audit["validation_steps"] == STEPS
            and audit["raw_gt_loaded"] is audit["query_accessed"] is False,
            "Fitting audit budget, evaluation schedule or role differs")
    events = audit["fitting"]["validation_nll"]["events"]
    require([event["step"] for event in events] == STEPS
            and all(math.isfinite(event["fused_nll"]) for event in events)
            and min(events, key=lambda event: event["fused_nll"])["step"] == audit["selected_step"]
            and audit["selected_step"] == published["selected_step"]
            and (audit["selected_step"] == 1500) == published["selected_is_last"],
            "Fitting selected state does not match first minimum validation NLL")
    require(all(pin(audit["state_sha256"][k]) for k in ("initial", "selected", "last"))
            and all(pin(v) for v in (case["pair_sha256"], case["observation_sha256"], audit["guarded_blocks_sha256"],
                                    audit["initialization"]["base_initial_state_sha256"],
                                    audit["exposure"]["support_order_sha256"]))
            and audit["initialization"]["copied_keys"] == []
            and audit["coverage_participation"]["parameter_count"] == (0 if arm == "none" else 194)
            and set(audit["observations"]) == set(CONDITIONS), "Fitting checkpoint or observation identity differs")
    require(published["host"] == HOST[seed] and published["seed"] == seed and published["arm"] == arm
            and set(published["observations"]) == set(CONDITIONS), "Published fitting case differs")
    for view in CONDITIONS:
        heads = audit["observations"][view]["heads"]
        require(set(heads) == set(published["observations"][view]) == set(HEADS), "Missing fitting head")
        require(all(all(heads[head][key] == value for key, value in saved.items())
                    for head, saved in published["observations"][view].items()), "Published fitting score differs")


def load(root):
    accepted = read(root, "merged-acceptance.json", ACCEPTED)
    published = read(root, "paired-review.json", REVIEW)
    roster = {(seed, arm): case_id(seed, arm) for seed, arm in product(SEEDS, ARMS)}
    require(accepted["status"] == "passed_host_merge" and accepted["optimizer_updates"] == 13500
            and accepted["ticket_sha256"] == TICKET and accepted["query_accessed"] is False
            and set(accepted["cases"]) == set(published["cases"]) == set(roster.values())
            and {h: row["sha256"] for h, row in accepted["receipts"].items()} == RECEIPTS,
            "Expected the complete authorized nine-case fitting archive")
    require(published["producer_commit"] == PRODUCER and published["acceptance_sha256"] == ACCEPTED
            and published["authority_sha256"] == APPROVAL and published["ticket_sha256"] == TICKET
            and published["verified_updates"] == 13500 and published["case_count"] == 9
            and published["conditions"] == list(CONDITIONS) and published["primary_conditions"] == list(UNSEEN)
            and published["protection"] == PROTECTION
            and published["query_accessed"] is published["raw_gt_loaded"] is False,
            "Published fitting archive is foreign or outside the allowed role")
    hosts = {h: read(root, f"{h}/host-acceptance.json", checksum) for h, checksum in RECEIPTS.items()}
    for name, host in hosts.items():
        subset = {key: {k: v for k, v in entry.items() if k != "host"}
                  for key, entry in accepted["cases"].items() if entry["host"] == name}
        require(host["host"] == name and host["ticket_sha256"] == TICKET and host["cases"] == subset
                and host["query_accessed"] is host["raw_gt_loaded"] is False
                and set(subset) == {key for (seed, _), key in roster.items() if HOST[seed] == name},
                "Fitting host ownership or acceptance differs")
    audits, pairs, split, selected = {}, {}, set(), set()
    for (seed, arm), key in roster.items():
        reference = accepted["cases"][key]
        require(reference["updates"] == 1500 and pin(reference["identity"]), "Fitting case is incomplete")
        audit = read(root, f"{HOST[seed]}/{key}/audit.json", reference["audit_sha256"])
        verify_case(audit, seed, arm, hosts[HOST[seed]], published["cases"][key])
        audit_case = audit["case"]
        roles = population(audit["populations"])
        split.add((*roles, audit_case["observation_sha256"], audit["guarded_blocks_sha256"]))
        selected.add(audit["state_sha256"]["selected"])
        pairing = (audit_case["pair_sha256"], audit["initialization"]["base_initial_state_sha256"],
                   audit["exposure"]["support_order_sha256"])
        require(pairs.setdefault(seed, pairing) == pairing, "A fitted arm changed initialization or exposure")
        audits[seed, arm] = audit
    require(len(split) == 1 and len(selected) == 9, "Fitting population or selected states were mixed")
    comparisons = paired_outcomes(list(audits.values()))
    require(comparisons == published["comparisons"]
            and published["hypothesis_supported"] == all(row["passed"] for row in comparisons.values()),
            "Recomputed registered fitting result differs")
    return audits, published, {key: value["audit_sha256"] for key, value in accepted["cases"].items()}
