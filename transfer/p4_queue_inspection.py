"""Resolve an approved P4 queue from durable ownership and committed stages."""

from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path

from transfer import p4_full_budget_campaign as campaign
from transfer import p4_independent_acceptance as acceptance
from transfer import p4_independent_queue as queue
from transfer import p4_independent_registration as scope
from transfer import p4_resource_migration as migration
from transfer import p4_resource_takeover as custody


STATES = ("completed", "running", "not_dispatched", "failed_zero_updates", "unresolved")
SCHEMA = "wp05_p4_queue_status_v1"


@contextmanager
def snapshot_lease(out):
    """Use the writer's lease inode without creating files on the inspected volume."""
    scope.require(out == out.resolve(), "Queue directory cannot traverse symlinks")
    if not out.exists():
        yield True
        return
    path = out / ".coordinator.lock"
    scope.require(path.is_file() and not path.is_symlink(), "Queue coordinator lease is missing or unsafe")
    with path.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def expected_owner(item, resource, release):
    out = Path(resource["execution"])
    value = dict(resource=item, worker_owner=campaign.owner(out, resource["science"]["path"],
                                                            resource["science"]["sha256"]))
    if release is not None:
        value["release"] = release
    return value


def case_status(item, resource, science, slot, case):
    out = Path(resource["execution"])
    case_id = case["id"]
    sha = resource["science"]["sha256"]
    folder = campaign.bound_folder(out, case)
    stage_root = out / "stages" / case_id
    scope.require(stage_root == stage_root.resolve(), "Case stage directory cannot traverse symlinks")
    result = dict(case=case_id, slot=slot, committed_updates=0)
    if not any((folder.exists(), stage_root.exists(), any((out / "logs").glob(f"{case_id}-*")))):
        return dict(result, state="not_dispatched")
    result["committed_updates"] = campaign.case_progress(science, out, case, sha)
    absent, zero, uncertain = [], [], []
    for index, stage in enumerate(queue.stages(science)):
        prefix = stage_root / f"{index:02d}"
        proof = prefix.with_suffix(".receipt.json")
        intent = prefix.with_suffix(".intent.json")
        committed = queue.evidence(out, case, science, sha, stage)
        if proof.exists() or committed is not None:
            scope.require(intent.is_file() and not intent.is_symlink(), "Committed stage has no safe intent")
            binding = campaign.read(intent)
            attempts = sorted(stage_root.glob(f"{prefix.name}.*.attempt.json"))
            scope.require(bool(attempts) and campaign.read(attempts[-1]) == binding, "Latest stage attempt differs")
            for n, attempt in enumerate(attempts, 1):
                scope.require(attempt == stage_root / f"{prefix.name}.{n:04d}.attempt.json"
                              and not attempt.is_symlink(), "Unsafe stage attempt")
                acceptance.verify_attempt(item, out, case, slot, stage, index, n, campaign.read(attempt))
            if proof.exists():
                scope.require(not proof.is_symlink() and committed is not None
                              and campaign.read(proof) == {"attempt": scope.pin(intent), "evidence": committed},
                              "Stage receipt differs from its committed evidence")
            else:
                absent.append(index)
        elif intent.exists():
            scope.require(not intent.is_symlink(), "Unsafe dispatch intent")
            binding = campaign.read(intent)
            path, operation, start, until = stage
            scope.require(all(binding[k] == v for k, v in dict(resource_sha256=item["sha256"], case=case_id,
                          slot=slot, path=path, operation=operation, start=start, until=until).items()),
                          "Unfinished dispatch identity differs")
            try:
                queue.confirmed_migration_wait(out, prefix, binding, binding)
            except (ValueError, OSError):
                uncertain.append(index)
            else:
                zero.append(index)
        elif any(stage_root.glob(f"{prefix.name}.*.attempt.json")):
            uncertain.append(index)
    if (folder / "audit.json").is_file() and not absent and not uncertain:
        accepted, pin, _ = acceptance.reconstruct_case(item, resource, science, case, slot)
        scope.require(accepted["optimizer_updates"] == result["committed_updates"], "Case audit counter differs")
        return dict(result, state="completed", audit=pin)
    if zero and not absent and not uncertain and not result["committed_updates"]:
        return dict(result, state="failed_zero_updates", proven_zero_update_stages=zero)
    return dict(result, state="unresolved", recoverable_receipt_stages=absent,
                unconfirmed_stages=uncertain, proven_zero_update_stages=zero)


def read_owner(out):
    path = out / "resource-owner.json"
    scope.require(path.is_file() and not path.is_symlink(), "Queue owner is missing or unsafe")
    return campaign.read(path)


def migrated_scope(item, release, resource, science, record):
    origin = Path(resource["execution"])
    scope.require(record["schema"] == custody.SCHEMA and record["parent_execution"] == str(origin),
                  "Takeover belongs to a different origin")
    control = custody.verify_record(record)
    original_owner = expected_owner(item, resource, release)
    scope.require(campaign.read(control / "original-resource-owner.bytes") == original_owner
                  and campaign.read(origin / "owner.json") == original_owner["worker_owner"],
                  "Archived origin registration differs")
    plan = scope.read(record["migration"])
    scope.require(plan["parent_resource"] == item and plan["parent_release"] == release
                  and plan["parent_science"] == resource["science"] and plan["control"] == str(control)
                  and plan["parent_execution"] == str(origin) and plan["cases"] == record["cases"]
                  and plan["prior_owner_sha256"] == record["prior_owner_sha256"]
                  and scope.read(record["authority"]) == migration.release_for(record["migration"], plan),
                  "Takeover does not bind the approved origin and successor")
    migration.reference(plan)
    successor = scope.read(plan["migrated_science"])
    reg = scope.read(plan["registration"])
    old_cases = {c["id"]: c for c in science["cases"]}
    proofs = migration.qualified(plan, science)
    scope.require(successor == migration.expected_science(plan, science, old_cases, proofs, reg,
                  Path(plan["registration"]["path"])), "Migrated science projection differs")
    scope.require(migration.locations(plan, control)[0] == origin, "Invalid successor location")
    custody.untouched(origin, record["cases"])
    return plan, successor, migration.retained_parent(plan, transferred=True)


def published_receipt(out, item, release, resource, rows, retained=None):
    path = out / ("migration-acceptance.json" if retained is not None else "independent-acceptance.json")
    if not path.exists():
        return None
    scope.require(path.is_file() and not path.is_symlink(), "Published acceptance is unsafe")
    report = scope.read(scope.pin(path))
    proof = {r["audit"]["path"]: r["audit"]["sha256"] for r in rows if r["state"] == "completed"}
    scope.require(report["status"] == "passed" and report["resource_scope"] == item
                  and report["science_scope"] == resource["science"] and report.get("release") == release
                  and report["cases"] == len(rows) == len(proof) and report["case_audits"] == proof
                  and report["optimizer_updates"] == sum(r["committed_updates"] for r in rows)
                  and report["audit_optimizer_updates"] == report["completed_resume_updates"] == 0
                  and report["raw_gt_loaded"] is report["query_accessed"] is False,
                  "Published queue acceptance differs from the committed cases")
    if retained is not None:
        scope.require(report["retained_original"] == retained
                      and report["combined_reference"] == dict(cases=20, optimizer_updates=2400,
                                                                predecessor_compatible=False),
                      "Published takeover does not preserve the original cases")
    return scope.pin(path)


def inspect(item, release):
    resource = scope.read(item)
    science = scope.validate(resource)
    scope.validate_release(item, resource, release)
    origin = Path(resource["execution"])
    result = dict(schema=SCHEMA, protocol=science["policy"], origin=item, original_release=release,
                  original_execution=str(origin), approved_updates=science["budget"]["planned_optimizer_updates"])
    retained, marker, official = None, None, None
    with ExitStack() as leases:
        stable = leases.enter_context(snapshot_lease(origin))
        if not stable:
            # A lease owns the transition or the live queue. Do not infer case
            # state or dispatch eligibility from incomplete on-disk snapshots.
            return dict(result, status="running", observed_cases=[], committed_updates=None,
                        eligible_cases=[], reason="coordinator_lease_held")
        out = origin
        if origin.exists():
            owner = read_owner(origin)
            if owner.get("schema") == custody.SCHEMA:
                marker = owner
                plan, successor, retained = migrated_scope(item, release, resource, science, marker)
                out = Path(plan["execution"])
                if not leases.enter_context(snapshot_lease(out)):
                    return dict(result, status="running", active_execution=str(out), takeover=marker,
                                observed_cases=[], committed_updates=None, eligible_cases=[],
                                reason="successor_coordinator_lease_held")
                item, release = marker["migration"], marker["authority"]
                resource = dict(execution=str(out), science=plan["migrated_science"], slots=plan["slots"],
                                classes=resource["classes"])
                science = successor
            else:
                scope.require(owner == expected_owner(item, resource, release), "Original resource owner differs")
        if out.exists():
            owner = expected_owner(item, resource, release)
            scope.require(read_owner(out) == owner and campaign.read(out / "owner.json") == owner["worker_owner"],
                          "Active queue owner differs from the released registration")
        roster = {case["id"]: case for case in science["cases"]}
        rows = [case_status(item, resource, science, slot, roster[c])
                for slot, spec in resource["slots"].items() for c in spec["cases"]]
        official = published_receipt(out, item, release, resource, rows, retained)
        if retained is not None:
            scope.require(len(retained["cases"]) == 10 and set(retained["cases"]).isdisjoint(roster)
                          and retained["optimizer_updates"] == 1200, "Retained queue cardinality differs")
            rows.extend(dict(case=c, state="completed", committed_updates=120, slot=scope.GPU6,
                             retained_origin=True) for c in retained["cases"])
    states = Counter(r["state"] for r in rows)
    committed = sum(r["committed_updates"] for r in rows)
    scope.require(len({r["case"] for r in rows}) == len(rows) and committed <= result["approved_updates"],
                  "Queue roster or committed budget differs")
    status = next((state for state in ("unresolved", "failed_zero_updates", "not_dispatched")
                   if states[state]), "completed")
    return dict(result, status=status, active_execution=str(out), active_release=release,
                takeover=marker, acceptance=official, observed_cases=rows,
                counts={state: states[state] for state in STATES}, committed_updates=committed,
                eligible_cases=[r["case"] for r in rows if r["state"] == "not_dispatched" and status == "not_dispatched"])
