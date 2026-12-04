"""Run only the approved Xuzhou scale-16 fixed-radius comparison."""
import argparse
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import torch

from model.research_config import digest
from research_runtime import code_snapshot, require_frozen_code
from scripts import run_native_released_points as cli
from transfer import native_released_campaign as campaign
from transfer import native_released_real as real
from transfer import p4_runtime_device as p4
from transfer import registered_development as transport
from transfer.native_scale_campaign import packet, read
from transfer.wp07_fixed_radius_registration import PAIRED_DEVICE, validate_parent
from transfer.xuzhou_multiscale_audit import _exact

APPROVED_PLAN = "929f53389dd8ad67c91bbe003eef8fbe49a4a9eaf8c7ebd3125ae1e0ea385ea8"
PRIOR_ENGINEERING = "e33b5b30765e8932e94fc0a0e82eb50abe0ea312"
MIN_FREE = 56_000_000
HISTORIC_PER_CASE = 4_056_987
HISTORIC_SINGLE = 1_378_505
CUSHION = 4_000_000
EXECUTION_AUTHORITY = "wp07_scale16_fixed_radius_batch_authority_v1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def report_event(event, **values):
    print(json.dumps(dict(event=event, time=stamp(), **values), sort_keys=True), flush=True)


def validate_launch_authority(approval, code, destination, backup):
    expected = {"schema": EXECUTION_AUTHORITY, "decision": "approved",
                "engineering_commit": code["commit"], "source_hash": code["source_hash"],
                "scientific_plan_sha256": APPROVED_PLAN, "destination": str(destination),
                "backup": str(backup), "physical_uuid": PAIRED_DEVICE, "optimizer_updates": 372,
                "runtime_resource_policy": "telemetry_only", "query_authorized": False, "raw_gt_authorized": False}
    require(approval == expected, "The execution authority does not bind the exact radius launch")


def release(root, preflight, case, destination, code, route, *, fixture=False):
    return transport._json_new(root / (destination.name + "-release.json"), {
        "schema": real.ENGINEERING_RELEASE if fixture else real.RELEASE,
        "decision": "approved", "source_commit": code["commit"], "source_hash": code["source_hash"],
        "preflight": preflight, "case_sha256": digest(case), "destination": str(destination),
        "optimizer_updates": case["planned_updates"], "physical_uuid": PAIRED_DEVICE,
        "protocol": p4.CUDA_FP64_WEIGHT, "raw_gt_authorized": False, "query_authorized": False, "route": route})


def qualify(scratch, code):
    from tests.native_released_bank_fixture import fixture
    with TemporaryDirectory(dir=scratch) as directory:
        temporary = Path(directory)
        pins, intake = fixture(temporary, code, design=real.FIXED_RADIUS_DESIGN)
        pin = pins["xuzhou"]
        cases = [case for case in read(pin, temporary)["draft"]["cases"] if case["model_seed"] == 64]
        require(len(cases) == 2, "Missing both synthetic radius arms")
        records = []
        for case in cases:
            proof = {}
            final = []
            for route, phases in (("full", ("full","completed")), ("split", ("prefix","resume","completed"))):
                dest = temporary / f"{case['arm']}-{route}"
                permit = release(temporary, pin, case, dest, code, route, fixture=True)
                stages = [read(cli.real_stage(temporary, dest, pin, permit, case["id"], phase, code, PAIRED_DEVICE,
                                             intake=intake, telemetry_only=True), temporary) for phase in phases]
                require(stages[-1]["updates"] == 0 and stages[-1]["device_telemetry"]["physical_uuid"] == PAIRED_DEVICE,
                        "Same physical GPU or terminal zero-update qualification failed")
                value = packet(stages[-1]["checkpoint"], temporary)
                final.append(value)
                proof[route] = [stage["updates"] for stage in stages]
            require(all(_exact(final[0][k],final[1][k]) for k in final[0] if k != "registration"),
                    "Same-card continuous and split fixture result differ")
            records.append(dict(arm=case["arm"], phase_updates=proof, selected_step=final[0]["selected"]["step"]))
    return records


def storage(root, backups, pending, per_case, single, extra=0):
    free = min(shutil.disk_usage(path).free for path in (root, backups))
    expected = per_case * 2 * pending + single + CUSHION + extra
    require(free >= expected, f"Persistent capacity below remaining case/backup envelope ({free} < {expected})")
    return free


def archive_one(output, expected):
    with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz", compresslevel=3) as archive:
        for file in expected:
            archive.add(file, arcname=file.name, recursive=False)
    with output.open("rb") as stream, tarfile.open(fileobj=stream, mode="r:gz") as archive:
        require(archive.getnames() == [path.name for path in expected], "Restoration member inventory differs")
        for file in expected:
            with archive.extractfile(file.name) as restored:
                require(sha(restored.read()) == sha(file.read_bytes()), f"Restoration bytes differ for {file.name}")
    return output.stat().st_size


def export_audit(value, stage_data, storage_data):
    return {k: value[k] for k in ("case","optimizer_updates","completed_resume_updates","selected_step","fused_nll",
                                 "head_metrics","released_train_exposures","source_state","parameters","timing")} | {
        "initial_state": value["initialization"]["state"], "phase_data": stage_data, "storage": storage_data,
        "validation_events":[0,31,62], "query_reads":0}


def run(args, code):
    root, backups = args.runs.resolve(strict=True), args.backups.resolve(strict=True)
    require(root.stat().st_dev == backups.stat().st_dev, "Expected the reviewed single persistent volume budget")
    require(not args.out.exists() and not args.backup.exists()
            and args.out.resolve().parent == root and args.backup.resolve().parent == backups,
            "Expected fresh registered persistent staging and backup locations")
    authority = dict(zip(("path","sha256"), args.execution_authority, strict=True))
    validate_launch_authority(read(authority, root), code, args.out, args.backup)
    payload = args.draft.read_bytes()
    require(sha(payload) == APPROVED_PLAN, "Scientific registration bytes differ from the authorized draft")
    draft = json.loads(payload)
    validate_parent(root, draft)
    require(shutil.disk_usage(root).free >= MIN_FREE, "Persistent startup minimum of 56,000,000 bytes unavailable")
    clock = perf_counter()
    seed_cases = {(row["model_seed"],row["arm"]):row for row in draft["draft"]["cases"]}
    order = [(seed, arm) for index, seed in enumerate((64,512,2048))
             for arm in (("radius1","radius2") if index % 2 == 0 else ("radius2","radius1"))]
    require(seed_cases.keys() == set(order) and sum(row["planned_updates"] for row in seed_cases.values()) == 372,
            "Unexpected scientific pair inventory")
    report_event("qualification_started", free_bytes=shutil.disk_usage(root).free, gpu="LXC GPU0")
    qualification = qualify(args.scratch, code)
    report_event("qualification_passed", cases=qualification)
    free_before = shutil.disk_usage(root).free
    require(free_before >= MIN_FREE, "Persistent startup minimum unavailable after GPU qualification")
    args.out.mkdir()
    args.backup.mkdir()
    draft_path = args.out / "scientific-registration.json"
    with draft_path.open("xb") as stream:
        stream.write(payload)
    pin = transport._pin(draft_path)
    require(pin["sha256"] == APPROVED_PLAN, "Persistent scientific registration does not match the draft")
    old = dict(engineering=PRIOR_ENGINEERING, utilization_ceiling_pct=60, free_memory_min_mib=12288)
    new = dict(engineering=code["commit"], utilization_ceiling_pct=None, free_memory_min_mib=None)
    launch = dict(scientific_plan_sha256=pin["sha256"], scientific_diff=[], previous=old, current=new,
                  previous_metadata_sha256=digest(old), current_metadata_sha256=digest(new),
                  execution_authority_sha256=authority["sha256"],
                  device="LXC GPU0", physical_identity_verified=True, launch_free_bytes=free_before,
                  qualification=qualification, optimizer_updates_upper_bound=372, case_order=[seed_cases[k]["id"] for k in order])
    transport._json_new(args.out / "launch.json", launch)
    summary = dict(schema="wp07_scale16_radius_real_development_v1", launch=launch, cases=[])
    prior_case_sizes = [HISTORIC_PER_CASE]
    largest_single = HISTORIC_SINGLE
    for index, key in enumerate(order):
        case = seed_cases[key]
        destination = args.out / case["id"].replace("/", "-")
        approval = release(args.out, pin, case, destination, code, "split")
        report_event("case_entered", case=case["id"], free_bytes=storage(root, backups, len(order)-index,
                                                                         max(prior_case_sizes), largest_single))
        stages = []
        for phase, updates in (("prefix",31), ("resume",31), ("completed",0)):
            tick = perf_counter()

            def on_update(step):
                report_event("optimizer_update", case=case["id"], phase=phase, step=step)

            receipt = cli.real_stage(root, destination, pin, approval, case["id"], phase, code, PAIRED_DEVICE,
                                     telemetry_only=True, progress=on_update)
            stage = read(receipt, root)
            checkpoint = Path(stage["checkpoint"]["path"])
            size = checkpoint.stat().st_size
            largest_single = max(largest_single, size)
            require(stage["updates"] == updates, "Stage produced a different training budget")
            telemetry = stage["device_telemetry"]
            require(telemetry["physical_uuid"] == PAIRED_DEVICE, "The measured card differs from GPU0")
            stages.append(dict(phase=phase, updates=updates, bytes=size, seconds=perf_counter()-tick,
                               free_memory_mib=telemetry["free_mib"], utilization_pct=telemetry["utilization"],
                               checkpoint_sha256=stage["checkpoint"]["sha256"]))
            report_event("stage_persisted", case=case["id"], stage=stages[-1])
            still_to_write = (3-len(stages)) * max(largest_single, HISTORIC_SINGLE)
            current = sum(row["bytes"] for row in stages)
            storage(root, backups, len(order)-index-1, max(prior_case_sizes), largest_single,
                    extra=current + 2*still_to_write + 150_000)
        tick = perf_counter()
        audited = campaign.audit_case(root, dict(case, preflight=pin, sha256=digest(case), **{
            "destination":str(destination), "updates":62}), approval, code, intake=None,
            cli=SimpleNamespace(arithmetic=partial(cli.arithmetic, telemetry_only=True)))
        audit_seconds = perf_counter()-tick
        members = [path for path in sorted(destination.iterdir()) if path.suffix in (".pt",".json")]
        case_bytes = sum(path.stat().st_size for path in members)
        members.extend((draft_path, Path(approval["path"]), args.out / "launch.json"))
        prior_case_sizes.append(case_bytes)
        archive = args.backup / (destination.name + ".tar.gz")
        space_before_archive = storage(root, backups, len(order)-index-1, max(prior_case_sizes), largest_single,
                                       extra=sum(path.stat().st_size for path in members)+150_000)
        tick = perf_counter()
        audit_case_data = export_audit(audited, stages, dict(raw_case_bytes=case_bytes, free_bytes_before_backup=space_before_archive,
                                      backup_bytes=archive_one(archive, members),
                                      backup_sha256=sha(archive.read_bytes()), backup_members=len(members),
                                      backup_seconds=perf_counter()-tick, audit_seconds=audit_seconds,
                                      free_bytes_after_backup=shutil.disk_usage(root).free))
        summary["cases"].append(audit_case_data)
        transport._json_new(args.out / (destination.name+"-deidentified-audit.json"), audit_case_data)
        report_event("case_archived", case=case["id"], selected_step=audited["selected_step"],
                     free_bytes=shutil.disk_usage(root).free)
    for seed in (64,512,2048):
        pair = [row for row in summary["cases"] if row["case"].split("/")[1] == str(seed)]
        require(len(pair) == 2 and all(pair[0][k] == pair[1][k] for k in ("source_state","initial_state","parameters")),
                "The two radii do not share initialization and capacity")
    summary.update(optimizer_updates=sum(row["optimizer_updates"] for row in summary["cases"]),
                   completed_resume_updates=0, query_reads=0, raw_gt_reads=0, elapsed_seconds=perf_counter()-clock)
    require(summary["optimizer_updates"] == 372, "Incomplete real budget")
    transport._json_new(args.scratch/"complete.json", summary)
    report_event("finished", optimization_updates=372, wall_seconds=summary["elapsed_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "backups", "draft", "scratch", "out", "backup"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--execution-authority", required=True, nargs=2, metavar=("PATH","SHA256"))
    args = parser.parse_args()
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == args.expected_commit and args.scratch.resolve().is_relative_to(Path("/dev/shm")),
            "Unexpected worker source or scratch location")
    torch.set_num_threads(1)
    try:
        run(args, code)
    except Exception as error:
        report_event("failed", failure=type(error).__name__, reason=str(error))
        raise


if __name__ == "__main__":
    main()
