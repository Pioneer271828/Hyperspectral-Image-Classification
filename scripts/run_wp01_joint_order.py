"""Register, check and execute a fixed joint-order WP01 factorial on released roles."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

import torch

from compression.registered_precision_recovery import stages
from model.research_config import digest
from research_runtime import external_directory, require_frozen_code
from scripts.review_wp01_k5v5_trajectory import archive_receipts, frozen_inputs, replay_case
from transfer import matched_route_admission as admission, registered_development as dev
from transfer.curriculum_cli import _code
from transfer.curriculum_exposure import ExposurePlan
from transfer.curriculum_factorial import ARMS
from transfer.curriculum_factorial_real import SEEDS
from transfer.curriculum_joint_order import FORMAT, JointOrderRun, OrderedObservation, build_orders, new_run
from transfer.curriculum_observation_admission import RestrictedObservation, audited_forward, bind_sample, _verify_view
from transfer.curriculum_real import runtime
from transfer.g3_training import state_hash
from transfer.observation_policy import ObservationPolicy
from transfer.sample_curriculum import score_training_support
from transfer.xuzhou_multiscale import LR, SEED, execute_stage, read_stage
from transfer.xuzhou_multiscale_audit import _exact, _packet


def historical_inputs(archive, code):
    reg, audit = archive_receipts(Path(archive))
    metadata_plans, raw_policy, bands, pixels, controls = frozen_inputs(reg, audit)
    request = admission.read(reg["request"])
    sample, source, scene, record, plans = bind_sample(request["sample"]["registration"], code)
    policy = RestrictedObservation(raw_policy)
    policy.validate(scene, record, reg["budget"])
    labels = {row["index"]: row["label"] for row in reg["support"]}
    if any(plan.to_dict() != metadata_plans[seed] for seed, plan in plans.items()):
        raise ValueError("Published exposure plans differ from the loaded development input")
    statuses = []
    for seed in SEEDS:
        name = f"s{seed}-o_only"
        case = dict(case=name, seed=seed, arm="o_only")
        replay_case(case, audit["cases"][name], metadata_plans[str(seed)], raw_policy, bands, pixels, labels, [5]*9)
        statuses.append({stage: admission.read(pin) for stage, pin in controls["cases"][name]["attempts"].items()})
    teacher = admission.read(sample["teacher"])
    return source, scene, record, plans, policy, teacher, real_budget(reg["budget"], reg["prefix"], statuses)


def real_budget(budget, prefix, statuses):
    # Historical O-only used the exact event pool. Reserve extra bytes for all-head history per event.
    maximum_prefix = max(Path(row["prefix"]["checkpoint"]["path"]).stat().st_size for row in statuses)
    maximum_full = max(Path(row[stage]["checkpoint"]["path"]).stat().st_size
                       for row in statuses for stage in ("full", "resume", "completed"))
    prefix_bytes = maximum_prefix + prefix * 4096 + 32768
    full_bytes = maximum_full + budget * 4096 + 32768
    cases = 4 * len(statuses)
    primary = cases * (prefix_bytes + 3*full_bytes) + 4*1024**2
    elapsed = 4 * sum(row[key] for group in statuses for row in group.values() for key in
                      ("restore_or_prepare_seconds", "update_loop_seconds", "checkpoint_finish_seconds"))
    return dict(trajectories=cases, updates_per_trajectory=budget, split_prefix=prefix,
                main_updates=cases*budget, additional_split_updates=cases*budget, maximum_updates=2*cases*budget,
                completion_updates=0, validation_context_forwards=2*cases*budget*5,
                validation_support_accesses=2*cases*budget*45, restore_validation_events=4*cases,
                restore_validation_context_forwards=4*cases*5, restore_validation_support_accesses=4*cases*45,
                maximum_historical_prefix_bytes=maximum_prefix, maximum_historical_full_bytes=maximum_full,
                estimated_primary_bytes=primary, backup_bytes=primary, atomic_write_bytes=full_bytes,
                minimum_recoverable_bytes=2*primary+full_bytes,
                historical_projected_serial_seconds=elapsed,
                estimated_serial_seconds_range=[round(elapsed), round(1.75*elapsed)])


def synthetic_inputs(request, teacher=None):
    req = admission.read(request)
    if set(req) != {"weights", "sidecar", "development", "exposure"}:
        raise ValueError("Exact shipped synthetic fixture pins required")
    scene, record, _ = dev.load_development(req["development"])
    if (scene.classes not in (3, 9, 22) or len(scene.bands.band_ids) > 16
            or max(scene.plan["shape"]) > 160 or scene.dataset == "xuzhou"):
        raise ValueError("Only bounded synthetic fixtures can run without real launch authorization")
    value = admission.read(req["exposure"])
    plan = ExposurePlan(scene, record, value, expected_plan_hash=value["plan_hash"])
    plan.require_eligible()
    if plan.updates not in (24, 48):
        raise ValueError("Use the bounded 24 or 48 step synthetic fixture")
    source = dev._load_source(req["weights"], req["sidecar"])
    if teacher is None:
        teacher = score_training_support(source, scene, record, expected_teacher_state=state_hash(source))
    obs = ObservationPolicy.freeze(
        scene, record, updates=plan.updates,
        training_configs=[{"mode": "none"}, {"mode": "random_subset", "keep_fraction": .5}],
        train_seed=64, validation_seed=512,
    )
    return source, scene, record, {str(value["seed"]): plan}, obs, teacher, None


def design(inputs):
    source, scene, record, plans, observation, teacher, forecast = inputs
    if (teacher["teacher_state"] != state_hash(source)
            or teacher["score_hash"] != digest({k: v for k, v in teacher.items() if k != "score_hash"})):
        raise ValueError("Fixed teacher/source score identity differs")
    trials, witnesses = {}, {}
    rows = observation.to_dict()["training"]
    for seed, plan in sorted(plans.items()):
        order, witness = build_orders(plan, observation, teacher)
        pixel_bands = 0
        for event, observed in zip(plan.to_dict()["events"], rows, strict=True):
            y0, y1, x0, x1 = scene.plan["tiles"][event["tile_id"]]["box"]
            pixel_bands += (y1-y0)*(x1-x0)*len(observed["selected_band_ids"])
        witnesses[seed] = dict(witness, pixel_bands=pixel_bands)
        witness = witnesses[seed]
        for arm, slots in order.items():
            trials[f"s{seed}-{arm}"] = (seed, (arm, slots, observation, witness))
    first = next(iter(plans.values()))
    prefix = 7 if forecast else 2
    return dict(
        budget=first.updates, prefix=prefix, maximum_updates=2*len(trials)*first.updates,
        source_state=state_hash(source), native_plans={k: p.plan_hash for k, p in plans.items()},
        observation_policy=observation.policy_hash, teacher_scores=teacher["score_hash"], witnesses=witnesses,
        cases=list(trials), forecast=forecast, lr=LR, selection="first_min_full_devval_fused_NLL_each_update",
        endpoint_steps=["selected", "last"], endpoint_classes=record["classes"],
        query=0, gt=0, optimizer_updates=0,
    ), trials


def register(scope, path, root, code):
    root = external_directory(root)
    if root.exists():
        raise ValueError("A fresh independent registration directory is required")
    if scope == "real":
        archive = Path(path).resolve(strict=True)
        if archive in root.parents or root in archive.parents:
            raise ValueError("Registration cannot overlap the original archive")
        locator = str(archive)
        inputs = historical_inputs(locator, code)
    else:
        locator = path
        inputs = synthetic_inputs(locator)
    value, trials = design(inputs)
    source, scene, record, plans, _, teacher, _ = inputs
    contracts = {case: new_run(source, scene, record, plans[seed], trial).contract_hash
                 for case, (seed, trial) in trials.items()}
    require_frozen_code(code)
    root.mkdir()
    teacher_pin = dev._json_new(root/"teacher.json", teacher) if scope == "synthetic" else None
    return dev._json_new(root/"registration.json", dict(
        **value, format=FORMAT, root=str(root), scope=scope, locator=locator,
        commit=code["commit"], source_hash=code["source_hash"], runtime=runtime(),
        contracts=contracts, teacher=teacher_pin,
    ))


def registered(pin, code):
    value = admission.read(pin)
    root = external_directory(value["root"])
    if (value["format"] != FORMAT or value["scope"] not in ("real", "synthetic")
            or Path(pin["path"]) != root/"registration.json" or value["runtime"] != runtime()
            or (value["commit"], value["source_hash"]) != (code["commit"], code["source_hash"])):
        raise ValueError("Wrong registered code, runtime, role or path")
    if value["scope"] == "real":
        inputs = historical_inputs(value["locator"], code)
    else:
        if Path(value["teacher"]["path"]) != root/"teacher.json":
            raise ValueError("Synthetic teacher must come from this registration")
        inputs = synthetic_inputs(value["locator"], admission.read(value["teacher"]))
    expected, trials = design(inputs)
    if any(value[key] != expected[key] for key in expected) or set(value["contracts"]) != set(trials):
        raise ValueError("Joint schedule, teacher, roles or budget differs from registration")
    return root, value, inputs, trials


def preflight(pin, code, out):
    root, value, inputs, trials = registered(pin, code)
    out = external_directory(out)
    if out.exists() or out == root or root in out.parents or out in root.parents:
        raise ValueError("A fresh separate preflight directory is required")
    source, scene, record, plans, native, _, _ = inputs
    checked = set()
    graph_shapes = {}
    observation = native.to_dict()["training"]
    for plan in plans.values():
        for event, raw in zip(plan.to_dict()["events"], observation, strict=True):
            key = (event["tile_id"], tuple(raw["selected_band_ids"]))
            if key in checked:
                continue
            checked.add(key)
            tile = scene.plan["tiles"][event["tile_id"]]
            view = native.view(scene, record, tile, phase="training", step=event["step"])
            if len(key[1]) not in graph_shapes:
                with torch.no_grad():
                    _, seen = audited_forward(source, scene, record, tile, view, raw)
                graph_shapes[len(key[1])] = seen["graph_features_sha256"]
            else:
                _verify_view(scene, record, tile, "training", view, raw)
    out.mkdir()
    rows = {}
    initial_heads = None
    for case, (seed, trial) in trials.items():
        run = new_run(source, scene, record, plans[seed], trial)
        if run.contract_hash != value["contracts"][case]:
            raise ValueError("Fresh zero-step contract differs")
        file = out/f"{case}-step-0.pt"
        sha = run.save(file)
        restored = JointOrderRun.load(source, scene, record, file, plan=plans[seed], trial=trial,
                                      selector_seed=SEED, expected_sha256=sha, expected_contract_hash=run.contract_hash)
        if (restored.completed or restored.optimizer.state or restored.selected_step is not None
                or state_hash(restored.model) != value["source_state"]
                or not torch.equal(restored.torch_rng, run.torch_rng)
                or restored.rng.bit_generator.state != run.rng.bit_generator.state
                or restored.ledger.snapshot() != run.ledger.snapshot()):
            raise ValueError("Zero-step state, optimizer, initialization or cursor differs")
        if initial_heads is None:
            run._evaluate(run.model)
            initial_heads = run.recent_validation[-1]
        rows[case] = dict(sha256=sha, bytes=file.stat().st_size, initialized_state=value["source_state"], updates=0)
    require_frozen_code(code)
    return dev._json_new(out/"preflight.json", dict(
        status="passed", registration=pin, cases=rows, unique_train_views_checked=len(checked),
        original_graph_audited_at_each_band_count=graph_shapes, audited_train_forwards=len(graph_shapes),
        initial_full_development_heads=initial_heads,
        real_optimizer_updates=0, gt=0, query=0,
    ))


def authorize_real(root, pin, value, launch):
    if launch is None:
        raise ValueError("Real updates require a separate explicit launch authorization")
    approval = admission.read(launch)
    if (set(approval) != {"registration", "preflight", "maximum_updates", "approved", "backup_root"}
            or approval["approved"] is not True or approval["registration"] != pin
            or approval["maximum_updates"] != value["maximum_updates"]):
        raise ValueError("Real launch authorization does not bind this exact design and budget")
    ready = admission.read(approval["preflight"])
    if (ready["status"] != "passed" or ready["registration"] != pin
            or set(ready["cases"]) != set(value["cases"]) or ready["real_optimizer_updates"] != 0):
        raise ValueError("Real launch requires the zero-update preflight for this registration")
    backup = Path(approval["backup_root"]).resolve(strict=True)
    if backup == root or backup in root.parents or root in backup.parents:
        raise ValueError("A separate persistent backup destination is required")
    for path in (root, backup):
        kind = subprocess.check_output(["stat", "-f", "-c", "%T", path], text=True).strip()
        if kind in ("tmpfs", "ramfs"):
            raise ValueError("Real launch requires persistent primary and backup storage")
    forecast = value["forecast"]
    used = sum(path.stat().st_size for path in (root/"attempts").rglob("*.pt") if path.is_file())
    remaining_primary = max(0, forecast["estimated_primary_bytes"] - used) + forecast["atomic_write_bytes"]
    if root.stat().st_dev == backup.stat().st_dev:
        enough = shutil.disk_usage(root).free >= remaining_primary + forecast["backup_bytes"]
    else:
        enough = (shutil.disk_usage(root).free >= remaining_primary
                  and shutil.disk_usage(backup).free >= forecast["backup_bytes"])
    if not enough:
        raise ValueError("Insufficient measured recoverable storage for the registered cohort")


def run_stage(pin, code, case, stage, prior=None, launch=None):
    root, value, inputs, trials = registered(pin, code)
    if value["scope"] == "real":
        authorize_real(root, pin, value, launch)
    if case not in trials:
        raise ValueError("Unknown registered seed and arm")
    source, scene, record, plans, _, _, _ = inputs
    seed, trial = trials[case]
    return execute_stage(
        root, pin, case, stage, prior, value=value, baseline=source, scene=scene, record=record,
        plan=plans[seed], arms={case: trial}, stages=stages(value["budget"], value["prefix"]),
        run_factory=new_run, run_type=JointOrderRun,
    )


def complete(pin, code):
    root, value, inputs, trials = registered(pin, code)
    intervals = stages(value["budget"], value["prefix"])
    rows, updates = {}, 0
    for case in trials:
        receipts, packets = {}, {}
        for stage, (_, end, previous) in intervals.items():
            status, receipts[stage] = read_stage(root, pin, case, stage, receipts.get(previous), arms=trials, stages=intervals)
            packets[stage] = _packet(status, value["contracts"][case], end, packet_format=JointOrderRun.FORMAT)
            updates += status["new_updates"]
        full = packets["full"]
        prefix = packets["prefix"]
        if (not _exact(full, packets["resume"]) or not _exact(full, packets["completed"])
                or not _exact(full["history"][:value["prefix"]], prefix["history"])):
            raise ValueError("Independent full and split histories, endpoint state or Adam/RNG diverged")
        endpoints = {}
        for name, step in (("selected", full["selected_step"]), ("last", value["budget"])):
            heads = full["history"][step-1]["validation_heads"]
            endpoints[name] = dict(step=step, heads=heads,
                                   classes_5_6={head: {str(cls): val["confusion"][cls-1][cls-1]
                                                       for cls in (5, 6) if cls <= len(val["support"])}
                                                for head, val in heads.items()})
        rows[case] = dict(attempts=receipts, endpoints=endpoints, completed_reentry_updates=0)
    if updates != value["maximum_updates"]:
        raise ValueError("Total update budget differed")
    require_frozen_code(code)
    return dev._json_new(root/"batch-complete.json", dict(registration=pin, cases=rows,
        status="passed_exact_recovery", updates=updates, query=0, gt=0, real=value["scope"] == "real"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    setup = sub.add_parser("register")
    source = setup.add_mutually_exclusive_group(required=True)
    source.add_argument("--real-archive")
    source.add_argument("--synthetic", nargs=2, metavar=("PATH", "SHA256"))
    setup.add_argument("--out", required=True)
    for action in ("preflight", "stage", "complete"):
        command = sub.add_parser(action)
        command.add_argument("--registration", nargs=2, required=True, metavar=("PATH", "SHA256"))
        if action == "preflight":
            command.add_argument("--out", required=True)
        if action == "stage":
            command.add_argument("--case", required=True)
            command.add_argument("--stage", choices=("full", "prefix", "resume", "completed"), required=True)
            command.add_argument("--prior", nargs=2, metavar=("PATH", "SHA256"))
            command.add_argument("--launch", nargs=2, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    code = _code(args.expected_commit)
    runtime()

    def bound(pair):
        return None if pair is None else dict(zip(("path", "sha256"), pair, strict=True))

    if args.action == "register":
        result = register("real" if args.real_archive else "synthetic",
                          args.real_archive or bound(args.synthetic), args.out, code)
    elif args.action == "preflight":
        result = preflight(bound(args.registration), code, args.out)
    elif args.action == "stage":
        result = run_stage(bound(args.registration), code, args.case, args.stage, bound(args.prior), bound(args.launch))
    else:
        result = complete(bound(args.registration), code)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
