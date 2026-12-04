"""Accept the whole WP04 roster, then publish immutable selected states."""

from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch

from evaluation.wp12_graph_aux_windows import owned_file, released_tensor, require
from joint_calibrated_selection import first_maximum
from joint_graph_aux_study import COUNTS, MODE, load_train, pinned, read_plan
from joint_supervision import SupervisionRuntime
from joint_training import _completed, schedule_for
from model.bn_calibration import state_digest
from model.research_config import ResearchConfig, digest
from research_runtime import external_directory, hash_file, require_frozen_code, write_json


WP04_PRODUCER = "e1b6ec78c84db95831aa601cc7c8bae4cbdbb9d4"
WP04_SOURCE = "0742220282761fbe8c2b813f3ab8779caa71dc8cd98d3a2c79be7cd52dd4be3e"
MEMBERS = ("primary.pt", "primary.pt.json", "raw.pt")


def inputs(args, source):
    plan_file = Path(args.plan).resolve(strict=True)
    preliminary = pinned(plan_file, args.plan_sha256)
    producer = preliminary.get("producer")
    expected = {WP04_PRODUCER: WP04_SOURCE, source["commit"]: source["source_hash"]}
    require(producer in expected, "Unknown WP04 training producer")
    plan = read_plan(plan_file, args.plan_sha256, producer)
    train_root = external_directory(args.train_release)
    items, provenance = load_train(train_root, args.train_release_sha256, plan, args.plan_sha256)
    return plan, items, provenance, expected[producer]


def key(case):
    return case["seed"], case["arm"]


def relative_case(case):
    seed, arm = key(case)
    return Path(f"seed-{seed}") / arm


def verify_roster(rows, plan, fields):
    require(isinstance(rows, list) and len(rows) == len(plan["cases"])
            and all(isinstance(r, dict) and set(r) == fields and type(r["seed"]) is int for r in rows)
            and list(map(key, rows)) == list(map(key, plan["cases"])),
            "Exactly the ordered, complete nine-case arm/seed roster is required")


def verified_model(path, files, case, items, expected_code, provenance, step, *, device="cpu", raw="raw.pt"):
    runtime = SupervisionRuntime(MODE, case["arm"])
    for name, checksum in files.items():
        require(hash_file(owned_file(path, name)) == checksum, f"Selected artifact changed: {name}")
    model = runtime.load_selected(path / "primary.pt", items, path / raw, device=device)
    cfg = model.training_config
    registered = dict(case["settings"], selected_step=step,
                      executed_optimizer_steps=case["optimizer_updates"])
    with torch.random.fork_rng(devices=[]):
        architecture = ResearchConfig.from_dict(case["settings"]["config"]).build_model(COUNTS).export_config()
    code = cfg["training_code"]
    require(cfg["joint_runtime"] == registered and cfg["provenance"] == provenance
            and cfg["checkpoint_optimizer_step"] == step and model.export_config() == architecture
            and code["commit"] == expected_code[0] and code["source_hash"] == expected_code[1]
            and code["dirty"] is False and digest(code["files"]) == expected_code[1],
            "Selected checkpoint configuration, weights, producer or training exposure differs")
    selected_state = model.state_dict()
    raw_state = released_tensor(owned_file(path, raw), files[raw])
    calibrated = {name for name in selected_state if name.startswith("backbone.CNN_denoise.")
                  and name.endswith((".running_mean", ".running_var"))}
    require(isinstance(raw_state, dict) and set(raw_state) == set(selected_state)
            and cfg["bn_calibration"]["calibrated_buffers"] == sorted(calibrated)
            and all(torch.is_tensor(raw_state[n]) and raw_state[n].dtype == v.dtype
                    and raw_state[n].shape == v.shape and torch.equal(raw_state[n], v.cpu())
                    for n, v in selected_state.items() if n not in calibrated),
            "Selected weights differ from the bound raw optimizer step")
    for name, checksum in files.items():
        require(hash_file(owned_file(path, name)) == checksum, f"Selected artifact changed while opening: {name}")
    return model


def accept_case(path, checksum, case, items, provenance, expected_code, destination, profile):
    result = pinned(owned_file(path, "result.json"), checksum)
    settings = case["settings"]
    device = result["execution"]["device"]
    require(device == "cpu" if profile == "engineering" else device.split(":")[0] == "cuda",
            "Completed training device differs from the registered profile")
    identity = dict(protocol=settings["protocol"], settings_hash=digest(settings), settings=settings,
                    execution_device=device, consumer_source_hash=expected_code[1], prepared=provenance,
                    schedule_sha256=case["schedule_sha256"])
    required = result["artifacts"]
    for filename in required:
        owned_file(path, filename)
    require(_completed(path, identity, settings, schedule_for(settings))["result"] == result
            and pinned(owned_file(path, "identity.json"), required["identity.json"]) == identity,
            "Completed run does not bind the expected identity")
    history = pinned(owned_file(path, "history.json"), required["history.json"])
    step = result["selected_step"]
    require([row["step"] for row in history] == case["validation_steps"]
            and first_maximum(history)["step"] == step, "Selected step is not the registered first maximum")
    progress = pinned(owned_file(path, "progress.json"), required["progress.json"])
    require(progress["status"] == "completed" and progress["cursor"] == case["optimizer_updates"],
            "Training cursor is not complete")
    raw = f"raw-validation-{step:06d}.pt"
    filenames = (MEMBERS[0], MEMBERS[1], raw)
    require(all(name in required for name in filenames), "Selected state, metadata or raw calibration source absent")
    files = {name: required[name] for name in filenames}
    model = verified_model(path, files, case, items, expected_code, provenance, step, raw=raw)
    require(result["start_code"] == model.training_config["training_code"],
            "Run and checkpoint producer records differ")
    destination.mkdir(parents=True)
    copied = {}
    for name, to in zip(filenames, MEMBERS, strict=True):
        copyfile(owned_file(path, name), destination / to)
        require(hash_file(destination / to) == files[name], f"Frozen copy differs: {name}")
        copied[to] = files[name]
    return dict(seed=case["seed"], arm=case["arm"], selected_step=step, result_sha256=checksum,
                state_sha256=state_digest(model), files=copied)


@contextmanager
def publish_directory(out):
    """Stage together and publish only a complete package with one rename."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as work:
        staged = Path(work) / "publish"
        staged.mkdir()
        yield staged
        require(not out.exists(), "Output already exists or another invocation published it")
        staged.rename(out)


def freeze(args, source):
    plan, items, provenance, source_hash = inputs(args, source)
    batch_path = Path(args.batch).resolve(strict=True)
    batch = pinned(batch_path, args.batch_sha256)
    binding = dict(schema="wp12_graph_aux_completed_batch_v1", plan_sha256=args.plan_sha256,
                   train_release_sha256=args.train_release_sha256)
    require(set(batch) == set(binding) | {"cases"} and all(batch[k] == v for k, v in binding.items()),
            "Completed batch has a foreign plan or train release")
    verify_roster(batch["cases"], plan, {"seed", "arm", "result_sha256"})
    run_root = external_directory(batch_path.parent)
    out = external_directory(args.out)
    receipt = dict(schema="wp12_graph_aux_freeze_v1", reviewer=source["commit"],
                   plan_sha256=args.plan_sha256, train_release_sha256=args.train_release_sha256,
                   batch_sha256=args.batch_sha256, producer=plan["producer"], producer_source_sha256=source_hash)
    if out.exists():
        frozen = verify_freeze(out, hash_file(owned_file(out, "freeze.json")), receipt, plan)
        require([r["result_sha256"] for r in frozen["cases"]] ==
                [r["result_sha256"] for r in batch["cases"]], "Existing freeze is for another batch")
        return hash_file(out / "freeze.json")
    with publish_directory(out) as staged:
        receipt["cases"] = [accept_case(run_root / relative_case(case), entry["result_sha256"], case, items,
                                        provenance, (plan["producer"], source_hash),
                                        staged / relative_case(case), plan["profile"])
                            for case, entry in zip(plan["cases"], batch["cases"], strict=True)]
        require_frozen_code(source)
        write_json(staged / "freeze.json", receipt)
    return hash_file(out / "freeze.json")


def verify_freeze(directory, checksum, expected, plan):
    receipt = pinned(owned_file(directory, "freeze.json"), checksum)
    require(set(receipt) == set(expected) | {"cases"} and all(receipt[k] == v for k, v in expected.items()),
            "Frozen roster belongs to another accepted batch or evaluation")
    verify_roster(receipt["cases"], plan, {"seed", "arm", "selected_step", "result_sha256", "state_sha256", "files"})
    for row, case in zip(receipt["cases"], plan["cases"], strict=True):
        require(row["selected_step"] in case["validation_steps"] and set(row["files"]) == set(MEMBERS),
                "Frozen selected step or member roster differs")
        for name, expected_hash in row["files"].items():
            path = owned_file(directory, relative_case(row) / name)
            require(hash_file(path) == expected_hash, f"Frozen file changed: {row['seed']}/{row['arm']}/{name}")
    return receipt
