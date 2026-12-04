"""Equal-budget fixed-graph auxiliary supervision study on sealed role inputs."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

from joint_baseline import NAMES, load_config
from joint_supervision import GRAPH_AUX, SupervisionRuntime, supervision_settings
from joint_training import load_plan, options, run_training, schedule_for, validation_epochs
from model.research_config import digest
from research_runtime import ROOT, external_directory, hash_file, require_frozen_code
from scripts.train_joint_m4 import graph_binding


REGISTER = ROOT / "docs/references/wp04-graph-aux-protocol.json"
BASE_PLAN = ROOT / "configs/experiments/base97_training.json"
ARMS = ("primary_only", GRAPH_AUX, "legacy_three_heads")
SEEDS = (64, 512, 2048)
MODE = "x_residual"
COUNTS = dict(zip(NAMES, (9, 9, 22), strict=True))
COMMON = {"name", "seed", "height", "width", "bands", "class_num", "superpixel_scale",
          "Q", "A", "net_input", "wavelengths", "fwhm", "zeros"}
ROLE_FIELDS = {"samples_gt", "gt_onehot", "label_mask"}


def pinned(path, expected):
    if not valid_sha(expected) or path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file with an explicit SHA-256")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed pinned file: {path.name}")
    return json.loads(data)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def study(profile, producer):
    if profile not in ("engineering", "full"):
        raise ValueError("Unknown registered study profile")
    plan = load_plan(BASE_PLAN)
    raw = load_config(ROOT / plan["baseline_config"])
    cases = []
    for seed in SEEDS:
        base = options(plan, profile, seed, raw)
        rollout = schedule_for(base)
        counts = dict(Counter(rollout))
        if set(counts) != set(NAMES):
            raise ValueError("The registered schedule omitted a scene")
        for arm in ARMS:
            settings = supervision_settings(base, MODE, arm)
            runtime = SupervisionRuntime(MODE, arm)
            runtime.validate(settings)
            cases.append(dict(arm=arm, seed=seed, settings=settings, optimizer_updates=len(rollout),
                              schedule_sha256=digest(rollout), per_scene_updates=counts,
                              validation_steps=[3*(i+1) for i in validation_epochs(settings)],
                              trained_heads=runtime.spec["reported_heads"]))
    return dict(schema="wp04_graph_aux_joint_plan_v1", producer=producer, profile=profile,
                registration_sha256=hash_file(REGISTER), cases=cases,
                total_optimizer_updates=sum(case["optimizer_updates"] for case in cases),
                release_required="synthetic_train_selection" if profile=="engineering" else "heldout_registered_development",
                test_scoring=False)


def read_plan(path, expected, producer):
    recorded = pinned(path, expected)
    current = study(recorded.get("profile"), producer)
    if recorded != current:
        raise ValueError("Registered case, weight, schedule or version changed")
    return current


def selected_case(plan, arm, seed):
    if arm not in ARMS or type(seed) is not int or seed not in SEEDS:
        raise ValueError("Unregistered arm or model seed")
    return next(case for case in plan["cases"] if (case["arm"], case["seed"]) == (arm, seed))


def validate_items(items, roles):
    if not isinstance(items, dict) or tuple(items) != tuple(NAMES):
        raise ValueError("Expected the ordered three registered scenes")
    fields = COMMON | {f"{role}_{field}" for role in roles for field in ROLE_FIELDS}
    rosters = {}
    for scene, row in items.items():
        if set(row) != fields or row["name"] != scene or row["class_num"] != COUNTS[scene]:
            raise ValueError("Unexpected fields, scene or class axis in released payload")
        n = row["height"]*row["width"]
        if row["net_input"].shape[:2] != (row["height"], row["width"]) or row["Q"].shape[0] != n:
            raise ValueError("Release geometry differs from spectral or graph views")
        if tuple(row["zeros"].shape) != (n,) or torch.count_nonzero(row["zeros"]):
            raise ValueError("Invalid legacy validation zero vector")
        used = torch.zeros(n, dtype=torch.bool)
        rosters[scene] = {}
        for role in roles:
            y = row[f"{role}_samples_gt"]
            ohe = row[f"{role}_gt_onehot"]
            mask = row[f"{role}_label_mask"]
            c = COUNTS[scene]
            if (y.shape != (n,) or not torch.isfinite(y).all() or not torch.equal(y,y.round())
                    or torch.any(y<0) or torch.any(y>c)):
                raise ValueError("Invalid label vector or class ID outside the declared release")
            active = y>0
            expected = torch.nn.functional.one_hot(y.to(torch.int64), c+1)[:,1:].to(ohe.dtype)
            if (not active.any() or (active & used).any()
                    or not torch.equal(expected,ohe) or not torch.equal(active[:,None].expand(n,c),mask.bool())
                    or not torch.all((mask==0)|(mask==1))):
                raise ValueError("Released role labels/masks overlap or are inconsistent")
            used |= active
            support = torch.bincount(y[active].to(torch.int64),minlength=c+1)[1:].tolist()
            if not all(support):
                raise ValueError("The original train/selection readout requires every registered class")
            rosters[scene][role] = support
    return rosters


def load_train(root, manifest_sha, plan, plan_sha):
    plan_profile = plan["profile"]
    root = root.resolve(strict=True)
    receipt = pinned(root/"release.json", manifest_sha)
    required = {"schema","scope","plan_sha256","archive_sha256","independent_approval_sha256"}
    if (set(receipt) != required or receipt["schema"] != "wp04_graph_aux_released_roles_v1"
            or receipt["plan_sha256"] != plan_sha or receipt["scope"] != plan["release_required"]):
        raise ValueError("Unexpected release purpose or frozen study")
    independent = receipt["independent_approval_sha256"]
    if (plan_profile == "engineering" and independent is not None
            or plan_profile == "full" and not valid_sha(independent)):
        raise ValueError("The registered full study requires an independently reviewed window release")
    if plan_profile == "full":
        approval = pinned(root/"independent-approval.json", independent)
        expected = {"schema","plan_sha256","train_archive_sha256","window_release_sha256","roles",
                    "spatial_preprocessing_graph_isolated","approved_for_development_only"}
        if (set(approval) != expected or approval["schema"] != "wp04_graph_aux_independent_window_approval_v1"
                or approval["plan_sha256"] != plan_sha or approval["train_archive_sha256"] != receipt["archive_sha256"]
                or not valid_sha(approval["window_release_sha256"])
                or approval["roles"] != ["train","selection_validation","independent_development"]
                or approval["spatial_preprocessing_graph_isolated"] is not True
                or approval["approved_for_development_only"] is not True):
            raise ValueError("Independent window approval is foreign or incomplete")
    payload = root/"train-selection.pt"
    checksum = receipt["archive_sha256"]
    if (payload.is_symlink() or not payload.is_file() or not valid_sha(checksum)
            or hash_file(payload) != checksum):
        raise ValueError("Released train/selection payload identity changed")
    data = torch.load(payload, map_location="cpu", weights_only=True)
    counts = validate_items(data, ("train","val"))
    if hash_file(payload) != checksum:
        raise ValueError("Released input changed during loading")
    provenance = dict(release_sha256=manifest_sha, payload_sha256=checksum, purpose=receipt["scope"],
                      m4_graph_binding=graph_binding(data), permitted_roles=["train","selection_validation"],
                      independent_approval_sha256=independent, class_support=counts)
    return data, provenance


def execute(plan, case, items, provenance, source, directory, *, resume=False, stop_after=None):
    if plan["producer"] != source["commit"] or not any(case == c for c in plan["cases"]):
        raise ValueError("Unregistered case or code identity")
    profile = plan["profile"]
    if ((profile == "engineering" and provenance["purpose"] != "synthetic_train_selection")
            or (profile == "full" and (provenance["purpose"] != "heldout_registered_development"
                                      or not valid_sha(provenance["independent_approval_sha256"])))):
        raise ValueError("Input authorization does not match the registered profile")
    if profile == "full" and not torch.cuda.is_available():
        raise ValueError("The full registered study uses the CUDA BASE-97B device")
    runtime = SupervisionRuntime(MODE, case["arm"])
    return run_training(case["settings"], items, external_directory(directory), provenance, source,
                        resume=resume, stop_after=stop_after, runtime_adapter=runtime,
                        device="cpu" if profile=="engineering" else "cuda",
                        finish_guard=lambda: require_frozen_code(source))
