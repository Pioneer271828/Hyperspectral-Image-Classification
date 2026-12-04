"""Run and audit the authorized HongHu K5 development-role 720-step front-end DomainBN paired study.

Uses the exact frozen HongHu K5 support (110 train points) and fixed development
validation role (110 points, 5/class x 22 classes), the exact 120-step prefix of
the original 1,500-step tile sequence, the untouched `transfer.p4_spatial.run_case`,
`transfer.p4_front_bn`, and `transfer.p4_full_budget_audit.case_audit`.

Strictly isolated from any independent confirmation window or query labels:
independent_confirmation_units = 0, raw_gt_loaded = False, query_accessed = False.
No GPU utilization/memory threshold gate is enforced (per explicit diagnostic lease).
"""
import argparse
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loadData.data_read import read_band_metadata
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code, write_json
from train_spatial import SpatialConfig
from transfer import (
    p4_coverage as coverage,
    p4_coverage_batch as batch,
    p4_coverage_review as prior,
    p4_exposure as exposure,
    p4_front_bn,
    p4_frozen_diagnostics as diag,
    p4_full_budget_audit as audit,
    p4_full_budget_registration as registration,
    p4_guarded as guarded,
    p4_runtime_device as device,
    p4_three_arm_contract as three_arm,
    p4_update_evidence as updates,
)
from transfer.g2_contract import read_pinned
from transfer.g3_training import _optimizer, state_hash
from transfer.p4_spatial import run_case


HEADS = ("fused", "graph", "cnn")
STOPS = (29, 30, 31, 120)
STEPS = 120
INTERVAL = 30
VALIDATION_STEPS = [30, 60, 90, 120]
POLICY_SCHEMA = "wp05_honghu_front_domainbn_dev_real_v1"


def _slot_lock_path(gpu: str) -> Path:
    lock_dir = Path("/home/lbx/hsi-pioneer271828/runs/.p4_gpu_leases")
    lock_dir.mkdir(parents=True, exist_ok=True)
    return lock_dir / f"{gpu}.lock"


def _front_bn_param_snapshot(state_model: dict, domain: str) -> dict:
    """Capture front-end DomainBN affine parameters and running buffers from a state_dict."""
    out = {}
    prefix = "backbone.CNN_denoise."
    suffix_marker = f".norm.norm.norms.{domain}."
    for key, tensor in state_model.items():
        if key.startswith(prefix) and suffix_marker in key:
            out[key] = tensor.detach().cpu().clone()
    return out


def _compare_front_bn_step30_vs_step120(step30_tensors: dict, step120_tensors: dict, mode: str) -> dict:
    """Verify buffer freeze vs affine parameter movement between step 30 and step 120."""
    device.require(set(step30_tensors) == set(step120_tensors) and bool(step30_tensors),
                   "Front-end DomainBN tensor key set differs between step 30 and step 120")
    buffers, affines = {}, {}
    for key in sorted(step30_tensors):
        a, b = step30_tensors[key], step120_tensors[key]
        if key.endswith(".num_batches_tracked"):
            buffers[key] = {"step30": int(a.item()), "step120": int(b.item()), "unchanged": int(a.item()) == int(b.item())}
        elif key.endswith((".running_mean", ".running_var")):
            diff = (b.double() - a.double()).abs()
            buffers[key] = {
                "max_abs_delta": float(diff.max().item()),
                "l1_delta": float(diff.sum().item()),
                "unchanged": bool(torch.equal(a, b)),
            }
        elif key.endswith((".weight", ".bias")):
            diff = (b.double() - a.double()).abs()
            affines[key] = {
                "max_abs_delta": float(diff.max().item()),
                "l1_delta": float(diff.sum().item()),
                "changed_elements": int(torch.count_nonzero(b - a).item()),
                "total_elements": int(a.numel()),
            }
    if mode == p4_front_bn.FROZEN:
        device.require(all(row["unchanged"] for row in buffers.values()),
                       "Treatment front-end DomainBN buffers changed after step 30")
        device.require(all(row["changed_elements"] > 0 for row in affines.values()),
                       "Treatment front-end DomainBN affine parameters did not update after step 30")
    else:
        device.require(any(not row["unchanged"] for row in buffers.values()),
                       "Control front-end DomainBN buffers did not continue updating after step 30")
    return {"mode": mode, "buffers": buffers, "affines": affines}


def prepare_scope(parent: Path, prior_path: Path, reference_path: Path, out: Path, gpu: str, code: dict) -> Path:
    """Authenticate frozen HongHu inputs and write a development-role 720-step scope."""
    require_frozen_code(code)
    device.require(bool(device.UUID.fullmatch(gpu)), "Full physical GPU UUID required")
    parent, prior_path, reference_path = parent.resolve(), prior_path.resolve(), reference_path.resolve()
    out = external_directory(out)
    device.require(not out.exists(), f"Output directory already exists: {out}")

    accepted = read_pinned(prior_path, batch.PRIOR_SHA)
    device.require(
        accepted["status"] == "passed"
        and accepted["query_accessed"] is False
        and accepted["protected_files"].get(str(parent)) == batch.PARENT_SHA,
        "Parent release was not accepted",
    )
    reg = coverage.prepare(
        parent, batch.PARENT_SHA, commit=code["commit"], observation=batch.OBSERVATION, seed=3031, metadata="nominal"
    )
    original_plan = reg["exposure"]["plan"]
    device.require(
        reg["pins"][original_plan] == batch.PLAN_SHA
        and reg["pins"][reg["source"]["weight"]] == registration.SOURCE_WEIGHT_SHA,
        "Original exposure or fixed seed-64 source differs",
    )
    batch.check_pins(reg["pins"])
    guarded_plan, allowed, releases = registration.role_inputs(reg)
    floor_path = reg["exposure"]["floor"]
    floor = read_pinned(Path(floor_path), reg["pins"][floor_path])

    rows, evidence = [], {}
    for case in reg["cases"]:
        if (case["support_seed"], case["k"], case["method"]) != three_arm.ROLE:
            continue
        k, path = case["k"], case["release"]
        cohort_id = f"s{case['support_seed']}-k{k}"
        raw, release = releases[path]
        row = exposure.cohort(floor, reg, case, release["train"], steps=STEPS, events=VALIDATION_STEPS, seed=registration.SAMPLER_SEED)
        rows.append(row)
        populations = {
            role: registration.fixed_population(release[role], allowed, role, guarded_plan["shape"][1], budget, 22)[2]
            for role, budget in (("train", k), ("val", 5))
        }
        counts = registration.per_label_exposure(raw, release, guarded_plan["shape"][1], row["tile_sequence"], VALIDATION_STEPS)
        evidence[cohort_id] = {
            "release_sha256": row["release_sha256"],
            "populations": populations,
            "sequence_sha256": digest(row["tile_sequence"]),
            "first_all_classes_step": row["first_all_classes_step"],
            **counts,
        }
    device.require(len(rows) == 1 and "s2048-k5" in evidence, "Expected exact s2048-k5 HongHu cohort")

    plan = {
        "policy": exposure.POLICY,
        "geometry_sha256": reg["pins"][reg["development"]],
        "floor_sha256": reg["pins"][floor_path],
        "steps": STEPS,
        "validation_steps": VALIDATION_STEPS,
        "sampler_seed": registration.SAMPLER_SEED,
        "cohorts": rows,
    }
    plan["plan_hash"] = digest(plan)

    out.mkdir(parents=True, exist_ok=False)
    for sub in ("cases", "logs"):
        (out / sub).mkdir()
    full_plan_path = out / "exposure.json"
    write_json(full_plan_path, plan)
    reg["exposure"] = {"plan": str(full_plan_path), "floor": floor_path}
    reg["pins"][str(full_plan_path)] = hash_file(full_plan_path)
    reg["full_budget_policy"] = three_arm.POLICY
    reg["parameter_audit"] = updates.SCHEMA

    stats = read_pinned(Path(reg["statistics"]), reg["pins"][reg["statistics"]])
    bands = read_band_metadata(guarded.SCENE, len(stats["minimum"]))
    reg["coverage"] = coverage.freeze(reg, plan, bands, observation=batch.OBSERVATION, seed=3031, metadata="nominal")
    conditions = diag.freeze_conditions(bands, guarded_plan["plan_hash"], reg["coverage"]["records"]["val"])

    keys = [(r["support_seed"], r["k"], r["method"]) for r in reg["cases"]]
    role_index = keys.index(three_arm.ROLE)
    fit = three_arm.contract("front_bn_real", 22)
    fit["execution"] = str(out)
    cases = []
    common = {}
    for seed in three_arm.SEEDS:
        for mode in p4_front_bn.MODES:
            case = {
                "id": f"s2048-k5-scratch-m{seed}-{mode}",
                "index": role_index,
                "support_seed": 2048,
                "k": 5,
                "method": "scratch",
                "model_seed": seed,
                "sampler_seed": registration.SAMPLER_SEED,
                "arm": "none",
                "front_bn": mode,
                "physical_uuid": gpu,
                "protocol": device.CUDA_FP64_WEIGHT,
                "observation_sha256": reg["coverage"]["records"]["train"]["record_hash"],
            }
            model, init = registration.initialize_case(reg, case)
            pair = registration.pair_identity(reg, case, init)
            device.require(common.setdefault((role_index, seed), pair) == pair, "Paired arms differ in common init")
            optimizer = _optimizer(model, SpatialConfig(reg["config"]))
            case.update(
                initialization=init,
                pair_sha256=pair,
                parameter_layout_sha256=digest(updates.layout(model, optimizer)),
            )
            cases.append(case)

    three_arm.check_initializations(cases, fit)
    three_arm.check_observations(conditions)
    reference = read_pinned(reference_path, three_arm.LONG_PREFLIGHT_SHA)
    three_arm.check_reference(reg, cases, evidence, conditions, reference, variant="front_bn_real")

    reg_path = out / "registration.json"
    write_json(reg_path, reg)
    pins = {
        **reg["pins"],
        str(reg_path): hash_file(reg_path),
        str(parent): batch.PARENT_SHA,
        str(prior_path): batch.PRIOR_SHA,
        str(reference_path): three_arm.LONG_PREFLIGHT_SHA,
    }
    batch.check_pins(pins)
    require_frozen_code(code)

    scope = {
        "schema": POLICY_SCHEMA,
        "policy": three_arm.POLICY,
        "purpose": three_arm.PURPOSE,
        "commit": code["commit"],
        "source_hash": code["source_hash"],
        "synthetic": False,
        "development_only_diagnostic": True,
        "independent_confirmation_units": 0,
        "registration": str(reg_path),
        "parent_registration": str(parent),
        "prior_receipt": str(prior_path),
        "fit_reference": str(reference_path),
        "protected_files": pins,
        "protocol": device.CUDA_FP64_WEIGHT,
        "gpus": [gpu],
        "parameter_audit": updates.SCHEMA,
        "paths": None,
        "fit": fit,
        "budget": {
            "steps": STEPS,
            "validation_steps": VALIDATION_STEPS,
            "selection": coverage.SELECTION,
            "planned_optimizer_updates": STEPS * len(cases),
            "checkpoint_interval": 1,
        },
        "cases": cases,
        "exposure": evidence,
        "observation_diagnostics": conditions,
    }
    scope["scope_hash"] = digest(scope)
    scope_path = out / "scope.json"
    write_json(scope_path, scope)
    return scope_path


def _load_dev_scope(scope_path: Path, scope_sha: str, code: dict):
    require_frozen_code(code)
    scope = read_pinned(scope_path.resolve(), scope_sha)
    device.require(
        scope.get("schema") == POLICY_SCHEMA
        and scope["commit"] == code["commit"]
        and scope["source_hash"] == code["source_hash"]
        and scope["scope_hash"] == digest({k: v for k, v in scope.items() if k != "scope_hash"}),
        "Development diagnostic scope identity differs",
    )
    reg = read_pinned(Path(scope["registration"]), scope["protected_files"][scope["registration"]])
    return scope, reg


def _evaluate_step120_all_views(folder: Path, scope: dict, reg: dict, case: dict, numeric: dict) -> dict:
    """Independently evaluate fixed step-120 terminal state on all 7 frozen HongHu views (0 updates)."""
    state = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
    device.require(state["cursor"] == STEPS, "Step-120 evaluation requires completed 120-step state")
    plan = read_pinned(Path(reg["plan"]), reg["pins"][reg["plan"]])
    exp_plan = read_pinned(Path(reg["exposure"]["plan"]), reg["pins"][reg["exposure"]["plan"]])
    geometry, allowed, scene, frozen = prior.inputs(reg, plan, exp_plan)
    release = prior.released_roles(reg, plan, geometry, allowed, case)
    val_layout, val_labels, _ = registration.fixed_population(release["val"], allowed, "val", scene.plan["shape"][1], 5, 22)
    conditions = scope["observation_diagnostics"]

    target_device = torch.device(numeric["device"])
    with torch.random.fork_rng(devices=[0] if target_device.type == "cuda" else []):
        model, _ = registration.initialize_case(reg, case)
    model.load_state_dict(state["model"], strict=True)
    model.to(target_device).eval()
    before_hash = state_hash(model)

    cache = {}
    views_out = {}
    for name, condition in conditions.items():
        alias = condition["same_bands_as"]
        if alias is None:
            views = diag.fixed_views(scene, allowed, val_layout, condition, "val")
            scores, evidence = audit.readout(model, scene, views, val_labels, case["arm"])
            cache[name] = (scores, evidence)
        _, evidence = cache[alias or name]
        heads_summary = {}
        for head in HEADS:
            m = evidence["heads"][head]
            cm = np.asarray(m["confusion"], dtype=np.int64)
            pred_counts = cm.sum(axis=0)
            heads_summary[head] = {
                "oa": m["oa"],
                "aa": m["aa"],
                "kappa": m["kappa"],
                "macro_f1": m["macro_f1"],
                "nll": m["nll"],
                "recall": m["recall"],
                "confusion": m["confusion"],
                "class_support": cm.sum(axis=1).tolist(),
                "class_correct": cm.diagonal().tolist(),
                "dominant_predicted_class": int(pred_counts.argmax()) + 1,
                "dominant_predicted_count": int(pred_counts.max()),
                "zero_recall_classes": [i for i, r in enumerate(m["recall"], 1) if r == 0],
            }
        views_out[name] = {"heads": heads_summary}
    device.require(state_hash(model) == before_hash, "Step-120 view evaluation mutated model or DomainBN")
    return {
        "case": case["id"],
        "step": STEPS,
        "terminal_state_sha256": before_hash,
        "raw_gt_loaded": False,
        "query_accessed": False,
        "independent_confirmation_units": 0,
        "views": views_out,
    }


def run_worker(scope_path: Path, scope_sha: str, case_id: str, operation: str, until: int | None, code: dict) -> dict:
    scope, reg = _load_dev_scope(scope_path, scope_sha, code)
    out = Path(scope["fit"]["execution"])
    case, = [c for c in scope["cases"] if c["id"] == case_id]
    folder = out / "cases" / case["id"]

    with device.arithmetic(case["protocol"], case["physical_uuid"], enforce_resource_thresholds=False) as numeric:
        batch.check_pins(scope["protected_files"])
        folder.mkdir(parents=True, exist_ok=True)
        runtime = audit.runtime_contract(scope_sha, case, numeric, None)

        if operation == "advance":
            cursor, calls = audit.ledger(folder, case, scope_sha, path_name=None, stops=list(STOPS))
            device.require(until == STOPS[len(calls)] and cursor < until <= STEPS, "Unexpected advance stop")
            started, tick = batch.now(), perf_counter()
            result = run_case(reg, case["index"], folder, until, code, coverage_arm=case["arm"], runtime=runtime)
            elapsed = perf_counter() - tick
            device.require(result["cursor"] == until and result["updates_this_call"] == until - cursor,
                           "Unexpected optimizer updates")
            (folder / "calls").mkdir(exist_ok=True)
            receipt_path = folder / "calls" / f"{cursor:06d}-{until:06d}.json"
            receipt = {
                "case": case_id,
                "scope_sha256": scope_sha,
                "identity": result["identity"],
                "numeric": numeric,
                "start": cursor,
                "until": until,
                "new_optimizer_updates": until - cursor,
                "state_sha256": hash_file(folder / "state.pt"),
                "started_utc": started,
                "finished_utc": batch.now(),
                "wall_seconds": elapsed,
                "timing": result["timing"],
                "resume": result["resume"],
            }
            audit.check_timing(receipt["timing"], cursor, until, VALIDATION_STEPS, numeric)
            write_json(receipt_path, receipt)
            if until == p4_front_bn.AFTER_STEP:
                state = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
                snap = _front_bn_param_snapshot(state["model"], guarded.SCENE)
                torch.save(snap, folder / "step30_front_bn.pt")
            return {"status": "advanced", "case": case_id, "until": until, "updates": until - cursor}

        if operation == "completed":
            cursor, _ = audit.ledger(folder, case, scope_sha, path_name=None, stops=list(STOPS))
            device.require(cursor == STEPS, "Completed resume requires 120 steps")
            protected = {folder / name: hash_file(folder / name) for name in ("state.pt", "result.json")}
            result = run_case(reg, case["index"], folder, STEPS, code, coverage_arm=case["arm"], runtime=runtime)
            batch.check_pins(protected)
            device.require(result["cursor"] == STEPS and result["updates_this_call"] == 0,
                           "Completed resume consumed updates")
            proof = {
                "scope_sha256": scope_sha,
                "identity": result["identity"],
                "case": case_id,
                "new_optimizer_updates": 0,
                "cursor": STEPS,
                "numeric": numeric,
                "state_sha256": protected[folder / "state.pt"],
                "result_sha256": protected[folder / "result.json"],
                "timing": result["timing"],
            }
            audit.check_timing(proof["timing"], STEPS, STEPS, VALIDATION_STEPS, numeric)
            write_json(folder / "completed-resume.json", proof)
            return {"status": "verified_completed", "case": case_id, "updates": 0}

        if operation == "audit":
            row = audit.case_audit(folder, scope, reg, case, scope_sha, numeric)
            write_json(folder / "audit.json", row)
            step120_views = _evaluate_step120_all_views(folder, scope, reg, case, numeric)
            write_json(folder / "step120_views.json", step120_views)
            state120 = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
            step30_snap = torch.load(folder / "step30_front_bn.pt", map_location="cpu", weights_only=True)
            step120_snap = _front_bn_param_snapshot(state120["model"], guarded.SCENE)
            freeze_proof = _compare_front_bn_step30_vs_step120(step30_snap, step120_snap, case["front_bn"])
            write_json(folder / "affine_freeze_audit.json", freeze_proof)
            return {"status": "accepted", "case": case_id, "updates": 0}

        raise ValueError(f"Unknown worker operation: {operation}")


def _spawn_worker(scope_path: Path, scope_sha: str, out: Path, case: dict, operation: str, until: int | None, code: dict):
    cmd = [
        sys.executable, "-B", str(Path(__file__).resolve()), "worker",
        "--expected-commit", code["commit"],
        "--scope", str(scope_path),
        "--scope-sha256", scope_sha,
        "--case", case["id"],
        "--operation", operation,
    ]
    if until is not None:
        cmd.extend(["--until", str(until)])
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": case["physical_uuid"],
        "CUBLAS_WORKSPACE_CONFIG": device.WORKSPACE,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONPATH": f"{ROOT}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
    }
    with tempfile.NamedTemporaryFile(dir=out / "logs", prefix=f"{case['id']}-{operation}-", suffix=".log", delete=False) as log:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = Path(log.name).read_text(encoding="utf-8")[-2000:]
        raise RuntimeError(f"{case['id']} {operation} (until={until}) failed with {proc.returncode}:\n{tail}")
    return json.loads(Path(log.name).read_text(encoding="utf-8").splitlines()[-1])


def summarize(scope_path: Path, scope_sha: str, code: dict) -> Path:
    scope, _ = _load_dev_scope(scope_path, scope_sha, code)
    out = Path(scope["fit"]["execution"])
    audits, views120, freeze_audits = {}, {}, {}
    total_updates = 0
    for case in scope["cases"]:
        folder = out / "cases" / case["id"]
        aud = read_pinned(folder / "audit.json", hash_file(folder / "audit.json"))
        v120 = read_pinned(folder / "step120_views.json", hash_file(folder / "step120_views.json"))
        fa = read_pinned(folder / "affine_freeze_audit.json", hash_file(folder / "affine_freeze_audit.json"))
        device.require(
            aud["status"] == "passed"
            and aud["optimizer_updates"] == STEPS
            and aud["completed_resume_updates"] == 0
            and aud["audit_optimizer_updates"] == 0
            and aud["raw_gt_loaded"] is False
            and aud["query_accessed"] is False,
            f"Audit failed for {case['id']}",
        )
        total_updates += aud["optimizer_updates"]
        key = (case["model_seed"], case["front_bn"])
        audits[key] = aud
        views120[key] = v120
        freeze_audits[key] = fa
    device.require(total_updates == 720, f"Expected 720 total real updates, got {total_updates}")

    # Verify step 1-30 exact trajectory & checkpoint identity between control and treatment per seed.
    warmup_equivalence = {}
    for seed in three_arm.SEEDS:
        c_folder = out / "cases" / f"s2048-k5-scratch-m{seed}-running"
        t_folder = out / "cases" / f"s2048-k5-scratch-m{seed}-freeze_after_30"
        c29 = json.loads((c_folder / "calls/000000-000029.json").read_text(encoding="utf-8"))
        t29 = json.loads((t_folder / "calls/000000-000029.json").read_text(encoding="utf-8"))
        c30 = json.loads((c_folder / "calls/000029-000030.json").read_text(encoding="utf-8"))
        t30 = json.loads((t_folder / "calls/000029-000030.json").read_text(encoding="utf-8"))
        c_state = torch.load(c_folder / "state.pt", map_location="cpu", weights_only=True)
        t_state = torch.load(t_folder / "state.pt", map_location="cpu", weights_only=True)
        c30_m = next(e["metrics"] for e in c_state["history"] if e["step"] == 30)
        t30_m = next(e["metrics"] for e in t_state["history"] if e["step"] == 30)
        c_losses = [r["loss"] for r in c_state["trace"][:30]]
        t_losses = [r["loss"] for r in t_state["trace"][:30]]
        c_buf30 = c_state["trace"][29]["front_bn"]["buffers"]
        t_buf30 = t_state["trace"][29]["front_bn"]["buffers"]
        c_snap30 = torch.load(c_folder / "step30_front_bn.pt", map_location="cpu", weights_only=True)
        t_snap30 = torch.load(t_folder / "step30_front_bn.pt", map_location="cpu", weights_only=True)
        exact_snap30 = all(torch.equal(c_snap30[k], t_snap30[k]) for k in c_snap30)
        device.require(
            c_losses == t_losses and c30_m == t30_m and c_buf30 == t_buf30 and exact_snap30,
            f"Seed {seed} control and treatment diverged during steps 1..30",
        )
        warmup_equivalence[str(seed)] = {
            "steps_1_to_30_losses_identical": True,
            "step30_val_metrics_identical": True,
            "step30_front_bn_tensors_identical": True,
            "control_step30_rng_sha256": c30["resume"]["after"]["rng_sha256"],
            "treatment_step30_rng_sha256": t30["resume"]["after"]["rng_sha256"],
            "step29_rng_identical": c29["resume"]["after"]["rng_sha256"] == t29["resume"]["after"]["rng_sha256"],
            "step30_rng_identical": c30["resume"]["after"]["rng_sha256"] == t30["resume"]["after"]["rng_sha256"],
        }

    # Build step-30/60/90/120 trajectory CSV and step-120 view/class CSVs.
    traj_rows = []
    for seed in three_arm.SEEDS:
        for mode in p4_front_bn.MODES:
            aud = audits[seed, mode]
            for ev in aud["fitting"]["validation_trajectory"]:
                step = ev["step"]
                for head in HEADS:
                    h = ev["heads"][head]
                    sup = sum(h["class_support"])
                    corr = sum(h["class_correct"])
                    oa = corr / sup
                    recalls = [c / s for c, s in zip(h["class_correct"], h["class_support"], strict=True)]
                    pred_counts = h["prediction_counts"]
                    traj_rows.append({
                        "seed": seed, "arm": mode, "step": step, "head": head,
                        "oa_pct": round(100.0 * oa, 4),
                        "aa_pct": round(100.0 * mean(recalls), 4),
                        "nll": round(h["nll"], 6),
                        "correct_of_110": corr,
                        "dominant_pred_class": int(np.argmax(pred_counts)) + 1,
                        "dominant_pred_count": int(max(pred_counts)),
                        "class15_correct_of_5": h["class_correct"][14],
                        "class21_correct_of_5": h["class_correct"][20],
                        "class22_correct_of_5": h["class_correct"][21],
                        "zero_recall_count": sum(c == 0 for c in h["class_correct"]),
                    })

    view_rows = []
    class_rows = []
    view_summaries = {}
    for cond in three_arm.CONDITIONS:
        head_summaries = {}
        for head in HEADS:
            nll_deltas, oa_deltas_pp = [], []
            focal_deltas = {15: [], 21: [], 22: []}
            for seed in three_arm.SEEDS:
                ctrl = views120[seed, p4_front_bn.CONTROL]["views"][cond]["heads"][head]
                trt = views120[seed, p4_front_bn.FROZEN]["views"][cond]["heads"][head]
                nll_d = trt["nll"] - ctrl["nll"]
                oa_d = 100.0 * (trt["oa"] - ctrl["oa"])
                nll_deltas.append(nll_d)
                oa_deltas_pp.append(oa_d)
                for fc in (15, 21, 22):
                    focal_deltas[fc].append(100.0 * (trt["recall"][fc - 1] - ctrl["recall"][fc - 1]))
                view_rows.append({
                    "condition": cond, "seed": seed, "head": head,
                    "control_oa_pct": round(100.0 * ctrl["oa"], 4),
                    "treatment_oa_pct": round(100.0 * trt["oa"], 4),
                    "oa_delta_pp": round(oa_d, 4),
                    "control_nll": round(ctrl["nll"], 6),
                    "treatment_nll": round(trt["nll"], 6),
                    "nll_delta": round(nll_d, 6),
                    "control_dom_count": ctrl["dominant_predicted_count"],
                    "treatment_dom_count": trt["dominant_predicted_count"],
                    "c15_ctrl": ctrl["class_correct"][14], "c15_trt": trt["class_correct"][14],
                    "c21_ctrl": ctrl["class_correct"][20], "c21_trt": trt["class_correct"][20],
                    "c22_ctrl": ctrl["class_correct"][21], "c22_trt": trt["class_correct"][21],
                })
                if cond == "training_stride":
                    for cls_idx in range(22):
                        class_rows.append({
                            "seed": seed, "head": head, "class_id": cls_idx + 1,
                            "support": ctrl["class_support"][cls_idx],
                            "control_correct": ctrl["class_correct"][cls_idx],
                            "treatment_correct": trt["class_correct"][cls_idx],
                            "recall_delta_pp": round(100.0 * (trt["recall"][cls_idx] - ctrl["recall"][cls_idx]), 4),
                        })
            mean_nll_delta = mean(nll_deltas)
            seeds_nll_improved = sum(d < 0 for d in nll_deltas)
            mean_oa_delta_pp = mean(oa_deltas_pp)
            focal_mean_pp = {str(fc): mean(focal_deltas[fc]) for fc in (15, 21, 22)}
            nll_pass = mean_nll_delta < 0 and seeds_nll_improved >= 2
            oa_pass = mean_oa_delta_pp >= -1e-12
            focal_pass = all(v >= -2.0 - 1e-12 for v in focal_mean_pp.values())
            head_summaries[head] = {
                "mean_nll_delta": mean_nll_delta,
                "per_seed_nll_delta": dict(zip([str(s) for s in three_arm.SEEDS], nll_deltas)),
                "seeds_nll_improved": seeds_nll_improved,
                "mean_oa_delta_pp": mean_oa_delta_pp,
                "per_seed_oa_delta_pp": dict(zip([str(s) for s in three_arm.SEEDS], oa_deltas_pp)),
                "focal_mean_recall_delta_pp": focal_mean_pp,
                "focal_per_seed_recall_delta_pp": {
                    str(fc): dict(zip([str(s) for s in three_arm.SEEDS], focal_deltas[fc])) for fc in (15, 21, 22)
                },
                "passes_nll_primary": nll_pass,
                "passes_oa_guard": oa_pass,
                "passes_focal_2pp_guard": focal_pass,
                "passes_all_dev_protections": nll_pass and oa_pass and focal_pass,
            }
        view_summaries[cond] = head_summaries

    affine_rows = []
    for seed in three_arm.SEEDS:
        for mode in p4_front_bn.MODES:
            fa = freeze_audits[seed, mode]
            for name, stats in fa["buffers"].items():
                affine_rows.append({"seed": seed, "arm": mode, "kind": "buffer", "tensor": name, **stats})
            for name, stats in fa["affines"].items():
                affine_rows.append({"seed": seed, "arm": mode, "kind": "affine", "tensor": name, **stats})

    def _write_csv(path: Path, rows: list[dict]):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(out / "trajectory_steps.csv", traj_rows)
    _write_csv(out / "step120_by_view.csv", view_rows)
    _write_csv(out / "step120_by_class.csv", class_rows)
    _write_csv(out / "affine_and_freeze_audit.csv", affine_rows)

    primary = view_summaries["training_stride"]["fused"]
    costs = {
        f"m{seed}-{mode}": {
            "selected_step": audits[seed, mode]["selected_step"],
            "worker_wall_seconds": audits[seed, mode]["fitting"]["cost"]["worker_wall_seconds"],
            "train_step_p50_ms": audits[seed, mode]["fitting"]["cost"]["train_step"]["p50_ms"],
            "train_peak_cuda": audits[seed, mode]["fitting"]["cost"]["train_peak_cuda"],
            "front_bn_frozen_updates": audits[seed, mode]["front_bn"]["frozen_updates"],
        }
        for seed in three_arm.SEEDS for mode in p4_front_bn.MODES
    }
    summary = {
        "schema": POLICY_SCHEMA,
        "status": "passed",
        "commit": code["commit"],
        "scope_sha256": scope_sha,
        "gpu": scope["gpus"][0],
        "protocol": scope["protocol"],
        "total_real_optimizer_updates": total_updates,
        "cases": len(scope["cases"]),
        "completed_resume_updates": 0,
        "audit_optimizer_updates": 0,
        "raw_gt_loaded": False,
        "query_accessed": False,
        "independent_confirmation_units": 0,
        "evaluation_role": "authorized_honghu_devval_110pts_only",
        "warmup_1_to_30_equivalence": warmup_equivalence,
        "primary_training_stride_fused_step120": primary,
        "all_views_step120": view_summaries,
        "costs_and_peaks": costs,
        "front_bn_freeze_and_affine_audits": {f"m{s}-{m}": freeze_audits[s, m] for s in three_arm.SEEDS for m in p4_front_bn.MODES},
    }
    summary_path = out / "summary.json"
    write_json(summary_path, summary)
    return summary_path


def run_all(args):
    code = code_snapshot()
    device.require(code["commit"] == args.expected_commit and not code["dirty"], "Clean expected commit required")
    scope_path = prepare_scope(args.parent, args.prior, args.reference, args.out, args.gpu, code)
    scope_sha = hash_file(scope_path)
    scope, _ = _load_dev_scope(scope_path, scope_sha, code)
    out = Path(scope["fit"]["execution"])

    with device.lease(_slot_lock_path(args.gpu)):
        for case in scope["cases"]:
            for until in STOPS:
                got = _spawn_worker(scope_path, scope_sha, out, case, "advance", until, code)
                print(json.dumps(got), flush=True)
            got = _spawn_worker(scope_path, scope_sha, out, case, "completed", None, code)
            print(json.dumps(got), flush=True)
            got = _spawn_worker(scope_path, scope_sha, out, case, "audit", None, code)
            print(json.dumps(got), flush=True)

    summary_path = summarize(scope_path, scope_sha, code)
    require_frozen_code(code)
    print(json.dumps({"summary": str(summary_path), "sha256": hash_file(summary_path), "scope_sha256": scope_sha}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    run_p = sub.add_parser("run-all", help="Prepare, train 6x120=720 steps, resume-verify, audit, and summarize")
    run_p.add_argument("--expected-commit", required=True)
    run_p.add_argument("--parent", type=Path, required=True)
    run_p.add_argument("--prior", type=Path, required=True)
    run_p.add_argument("--reference", type=Path, required=True)
    run_p.add_argument("--out", type=Path, required=True)
    run_p.add_argument("--gpu", required=True)

    work_p = sub.add_parser("worker", help="Isolated subprocess worker for one case operation")
    work_p.add_argument("--expected-commit", required=True)
    work_p.add_argument("--scope", type=Path, required=True)
    work_p.add_argument("--scope-sha256", required=True)
    work_p.add_argument("--case", required=True)
    work_p.add_argument("--operation", choices=("advance", "completed", "audit"), required=True)
    work_p.add_argument("--until", type=int)

    sum_p = sub.add_parser("summarize", help="Re-summarize an already audited run")
    sum_p.add_argument("--expected-commit", required=True)
    sum_p.add_argument("--scope", type=Path, required=True)
    sum_p.add_argument("--scope-sha256", required=True)

    args = parser.parse_args()
    code = code_snapshot()
    device.require(code["commit"] == args.expected_commit, "Commit mismatch")
    if args.mode == "run-all":
        run_all(args)
    elif args.mode == "worker":
        print(json.dumps(run_worker(args.scope, args.scope_sha256, args.case, args.operation, args.until, code)), flush=True)
    else:
        path = summarize(args.scope, args.scope_sha256, code)
        print(json.dumps({"summary": str(path), "sha256": hash_file(path)}), flush=True)


if __name__ == "__main__":
    main()
