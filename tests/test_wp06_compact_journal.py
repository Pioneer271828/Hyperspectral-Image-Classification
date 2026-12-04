"""Opt-in compact journal, fault injection, tamper rejection and equivalence tests for WP06."""
from errno import ENOSPC
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from evaluation.frozen_training_stages import file_pin, json_pin
from model.research_config import digest
from research_runtime import code_snapshot
from scripts import run_wp06_fixed_masks as runner
from transfer import native_live_pair as wp08_design
from transfer import native_live_pair_fixture as fixture
from transfer import native_long_run as legacy_journal
from transfer import native_scale_training as native
from transfer import registered_development as dev
from transfer import wp06_released_fixed_masks as masks
from transfer import wp08_compact_journal as compact_journal


GROUP = "paviaU/64"


@pytest.fixture(scope="module")
def wp06_synthetic(tmp_path_factory):
    """Build one shared synthetic WP08 roster and both legacy & compact WP06 plans."""
    root = tmp_path_factory.mktemp("wp06_compact_root")
    code = dict(commit="a" * 40, source_hash="b" * 64)
    fixture_dir = root / "fixture"
    fixture.init(fixture_dir)
    roster_pin = wp08_design.prepare(
        root, root / "roster.json", code, fixture=fixture_dir, slot_budget=True, compact=True,
    )
    legacy_plan = dev._json_new(
        root / "plan-legacy.json",
        masks.register(root, roster_pin, code, engineering=True, metric="binned", compact=False),
    )
    compact_plan = dev._json_new(
        root / "plan-compact.json",
        masks.register(root, roster_pin, code, engineering=True, metric="binned", compact=True),
    )
    return dict(root=root, code=code, roster_pin=roster_pin,
                legacy_plan=legacy_plan, compact_plan=compact_plan)


def _authorize(root, code, plan_pin, destination, *, compact, physical_uuid=None, schema_override=None,
               include_journal_format=None):
    plan = json_pin(root, plan_pin)
    steps = len(plan["groups"][GROUP]["training"])
    schema = (masks.COMPACT_ENGINEERING if compact else masks.ENGINEERING) if schema_override is None else schema_override
    token = dict(
        schema=schema,
        decision="approved",
        producer=code["commit"],
        plan=plan_pin,
        group=GROUP,
        destination=str(destination),
        physical_uuid=physical_uuid,
        query=False,
        updates=steps * len(masks.ARMS) * len(masks.NORMS),
    )
    add_fmt = compact if include_journal_format is None else include_journal_format
    if add_fmt:
        token["journal_format"] = masks.COMPACT_FORMAT
    return dev._json_new(destination.with_suffix(".approval.json"), token)


def _run_arm_split(root, plan_pin, permit, code, out, arm, norm, *, compact):
    plan = json_pin(root, plan_pin)
    steps = len(plan["groups"][GROUP]["training"])
    prefix = plan["groups"][GROUP]["scope"]["visit_period"]
    r1 = runner.stage(root, plan_pin, permit, code, GROUP, out, arm, norm, "prefix", compact=compact)
    assert r1 == dict(updates=prefix, cursor=prefix)
    r2 = runner.stage(root, plan_pin, permit, code, GROUP, out, arm, norm, "resume", compact=compact)
    assert r2 == dict(updates=steps - prefix, cursor=steps)
    r3 = runner.stage(root, plan_pin, permit, code, GROUP, out, arm, norm, "completed", compact=compact)
    assert r3["updates"] == 0 and r3["cursor"] == steps
    # Second completed re-entry must remain idempotent with 0 updates.
    r4 = runner.stage(root, plan_pin, permit, code, GROUP, out, arm, norm, "completed", compact=compact)
    assert r4["updates"] == 0 and r4["cursor"] == steps and r4["receipt"] == r3["receipt"]
    return steps


def _strip_compact_only_audit_fields(entry):
    base = {k: v for k, v in entry.items()
            if k not in ("checkpoint_bytes", "stage_cost", "journal_format",
                         "lineage", "storage_breakdown", "read_bytes")}
    endpoints = {}
    for label, ep in entry["endpoints"].items():
        endpoints[label] = {k: v for k, v in ep.items()
                            if k not in ("validation_sha256", "head_probability_sha256")}
    base["endpoints"] = endpoints
    return base


def test_default_legacy_and_compact_full_audit_equivalence_and_storage_reduction(wp06_synthetic):
    root, code = wp06_synthetic["root"], wp06_synthetic["code"]
    legacy_plan, compact_plan = wp06_synthetic["legacy_plan"], wp06_synthetic["compact_plan"]

    # Verify default legacy plan schema and lack of journal_format key.
    legacy_meta = json_pin(root, legacy_plan)
    compact_meta = json_pin(root, compact_plan)
    assert legacy_meta["schema"] == masks.PLAN and "journal_format" not in legacy_meta
    assert compact_meta["schema"] == masks.COMPACT_PLAN and compact_meta["journal_format"] == masks.COMPACT_FORMAT

    out_legacy = root / "equiv-legacy"
    out_compact = root / "equiv-compact"
    out_continuous = root / "equiv-continuous"
    permit_legacy = _authorize(root, code, legacy_plan, out_legacy, compact=False)
    permit_compact = _authorize(root, code, compact_plan, out_compact, compact=True)
    permit_cont = _authorize(root, code, compact_plan, out_continuous, compact=True)

    for norm in masks.NORMS:
        for arm in masks.ARMS:
            steps = _run_arm_split(root, legacy_plan, permit_legacy, code, out_legacy, arm, norm, compact=False)
            _run_arm_split(root, compact_plan, permit_compact, code, out_compact, arm, norm, compact=True)

    # Run continuous full reference in compact mode on important arm for both normalizations.
    for norm in masks.NORMS:
        res = runner.stage(root, compact_plan, permit_cont, code, GROUP, out_continuous,
                           "important", norm, "full", compact=True)
        assert res["updates"] == steps and res["cursor"] == steps
        p_split = compact_journal.packet(
            root, file_pin(out_compact / norm / "important" / f"compact-{steps:04d}.json"))["training"]
        p_cont = compact_journal.packet(
            root, file_pin(out_continuous / norm / "important" / f"compact-{steps:04d}.json"))["training"]
        p_leg = legacy_journal.packet(
            root, file_pin(out_legacy / norm / "important" / f"clock-{steps:04d}.pt"))["training"]
        for ref in (p_cont, p_leg):
            assert all(native._exact(p_split[k], ref[k]) for k in p_split if k != "registration")

    audit_legacy_pin = runner.audit(root, legacy_plan, permit_legacy, code, GROUP, out_legacy, compact=False)
    audit_compact_pin = runner.audit(root, compact_plan, permit_compact, code, GROUP, out_compact, compact=True)
    audit_legacy = json_pin(root, audit_legacy_pin)
    audit_compact = json_pin(root, audit_compact_pin)

    assert audit_legacy["schema"] == masks.PLAN and "journal_format" not in audit_legacy
    assert audit_compact["schema"] == masks.COMPACT_PLAN
    assert audit_compact["journal_format"] == masks.COMPACT_FORMAT

    total_legacy_bytes = 0
    total_compact_bytes = 0
    for norm in masks.NORMS:
        for arm in masks.ARMS:
            leg_entry = audit_legacy["results"][norm][arm]
            cmp_entry = audit_compact["results"][norm][arm]
            assert _strip_compact_only_audit_fields(leg_entry) == _strip_compact_only_audit_fields(cmp_entry)
            assert cmp_entry["journal_format"] == masks.COMPACT_FORMAT
            assert len(cmp_entry["lineage"]) == len(leg_entry["stage_cost"])
            bd = cmp_entry["storage_breakdown"]
            assert bd["index_bytes"] + bd["object_bytes"] == cmp_entry["checkpoint_bytes"]
            assert bd["unique_objects"] > 0 and cmp_entry["read_bytes"]["object_bytes"] > 0
            for ep in cmp_entry["endpoints"].values():
                assert len(ep["validation_sha256"]) == 64 and len(ep["head_probability_sha256"]) == 64
            total_legacy_bytes += leg_entry["checkpoint_bytes"]
            total_compact_bytes += cmp_entry["checkpoint_bytes"]

    assert total_compact_bytes < total_legacy_bytes


def test_compact_enospc_mid_resume_and_initial_cursor_safety_and_exact_retry(wp06_synthetic, monkeypatch):
    root, code = wp06_synthetic["root"], wp06_synthetic["code"]
    compact_plan = wp06_synthetic["compact_plan"]

    # Reference fault-free compact run.
    out_clean = root / "enospc-clean"
    permit_clean = _authorize(root, code, compact_plan, out_clean, compact=True)
    steps = _run_arm_split(root, compact_plan, permit_clean, code, out_clean, "important", "retained", compact=True)

    # 1) ENOSPC during initial commit (step 0): cursor must stay at 0, retry finishes cleanly.
    out_fault = root / "enospc-fault"
    permit_fault = _authorize(root, code, compact_plan, out_fault, compact=True)
    real_atomic = compact_journal._atomic_new

    def fail_initial(path, body):
        if path.name == "compact-0000.json":
            raise OSError(ENOSPC, "injected disk full on initial")
        return real_atomic(path, body)

    monkeypatch.setattr(compact_journal, "_atomic_new", fail_initial)
    res0 = runner.stage(root, compact_plan, permit_fault, code, GROUP, out_fault,
                        "important", "retained", "prefix", compact=True)
    assert res0 == dict(status="waiting_storage", updates=0, cursor=0, uncommitted_state_discarded=True)
    assert not (out_fault / "retained" / "important" / "compact-0000.json").exists()

    # Restore writer and finish prefix (steps 0 -> 2).
    monkeypatch.setattr(compact_journal, "_atomic_new", real_atomic)
    res1 = runner.stage(root, compact_plan, permit_fault, code, GROUP, out_fault,
                        "important", "retained", "prefix", compact=True)
    assert res1 == dict(updates=2, cursor=2)

    # 2) ENOSPC mid-resume right before committing compact-0006.json (after compact-0004.json succeeded).
    def fail_step6(path, body):
        if path.name == "compact-0006.json":
            raise OSError(ENOSPC, "injected disk full on step 6")
        return real_atomic(path, body)

    monkeypatch.setattr(compact_journal, "_atomic_new", fail_step6)
    res2 = runner.stage(root, compact_plan, permit_fault, code, GROUP, out_fault,
                        "important", "retained", "resume", compact=True)
    assert res2 == dict(status="waiting_storage", updates=2, cursor=4, uncommitted_state_discarded=True)
    assert (out_fault / "retained" / "important" / "compact-0004.json").exists()
    assert not (out_fault / "retained" / "important" / "compact-0006.json").exists()

    # Restore writer and retry resume (steps 4 -> 10) + completed (0 updates).
    monkeypatch.setattr(compact_journal, "_atomic_new", real_atomic)
    res3 = runner.stage(root, compact_plan, permit_fault, code, GROUP, out_fault,
                        "important", "retained", "resume", compact=True)
    assert res3 == dict(updates=steps - 4, cursor=steps)
    res4 = runner.stage(root, compact_plan, permit_fault, code, GROUP, out_fault,
                        "important", "retained", "completed", compact=True)
    assert res4["updates"] == 0 and res4["cursor"] == steps

    p_clean = compact_journal.packet(
        root, file_pin(out_clean / "retained" / "important" / f"compact-{steps:04d}.json"))["training"]
    p_fault = compact_journal.packet(
        root, file_pin(out_fault / "retained" / "important" / f"compact-{steps:04d}.json"))["training"]
    assert all(native._exact(p_clean[k], p_fault[k]) for k in p_clean if k != "registration")


def test_compact_rejects_format_mismatches_and_mixed_directories(wp06_synthetic):
    root, code = wp06_synthetic["root"], wp06_synthetic["code"]
    legacy_plan, compact_plan = wp06_synthetic["legacy_plan"], wp06_synthetic["compact_plan"]

    # 1) Legacy plan with compact=True rejected; compact plan with compact=False rejected.
    dest = root / "mismatch-1"
    permit_leg = _authorize(root, code, legacy_plan, dest, compact=False)
    with pytest.raises(ValueError, match="Foreign fixed mask registration"):
        masks.approve(root, legacy_plan, permit_leg, code, GROUP, dest, compact=True)

    dest2 = root / "mismatch-2"
    permit_cmp = _authorize(root, code, compact_plan, dest2, compact=True)
    with pytest.raises(ValueError, match="Foreign fixed mask registration"):
        masks.approve(root, compact_plan, permit_cmp, code, GROUP, dest2, compact=False)

    # 2) Compact plan paired with legacy approval schema or missing journal_format rejected.
    dest3 = root / "mismatch-3"
    bad_permit = _authorize(root, code, compact_plan, dest3, compact=True,
                            schema_override=masks.ENGINEERING, include_journal_format=False)
    with pytest.raises(ValueError, match="authority differs"):
        masks.approve(root, compact_plan, bad_permit, code, GROUP, dest3, compact=True)

    # 3) Legacy plan paired with compact approval schema rejected.
    dest4 = root / "mismatch-4"
    bad_permit2 = _authorize(root, code, legacy_plan, dest4, compact=False,
                             schema_override=masks.COMPACT_ENGINEERING, include_journal_format=True)
    with pytest.raises(ValueError, match="authority differs"):
        masks.approve(root, legacy_plan, bad_permit2, code, GROUP, dest4, compact=False)

    # 4) Mixing clock-*.pt into compact arm directory is rejected.
    dest5 = root / "mix-legacy-in-compact"
    permit5 = _authorize(root, code, compact_plan, dest5, compact=True)
    arm_dir = dest5 / "retained" / "important"
    arm_dir.mkdir(parents=True)
    (arm_dir / "clock-0000.pt").write_bytes(b"foreign")
    with pytest.raises(ValueError, match="cannot share an arm"):
        runner.stage(root, compact_plan, permit5, code, GROUP, dest5, "important", "retained", "prefix", compact=True)

    # 5) Mixing compact-*.json into legacy arm directory is rejected.
    dest6 = root / "mix-compact-in-legacy"
    permit6 = _authorize(root, code, legacy_plan, dest6, compact=False)
    arm_dir6 = dest6 / "retained" / "important"
    arm_dir6.mkdir(parents=True)
    (arm_dir6 / "compact-0000.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot share an arm"):
        runner.stage(root, legacy_plan, permit6, code, GROUP, dest6, "important", "retained", "prefix", compact=False)


def test_compact_rejects_missing_parent_truncation_same_size_tamper_and_cross_arm_copy(wp06_synthetic):
    root, code = wp06_synthetic["root"], wp06_synthetic["code"]
    compact_plan = wp06_synthetic["compact_plan"]

    base = root / "tamper-base"
    permit_base = _authorize(root, code, compact_plan, base, compact=True)
    steps = _run_arm_split(root, compact_plan, permit_base, code, base, "important", "retained", compact=True)
    src_arm = base / "retained" / "important"
    reg_spec = json_pin(root, file_pin(src_arm / "registration.json"))
    contract = digest(reg_spec)

    # 1) Missing parent index (delete compact-0000.json) -> rejected.
    d_parent = root / "tamper-missing-parent"
    shutil.copytree(src_arm, d_parent)
    (d_parent / "compact-0000.json").unlink()
    with pytest.raises(ValueError, match="parent, contract or cursor"):
        compact_journal.checkpoints(root, d_parent, contract, steps=steps, read_all=True)

    # 2) Truncated events object -> rejected.
    d_trunc = root / "tamper-trunc"
    shutil.copytree(src_arm, d_trunc)
    manifest_last = json.loads((d_trunc / f"compact-{steps:04d}.json").read_bytes())
    ev_path = d_trunc / "objects" / (manifest_last["objects"]["events"]["sha256"] + ".z")
    ev_path.chmod(0o644)
    ev_path.write_bytes(ev_path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated|size"):
        compact_journal.checkpoints(root, d_trunc, contract, steps=steps, read_all=False)

    # 3) Same-byte-length bit flip on an OLD historical dynamic object (step 2 optimizer):
    #    independent full-scan (read_all=True, used by audit) MUST detect it!
    d_old = root / "tamper-old-same-size"
    shutil.copytree(src_arm, d_old)
    manifest_step2 = json.loads((d_old / "compact-0002.json").read_bytes())
    old_opt_sha = manifest_step2["objects"]["optimizer"]["sha256"]
    assert old_opt_sha != manifest_last["objects"]["optimizer"]["sha256"]
    old_opt = d_old / "objects" / f"{old_opt_sha}.z"
    original = old_opt.read_bytes()
    old_opt.chmod(0o644)
    old_opt.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    assert old_opt.stat().st_size == len(original)
    with pytest.raises(ValueError, match="Compact object hash differs"):
        compact_journal.checkpoints(root, d_old, contract, steps=steps, read_all=True)

    # 4) Cross-arm mixing: copying important arm checkpoints into low_weight arm must be rejected.
    dest_cross = root / "tamper-cross-arm"
    permit_cross = _authorize(root, code, compact_plan, dest_cross, compact=True)
    low_dir = dest_cross / "retained" / "low_weight"
    low_dir.parent.mkdir(parents=True)
    shutil.copytree(src_arm, low_dir)
    # Remove registration.json so stage writes low_weight's own registration, then hits compact checkpoints.
    (low_dir / "registration.json").unlink()
    with pytest.raises(ValueError, match="parent, contract or cursor"):
        runner.stage(root, compact_plan, permit_cross, code, GROUP, dest_cross,
                     "low_weight", "retained", "resume", compact=True)


def test_cli_main_compact_journal_flags_and_rejection(wp06_synthetic, monkeypatch, capsys):
    root, code = wp06_synthetic["root"], wp06_synthetic["code"]
    roster_pin = wp06_synthetic["roster_pin"]

    monkeypatch.setattr(runner, "code_snapshot", lambda: code)
    monkeypatch.setattr(runner, "require_frozen_code", lambda snap: None)

    # 1) CLI prepare --compact-journal
    cli_plan_path = root / "cli-compact-plan.json"
    monkeypatch.setattr(sys, "argv", [
        "run_wp06_fixed_masks.py", "--runs", str(root), "--expected-commit", code["commit"],
        "prepare", "--engineering", "--metric", "binned", "--compact-journal",
        "--roster", roster_pin["path"], roster_pin["sha256"], "--out", str(cli_plan_path),
    ])
    runner.main()
    plan_pin = json.loads(capsys.readouterr().out)
    plan_data = json_pin(root, plan_pin)
    assert plan_data["schema"] == masks.COMPACT_PLAN and plan_data["journal_format"] == masks.COMPACT_FORMAT

    # 2) CLI stage --compact-journal prefix -> resume -> completed
    cli_out = root / "cli-compact-out"
    permit = _authorize(root, code, plan_pin, cli_out, compact=True)
    for phase in ("prefix", "resume", "completed"):
        monkeypatch.setattr(sys, "argv", [
            "run_wp06_fixed_masks.py", "--runs", str(root), "--expected-commit", code["commit"],
            "stage", "--compact-journal",
            "--plan", plan_pin["path"], plan_pin["sha256"],
            "--approval", permit["path"], permit["sha256"],
            "--group", GROUP, "--out", str(cli_out),
            "--arm", "important", "--normalization", "retained", "--phase", phase,
        ])
        runner.main()
        out_json = json.loads(capsys.readouterr().out)
        if phase == "completed":
            assert out_json["updates"] == 0

    # 3) CLI stage WITHOUT --compact-journal against compact plan must be rejected.
    monkeypatch.setattr(sys, "argv", [
        "run_wp06_fixed_masks.py", "--runs", str(root), "--expected-commit", code["commit"],
        "stage",
        "--plan", plan_pin["path"], plan_pin["sha256"],
        "--approval", permit["path"], permit["sha256"],
        "--group", GROUP, "--out", str(cli_out),
        "--arm", "important", "--normalization", "retained", "--phase", "completed",
    ])
    with pytest.raises(ValueError, match="Foreign fixed mask registration"):
        runner.main()


def test_cross_process_subprocess_compact_cli_when_clean(tmp_path):
    """Run real separate OS processes for prepare -> prefix -> resume -> completed when tree is clean."""
    snap = code_snapshot()
    if snap["dirty"]:
        pytest.skip("Cross-process frozen-code CLI test runs on a clean committed checkout")
    root = tmp_path.resolve()
    fixture_dir = root / "fixture"
    fixture.init(fixture_dir)
    roster_pin = wp08_design.prepare(
        root, root / "roster.json", snap, fixture=fixture_dir, slot_budget=True, compact=True,
    )
    script = str(Path(__file__).resolve().parents[1] / "scripts" / "run_wp06_fixed_masks.py")
    plan_path = root / "sub-plan.json"
    prep = subprocess.run(
        [sys.executable, "-B", script, "--runs", str(root), "--expected-commit", snap["commit"],
         "prepare", "--engineering", "--metric", "binned", "--compact-journal",
         "--roster", roster_pin["path"], roster_pin["sha256"], "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    assert prep.returncode == 0, prep.stderr
    plan_pin = json.loads(prep.stdout)
    out_dir = root / "sub-run"
    permit = _authorize(root, snap, plan_pin, out_dir, compact=True)
    for phase, expected_updates in (("prefix", 2), ("resume", 8), ("completed", 0)):
        proc = subprocess.run(
            [sys.executable, "-B", script, "--runs", str(root), "--expected-commit", snap["commit"],
             "stage", "--compact-journal",
             "--plan", plan_pin["path"], plan_pin["sha256"],
             "--approval", permit["path"], permit["sha256"],
             "--group", GROUP, "--out", str(out_dir),
             "--arm", "important", "--normalization", "retained", "--phase", phase],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout)["updates"] == expected_updates
    # Cross-process mismatch (omitting --compact-journal) must fail non-zero.
    bad = subprocess.run(
        [sys.executable, "-B", script, "--runs", str(root), "--expected-commit", snap["commit"],
         "stage",
         "--plan", plan_pin["path"], plan_pin["sha256"],
         "--approval", permit["path"], permit["sha256"],
         "--group", GROUP, "--out", str(out_dir),
         "--arm", "important", "--normalization", "retained", "--phase", "completed"],
        capture_output=True, text=True,
    )
    assert bad.returncode != 0
