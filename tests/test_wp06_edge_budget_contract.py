"""Contract, compatibility, rejection, compact-journal and diagnostic readout tests for WP06 edge-budget & edge-disjoint matching."""
import json
import shutil
import sys

import numpy as np
import pytest
import torch

from evaluation.frozen_training_stages import file_pin, json_pin
from evaluation.wp06_coverage import materialize, row_sums
from scripts import run_wp06_fixed_masks as runner
from transfer import native_live_pair as wp08_design
from transfer import native_live_pair_fixture as fixture
from transfer import native_scale_training as native
from transfer import registered_development as dev
from transfer import wp06_released_fixed_masks as masks
from transfer import wp08_compact_journal as compact_journal
from transfer.band_graph_control import row_coo


GROUP = "paviaU/64"


def grid3x3_graph():
    """Build a 3x3 8-connected graph (n=9, e_off=40) mirroring Xuzhou/HongHu topology."""
    coords = [(r, c) for r in range(3) for c in range(3)]
    edges = []
    weights = []
    idx = 0
    for r, (ry, rx) in enumerate(coords):
        for c, (cy, cx) in enumerate(coords):
            if max(abs(ry - cy), abs(rx - cx)) <= 1:
                edges.append((r, c))
                # Distinct positive weights so every subset has strict weight discrimination.
                weights.append(1.0 + ((idx * 37 + 13) % 97) / 100.0 + idx * 1e-4)
                idx += 1
    centers = np.array([(ry * 10.0, rx * 10.0) for ry, rx in coords], dtype=np.float64)
    return row_coo(edges, weights, 9), centers


def _authorize(root, code, plan_pin, destination, *, compact, edge_budget=4, edge_disjoint=False,
               include_budget_fields=None):
    plan = json_pin(root, plan_pin)
    steps = len(plan["groups"][GROUP]["training"])
    schema = masks.COMPACT_ENGINEERING if compact else masks.ENGINEERING
    token = dict(
        schema=schema,
        decision="approved",
        producer=code["commit"],
        plan=plan_pin,
        group=GROUP,
        destination=str(destination),
        physical_uuid=None,
        query=False,
        updates=steps * len(masks.ARMS) * len(masks.NORMS),
    )
    if compact:
        token["journal_format"] = masks.COMPACT_FORMAT
    non_default = (edge_budget != masks.DEFAULT_EDGE_BUDGET) or edge_disjoint
    add_budget = non_default if include_budget_fields is None else include_budget_fields
    if add_budget:
        token["edge_budget"] = edge_budget
        token["edge_disjoint"] = edge_disjoint
    return dev._json_new(destination.with_suffix(".approval.json"), token)


@pytest.fixture(scope="module")
def wp06_budget_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("wp06_edge_budget_root")
    code = dict(commit="c" * 40, source_hash="d" * 64)
    fixture_dir = root / "fixture"
    fixture.init(fixture_dir)
    roster_pin = wp08_design.prepare(
        root, root / "roster.json", code, fixture=fixture_dir, slot_budget=True, compact=True,
    )
    plan_default = dev._json_new(
        root / "plan-default.json",
        masks.register(root, roster_pin, code, engineering=True, metric="binned", compact=True),
    )
    plan_ed4 = dev._json_new(
        root / "plan-ed4.json",
        masks.register(root, roster_pin, code, engineering=True, metric="binned", compact=True,
                       edge_budget=4, edge_disjoint=True),
    )
    plan_eb2 = dev._json_new(
        root / "plan-eb2.json",
        masks.register(root, roster_pin, code, engineering=True, metric="binned", compact=True,
                       edge_budget=2, edge_disjoint=False),
    )
    return dict(root=root, code=code, roster_pin=roster_pin,
                plan_default=plan_default, plan_ed4=plan_ed4, plan_eb2=plan_eb2)


def test_grid3x3_default_fails_while_edge_disjoint_and_smaller_budgets_unlock():
    graph, centers = grid3x3_graph()
    assert graph._nnz() - graph.shape[0] == 40

    # Default 4-edge vertex-disjoint K2,2 cannot pack 2 disjoint 4-node motifs into 9-node 3x3 grid.
    m_def, proof_def = masks.design(graph, centers, "binned")
    assert not proof_def["matched"] and all(not v for v in m_def.values())

    # Opt-in edge-disjoint 4-edge K2,2 unlocks the 3x3 grid with exact receiver/sender/distance matching.
    for metric in ("binned", "exact"):
        m_ed, proof_ed = masks.design(
            graph, centers, metric, grid=(3, 3), shape=(30, 30), edge_budget=4, edge_disjoint=True
        )
        assert proof_ed["matched"] and proof_ed["removed"] == 4
        assert set(m_ed) == set(masks.ARMS) and len({tuple(v) for v in m_ed.values()}) == len(masks.ARMS)
        for arm, mask in m_ed.items():
            for norm in masks.NORMS:
                a2 = materialize(graph, mask, norm)
                assert a2._nnz() == graph._nnz() - len(mask)
                if norm == "fixed_row_mass":
                    torch.testing.assert_close(row_sums(a2), row_sums(graph))

    # Opt-in smaller edge budgets (1, 2, 3) unlock with receiver-degree & distance-bin matching.
    for eb in (1, 2, 3):
        for metric in ("binned", "exact"):
            m_eb, proof_eb = masks.design(
                graph, centers, metric, grid=(3, 3), shape=(30, 30), edge_budget=eb, edge_disjoint=False
            )
            assert proof_eb["matched"] and proof_eb["removed"] == eb
            assert len({tuple(v) for v in m_eb.values()}) == len(masks.ARMS)
            for arm, mask in m_eb.items():
                if arm != "full":
                    assert len(mask) == eb
                for norm in masks.NORMS:
                    a2 = materialize(graph, mask, norm)
                    assert a2._nnz() == graph._nnz() - len(mask)
                    if norm == "fixed_row_mass":
                        torch.testing.assert_close(row_sums(a2), row_sums(graph))


def test_invalid_and_isolated_edge_budgets_rejected_or_fallback():
    graph, centers = grid3x3_graph()
    for bad in (0, -1, 5, 1.5, True, False, "2", None):
        with pytest.raises(ValueError, match="Unsupported WP06 edge_budget"):
            masks.validate_contract_options(bad, False)
        with pytest.raises(ValueError, match="Unsupported WP06 edge_budget"):
            masks.design(graph, centers, edge_budget=bad)

    for eb in (1, 2, 3):
        with pytest.raises(ValueError, match="edge_disjoint matching requires edge_budget == 4"):
            masks.validate_contract_options(eb, True)
        with pytest.raises(ValueError, match="edge_disjoint matching requires edge_budget == 4"):
            masks.design(graph, centers, edge_budget=eb, edge_disjoint=True)

    # Tiny isolated 3-node graph (e_off=4, cap=0) safely falls back for all budgets and modes.
    tiny_edges = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 0), (1, 2), (2, 1)]
    tiny_weights = [1.0, 1.0, 1.0, 0.5, 0.6, 0.7, 0.8]
    tiny = row_coo(tiny_edges, tiny_weights, 3)
    tiny_centers = np.array([(0.0, 0.0), (0.0, 10.0), (0.0, 20.0)], dtype=np.float64)
    for eb, ed in ((4, False), (4, True), (3, False), (2, False), (1, False)):
        m, proof = masks.design(tiny, tiny_centers, edge_budget=eb, edge_disjoint=ed)
        assert not proof["matched"] and all(not v for v in m.values())
        assert materialize(tiny, m["important"], "fixed_row_mass") is tiny


def test_plan_approval_and_contract_strong_binding_rejects_mismatches(wp06_budget_fixture):
    root, code = wp06_budget_fixture["root"], wp06_budget_fixture["code"]
    plan_default = wp06_budget_fixture["plan_default"]
    plan_ed4 = wp06_budget_fixture["plan_ed4"]
    plan_eb2 = wp06_budget_fixture["plan_eb2"]

    # Default plan keeps exact legacy keys (no edge_budget / edge_disjoint keys).
    def_meta = json_pin(root, plan_default)
    assert "edge_budget" not in def_meta and "edge_disjoint" not in def_meta
    assert def_meta["policy"] == masks.POLICIES["binned"]

    # Non-default plans carry explicit edge_budget & edge_disjoint keys.
    eb2_meta = json_pin(root, plan_eb2)
    ed4_meta = json_pin(root, plan_ed4)
    assert eb2_meta["edge_budget"] == 2 and eb2_meta["edge_disjoint"] is False
    assert ed4_meta["edge_budget"] == 4 and ed4_meta["edge_disjoint"] is True

    # 1) Calling approve with default options against edge_budget=2 or edge_disjoint=True plan -> rejected.
    dest1 = root / "mismatch-eb2-as-default"
    p_eb2 = _authorize(root, code, plan_eb2, dest1, compact=True, edge_budget=2, edge_disjoint=False)
    with pytest.raises(ValueError, match="Foreign fixed mask registration"):
        masks.approve(root, plan_eb2, p_eb2, code, GROUP, dest1, compact=True)
    with pytest.raises(ValueError, match="Foreign fixed mask registration"):
        masks.approve(root, plan_eb2, p_eb2, code, GROUP, dest1, compact=True, edge_budget=1)

    dest2 = root / "mismatch-ed4-as-default"
    p_ed4 = _authorize(root, code, plan_ed4, dest2, compact=True, edge_budget=4, edge_disjoint=True)
    with pytest.raises(ValueError, match="Foreign fixed mask registration"):
        masks.approve(root, plan_ed4, p_ed4, code, GROUP, dest2, compact=True)

    # 2) Calling approve with non-default options against default plan -> rejected.
    dest3 = root / "mismatch-default-as-ed4"
    p_def = _authorize(root, code, plan_default, dest3, compact=True)
    with pytest.raises(ValueError, match="Foreign fixed mask registration"):
        masks.approve(root, plan_default, p_def, code, GROUP, dest3, compact=True, edge_budget=4, edge_disjoint=True)
    with pytest.raises(ValueError, match="Foreign fixed mask registration"):
        masks.approve(root, plan_default, p_def, code, GROUP, dest3, compact=True, edge_budget=2)

    # 3) Approval missing edge_budget/edge_disjoint for non-default plan -> rejected.
    dest4 = root / "mismatch-legacy-permit-on-eb2"
    bad_permit = _authorize(root, code, plan_eb2, dest4, compact=True, edge_budget=2, include_budget_fields=False)
    with pytest.raises(ValueError, match="authority differs"):
        masks.approve(root, plan_eb2, bad_permit, code, GROUP, dest4, compact=True, edge_budget=2)


@pytest.mark.parametrize("edge_budget,edge_disjoint,plan_key", [
    (2, False, "plan_eb2"),
    (4, True, "plan_ed4"),
])
def test_compact_journal_resume_equivalence_and_diagnostic_readout(wp06_budget_fixture, edge_budget, edge_disjoint, plan_key):
    root, code = wp06_budget_fixture["root"], wp06_budget_fixture["code"]
    plan_pin = wp06_budget_fixture[plan_key]
    plan = json_pin(root, plan_pin)
    steps = len(plan["groups"][GROUP]["training"])
    prefix = plan["groups"][GROUP]["scope"]["visit_period"]

    out_split = root / f"run-split-{plan_key}"
    out_full = root / f"run-full-{plan_key}"
    permit_split = _authorize(root, code, plan_pin, out_split, compact=True,
                              edge_budget=edge_budget, edge_disjoint=edge_disjoint)
    permit_full = _authorize(root, code, plan_pin, out_full, compact=True,
                             edge_budget=edge_budget, edge_disjoint=edge_disjoint)

    for norm in masks.NORMS:
        for arm in masks.ARMS:
            r1 = runner.stage(root, plan_pin, permit_split, code, GROUP, out_split, arm, norm, "prefix",
                              compact=True, edge_budget=edge_budget, edge_disjoint=edge_disjoint)
            assert r1 == dict(updates=prefix, cursor=prefix)
            r2 = runner.stage(root, plan_pin, permit_split, code, GROUP, out_split, arm, norm, "resume",
                              compact=True, edge_budget=edge_budget, edge_disjoint=edge_disjoint)
            assert r2 == dict(updates=steps - prefix, cursor=steps)
            r3 = runner.stage(root, plan_pin, permit_split, code, GROUP, out_split, arm, norm, "completed",
                              compact=True, edge_budget=edge_budget, edge_disjoint=edge_disjoint)
            assert r3["updates"] == 0 and r3["cursor"] == steps

    # Verify split compact run matches continuous full run bit-for-bit on important arm.
    res_full = runner.stage(root, plan_pin, permit_full, code, GROUP, out_full, "important", "retained", "full",
                            compact=True, edge_budget=edge_budget, edge_disjoint=edge_disjoint)
    assert res_full["updates"] == steps
    p_split = compact_journal.packet(
        root, file_pin(out_split / "retained" / "important" / f"compact-{steps:04d}.json"))["training"]
    p_full = compact_journal.packet(
        root, file_pin(out_full / "retained" / "important" / f"compact-{steps:04d}.json"))["training"]
    assert all(native._exact(p_split[k], p_full[k]) for k in p_split if k != "registration")

    # Audit and verify isolated direct/all diagnostic signal readout denominators are identical across all 5 arms.
    audit_pin = runner.audit(root, plan_pin, permit_split, code, GROUP, out_split,
                             compact=True, edge_budget=edge_budget, edge_disjoint=edge_disjoint)
    audit_data = json_pin(root, audit_pin)
    assert audit_data["journal_format"] == masks.COMPACT_FORMAT
    assert audit_data["edge_budget"] == edge_budget and audit_data["edge_disjoint"] is edge_disjoint
    for norm in masks.NORMS:
        full_diag = audit_data["results"][norm]["full"]["diagnostic_last"]
        for arm in masks.ARMS:
            diag = audit_data["results"][norm][arm]["diagnostic_last"]
            for head in masks.HEADS:
                for part in ("all", "direct"):
                    assert diag[head][part]["support"] == full_diag[head][part]["support"]
                    if part == "all":
                        assert sum(diag[head][part]["support"]) > 0

    # Cross-contract checkpoint copy (copying non-default arm into default arm) must be rejected.
    dest_cross = root / f"cross-copy-{plan_key}"
    permit_def = _authorize(root, code, wp06_budget_fixture["plan_default"], dest_cross, compact=True)
    target_dir = dest_cross / "retained" / "important"
    target_dir.parent.mkdir(parents=True)
    shutil.copytree(out_split / "retained" / "important", target_dir)
    (target_dir / "registration.json").unlink()
    with pytest.raises(ValueError, match="parent, contract or cursor"):
        runner.stage(root, wp06_budget_fixture["plan_default"], permit_def, code, GROUP, dest_cross,
                     "important", "retained", "resume", compact=True)


def test_cli_edge_budget_flags_and_rejection(wp06_budget_fixture, monkeypatch, capsys):
    root, code = wp06_budget_fixture["root"], wp06_budget_fixture["code"]
    roster_pin = wp06_budget_fixture["roster_pin"]
    monkeypatch.setattr(runner, "code_snapshot", lambda: code)
    monkeypatch.setattr(runner, "require_frozen_code", lambda snap: None)

    cli_plan = root / "cli-eb2-plan.json"
    monkeypatch.setattr(sys, "argv", [
        "run_wp06_fixed_masks.py", "--runs", str(root), "--expected-commit", code["commit"],
        "prepare", "--engineering", "--metric", "binned", "--compact-journal", "--edge-budget", "2",
        "--roster", roster_pin["path"], roster_pin["sha256"], "--out", str(cli_plan),
    ])
    runner.main()
    plan_pin = json.loads(capsys.readouterr().out)
    plan_data = json_pin(root, plan_pin)
    assert plan_data["edge_budget"] == 2 and plan_data["edge_disjoint"] is False

    # Passing wrong --edge-budget (default 4) to stage against edge_budget=2 plan must fail.
    cli_out = root / "cli-eb2-out"
    permit = _authorize(root, code, plan_pin, cli_out, compact=True, edge_budget=2)
    monkeypatch.setattr(sys, "argv", [
        "run_wp06_fixed_masks.py", "--runs", str(root), "--expected-commit", code["commit"],
        "stage", "--compact-journal",
        "--plan", plan_pin["path"], plan_pin["sha256"],
        "--approval", permit["path"], permit["sha256"],
        "--group", GROUP, "--out", str(cli_out),
        "--arm", "important", "--normalization", "retained", "--phase", "prefix",
    ])
    with pytest.raises(ValueError, match="Foreign fixed mask registration"):
        runner.main()

    # Passing illegal --edge-budget 0 must fail before touching any run state.
    monkeypatch.setattr(sys, "argv", [
        "run_wp06_fixed_masks.py", "--runs", str(root), "--expected-commit", code["commit"],
        "prepare", "--engineering", "--edge-budget", "0",
        "--roster", roster_pin["path"], roster_pin["sha256"], "--out", str(root / "cli-bad.json"),
    ])
    with pytest.raises(ValueError, match="Unsupported WP06 edge_budget"):
        runner.main()
