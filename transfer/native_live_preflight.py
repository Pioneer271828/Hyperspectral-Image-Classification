"""Register zero-update eligibility using the published development banks."""

from collections import Counter
from time import perf_counter
from unittest.mock import patch

import torch

from model.region_pixel_alignment import pool_regions
from research_runtime import external_directory
from scripts.run_wp06_frozen_donor import PAVIA_MODEL
from transfer import registered_development as dev
from transfer.development_block_probe import VIEWS
from transfer.g3_training import state_hash
from transfer.native_live_audit import candidates
from transfer.native_support_campaign import BUDGET_ARMS
from transfer.native_live_slots import ARMS, DISTANCES, NativeLiveSlots
from transfer.native_released_preflight import open_bank
from transfer.native_scale_observation import forward, from_bank


PAVIA_PUBLICATION = "54c87a5f5d4a84bc4d6e4055dbf8874f633874dce7a01d82d79a66488073c8a4"


@torch.no_grad()
def preflight(out, runs, code, *, slot_budget=False):
    runs = external_directory(runs)
    publication = dict(path=str(runs / "wp02-paviau-bank-nov18.json"), sha256=PAVIA_PUBLICATION)
    started = perf_counter()
    scenes = {}
    policy = dict(version=1, arm="joint_remote", warmup=2, every=2, device="cpu")
    for name in ("paviaU", "xuzhou", "whu-honghu"):
        bank, _, intake = open_bank(runs, name, publication=publication if name == "paviaU" else None)
        model = intake.baseline.eval()
        model.backbone.adapter.cache_attention = False
        if name == "paviaU" and model.backbone_kwargs["graph_mode"] != PAVIA_MODEL["graph_mode"]:
            raise ValueError("Development-only PaviaU backbone differs from native graph")
        state = state_hash(model)
        roles = {}
        scale = 50 if name == "paviaU" else 100
        stage = model.backbone.forward_stages
        for role in ("devtrain", "devval"):
            rows = bank.role_rows(role)
            counts = Counter(blocks=len(rows), labels=sum(len(row["samples"]) for row in rows))
            reasons = Counter()
            budget_counts = {arm: Counter() for arm in BUDGET_ARMS}
            for ordinal, row in enumerate(rows):
                actual, _ = from_bank(bank, role, row["id"], VIEWS["full"], 1, code["commit"])
                parts = []

                def observe(*args, **kwargs):
                    parts.append((args[2].coalesce(), args[3].coalesce(),
                                  model.backbone.graph_stage1(args[1], args[3], name)))
                    return stage(*args, **kwargs)

                with patch.object(model.backbone, "forward_stages", observe):
                    _, trace = forward(model, actual, code["commit"], role, graph_scale=scale)
                if len(parts) != 1:
                    raise ValueError("The zero-update source must contain exactly one native graph")
                q, graph, regions = parts[0]
                raw = torch.from_numpy(actual.view.observation.spectral.copy())
                spectra = pool_regions(q, raw.flatten(0, 1))[:, :32]
                descriptor = regions[:, :32]
                n = q.shape[1]
                entry = dict(adjacency=graph, spectra=spectra, graph_features=descriptor,
                    identity=dict(grid=trace["grid"]),
                    context=dict(block=str(ordinal), role=role, node_ids=list(range(n)), partitions=[0]*n))
                selector = NativeLiveSlots(entry, policy, 19064, 8)
                plan = selector._plan(spectra, descriptor, 0)
                expected, misses = candidates(selector, spectra, descriptor, 0)
                if expected != plan["rows"] or misses != plan["failures"] or len(expected)+sum(misses.values()) != n:
                    raise ValueError("Real input geometry differs from independent eligibility counts")
                counts.update(receivers=n, matchable=len(expected), empty_blocks=int(not expected),
                              blocks_with_released_points=int(bool(row["samples"])))
                if expected:
                    counts.update(matchable_blocks=1)
                reasons.update(misses)
                if selector.step or selector.epoch:
                    raise ValueError("Observation preflight advanced a support schedule")
                if slot_budget:
                    for arm, (mode, refresh, schedule) in BUDGET_ARMS.items():
                        active_policy = dict(policy, version=2, arm=mode, refresh=refresh, slot_schedule=schedule)
                        probe = NativeLiveSlots(entry, active_policy, 19064, 8)
                        for step in (1, 3, 5, 7):
                            rendered, _ = probe.render(graph, descriptor, spectra, descriptor,
                                                       step=step if role == "devtrain" else None)
                            row_budget = probe.snapshot()["budget"]
                            if row_budget["used"] > row_budget["cap"] or (
                                    row_budget["used"] == 0 and not torch.equal(rendered.indices(), graph.indices())):
                                raise ValueError("Released local fallback or slot bound differs")
                            budget_counts[arm].update({f"cap_at_{step}": row_budget["cap"],
                                                        f"used_at_{step}": row_budget["used"],
                                                        f"empty_at_{step}": int(row_budget["used"] == 0)})

            roles[role] = dict(counts, excluded=dict(reasons))
            if slot_budget:
                roles[role]["zero_update_budget_projections"] = {k:dict(v) for k,v in budget_counts.items()}
        if state_hash(model) != state:
            raise ValueError("Zero-update preflight mutated the frozen model")
        scenes[name] = dict(roles=roles, graph_scale=scale, source_sha256=state,
                            approved_bank_sha256=bank.pin["sha256"])
    return dev._json_new(external_directory(out), dict(version=3, scope="authorized_development_zero_update",
        code=code["commit"], scenes=scenes, updates=0, query=0, raw_gt=0, labels_added=0,
        design=dict(arms=list(ARMS), windows="first admitted visit per tile of registered epoch",
            schedule=dict(warmup=2, every=2), distances=list(DISTANCES), support="one shared incoming slot per matched row",
            no_match="preserve original neighborhood", validation="fixed local topology, same released roles",
            seeds=[64,512,2048], condition="fixed exposure clock only", uses_predictions_for_trigger=False,
            uses_labels_for_trigger=False, future_update_budget="requires authorization and an immutable exposure plan"),
        **({"budget_arms": BUDGET_ARMS, "budget_probe_steps": [1, 3, 5, 7]} if slot_budget else {}),
        wall_seconds=perf_counter()-started))
