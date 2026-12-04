"""Replay static and refreshed remote slots on the exact archived model steps."""

import argparse
from collections import Counter
from copy import deepcopy
import io
import json
from pathlib import Path
import tarfile
from time import perf_counter

import numpy as np
import torch

from evaluation import wp06_frozen_donor as donor
from evaluation.wp08_remote_slots import MODES, replay, seal, verify_support
from model.research_config import digest
from research_runtime import code_snapshot, hash_file, require_frozen_code, tensor_hash
from scripts.run_wp06_frozen_donor import pavia, unpack_member, xuzhou
from scripts.run_wp08_frozen_slots import audited_native, dump, metrics, regional_spectra, table
from transfer.development_block_probe import VIEWS
from transfer.g3_training import state_hash
from transfer.native_released_points import bind
from transfer.native_scale_observation import from_bank


STATIC = "static_initial"


def stages_pavia(project, scene, steps, source):
    file = project / "backups/paper-a-three-scene-source-20261127/PaviaU-capsule.tar.gz"
    donor.require(hash_file(file) == source["capsule"], "PaviaU frozen trajectory source changed")
    with tarfile.open(file) as capsule:
        roster = json.loads(unpack_member(capsule, "index.json", source["archive_index"]))
        for seed, (template, selected) in scene.models.items():
            models = []
            for step in steps[str(seed)]:
                location = f"execution/paviaU-s{seed}-native/stages/{step:06d}/state.pt"
                pin = roster["files"][location]["sha256"]
                state = torch.load(io.BytesIO(unpack_member(capsule, f"objects/{pin}", pin)),
                                   map_location="cpu", weights_only=True)
                model = deepcopy(template)
                model.load_state_dict(state["model"], strict=True)
                model.eval().requires_grad_(False)
                if step == selected["step"]:
                    donor.require(state_hash(model) == state_hash(template), "Selected PaviaU checkpoint differs")
                models.append((step, pin, model))
            yield seed, models


def stages_xuzhou(project, scene, source):
    for seed, (template, selected) in scene.models.items():
        path = project / f"backups/wp07-scale16-fixed-radius-live-20261128/xuzhou-{seed}-1-radius1.tar.gz"
        donor.require(hash_file(path) == source["checkpoint_archives"][str(seed)], "XuZhou archive differs")
        with tarfile.open(path) as capsule:
            artifacts = []
            for name in ("prefix", "resume", "completed"):
                receipt = json.loads(unpack_member(capsule, f"{name}.json"))
                pin = receipt["checkpoint"]["sha256"]
                checkpoint = torch.load(io.BytesIO(unpack_member(capsule, f"{name}.pt", pin)),
                                        map_location="cpu", weights_only=True)
                model = deepcopy(template)
                model.load_state_dict(checkpoint["model"], strict=True)
                model.eval().requires_grad_(False)
                artifacts.append((checkpoint["cursor"], pin, model))
        prefix, terminal, same = artifacts
        donor.require(prefix[0] < terminal[0] == same[0] == selected["step"] and
                      state_hash(terminal[2]) == state_hash(same[2]) == state_hash(template),
                      "XuZhou selected/terminal history must reproduce the frozen release")
        yield seed, [prefix, terminal]


def common_rows(a2, initial, fresh, centers):
    support = set(map(tuple, a2.indices().T.tolist()))
    old = initial["rows"]
    rows, rejected = {}, Counter()
    for key, entry in fresh["rows"].items():
        if key not in old:
            rejected["initial_slot_missing"] += 1
            continue
        i = int(key)
        j = old[key]["added"]["joint_remote"]
        a, b = entry["bin"]
        distance2 = float(np.sum((centers[i] - centers[j])**2))
        if not np.isfinite(distance2) or not a*a <= distance2 < b*b or (i, j) in support:
            rejected["initial_donor_outside_same_current_bin_or_original_neighbor"] += 1
            continue
        rows[key] = entry
    current = {**fresh, "rows": rows}
    static = {**current, "rows": {
        k: {**v, "added": {**v["added"], "joint_remote": old[k]["added"]["joint_remote"]}}
        for k, v in rows.items()
    }}
    for plan in (current, static):
        plan["plan_hash"] = digest({k: v for k, v in plan.items() if k != "plan_hash"})
    return current, static, dict(rejected)


@torch.no_grad()
def run(args):
    started = perf_counter()
    source_code = code_snapshot()
    require_frozen_code(source_code)
    commit = source_code["commit"]
    donor.require(commit == args.expected_commit, "Historical replay code differs")
    protocol = json.loads(args.protocol.read_text())
    slot = json.loads(Path(protocol["slot_contract"]).read_text())
    previous = json.loads(Path(slot["prior_role_contract"]).read_text())
    donor.require(not protocol["real"]["query"] and protocol["real"]["only_role"] == "devval",
                  "Only released development roles are permitted")
    if args.registration:
        donor.require(hash_file(args.registration) == args.registration_sha, "Historical registration digest differs")
        registered = json.loads(args.registration.read_text())
        donor.require(registered["commit"] == commit and
                      registered["protocol"] == hash_file(args.protocol), "Historical replay scope differs")
    else:
        registered = None
    args.out.mkdir(parents=True, exist_ok=False)
    hk = args.prior_honghu
    pin = "42c55f8de8ce1d96dc613d78d684b5cf62153679d58154ffd064372b93ec772a"
    donor.require(hash_file(hk) == pin, "HongHu prior unmatchable population differs")
    hk_rows = json.loads(hk.read_text())["cases"]
    donor.require(len(hk_rows) == 10 and all(not r["selection"]["rows"] for r in hk_rows.values()),
                  "The prior HongHu batch is not uniformly unmatchable")
    hk_receipt = dict(blocks=10, devval_rows=110, model_seeds=[64], matched_receivers=0,
        no_match=sum(sum(row["selection"]["failures"].values()) for row in hk_rows.values()), release_sha256=pin)
    sources = previous["sources"]
    paviaU = pavia(args.project, sources["paviaU"], slot["models"])
    xu = xuzhou(args.project, args.preflight, sources["xuzhou"], slot["models"])
    cohorts = ((paviaU, stages_pavia(args.project,paviaU,protocol["real"]["paviaU"],sources["paviaU"])),
               (xu, stages_xuzhou(args.project,xu,sources["xuzhou"])))
    cases, data_rows, effects, history = {}, [], [], []
    for scene, models in cohorts:
        name = scene.dataset
        for seed, phases in models:
            initial, past_graphs = {}, {}
            for step, checkpoint, model in phases:
                frozen = state_hash(model)
                for ordinal, row in enumerate(scene.rows, 1):
                    actual, row = from_bank(scene.bank, "devval", row["id"], VIEWS["full"], 1, commit)
                    layer = donor.capture(model, actual, commit, sources[name]["graph_scale"])
                    q, a2, _, _, _, xy = donor.graph_geometry(layer, actual.lattice.shape)
                    groups = [0] * len(xy)
                    t = perf_counter()
                    offer = seal(layer.a2, xy, regional_spectra(actual, layer), layer.regions.numpy(), groups, slot)
                    if ordinal not in initial:
                        initial[ordinal] = offer, layer.q.shape[1], actual.receipt["observation"]
                    origin, initial_nodes, same_window = initial[ordinal]
                    donor.require(initial_nodes == layer.q.shape[1] and
                                  same_window == actual.receipt["observation"],
                                  "Native block topology axis or observation changed across archived steps")
                    current, static, reasons = common_rows(layer.a2, origin, offer, xy)
                    key = f"{name}-{seed}-{step}-{ordinal}"
                    proof = dict(observation=actual.receipt["observation"], checkpoint=checkpoint, frozen=frozen,
                        q=tensor_hash(layer.q), live_descriptors=tensor_hash(layer.regions),
                        complete_refresh=offer, static=static, complete_matched=current, unmatched_static=reasons)
                    cases[key] = proof
                    search = perf_counter()-t
                    if registered is None:
                        continue
                    donor.require(registered["cases"].get(key) == proof, "Historical pre-label graph plan mismatch")
                    released = bind(actual, row, commit, "devval")
                    cells = np.array(released.cells, dtype=int, copy=True)
                    labels = np.asarray([lab for _, lab in released.points], dtype=int)
                    native = layer.logits[:, cells]
                    before = (q[cells] > 0).astype(int) @ a2.astype(int) > 0
                    for mode in (*MODES, STATIC):
                        selected, applied = (static, "joint_remote") if mode == STATIC else (current, mode)
                        graph = replay(layer.a2, selected, applied)
                        support = verify_support(layer.a2, graph, xy, groups, selected, applied)
                        logits, latency, error = audited_native(model, name, layer, graph)
                        donor.require(torch.equal(layer.logits[2], logits[2]), "History replay altered the CNN view")
                        reached = ~before & ((q[cells] > 0).astype(int) @ (graph.to_dense().numpy() > 0).astype(int) > 0)
                        rows, changes = metrics(name, seed, ordinal, mode, labels, native, logits[:, cells], reached.any(1))
                        data_rows.extend(dict(step=step, **row) for row in rows)
                        effects.extend(dict(step=step, **row) for row in changes)
                        added = set(map(tuple, support["added"]))
                        prior = past_graphs.get((ordinal, mode), set())
                        past_graphs[ordinal, mode] = added
                        history.append(dict(scene=name, seed=seed, step=step, block=ordinal, arm=mode,
                            nodes=layer.q.shape[1], matched=len(current["rows"]),
                            new_edges=len(added), novel=len(added-prior), withdrawn=len(prior-added), repeated=len(added&prior),
                            unreached_base_rows=sum(offer["failures"].values()), unmatched_static=sum(reasons.values()),
                            direct_reached=int(reached.any(1).sum()), edge_sha256=tensor_hash(graph),
                            independent_error=error, search_seconds=search if mode=="local" else 0, native_seconds=latency))
                donor.require(state_hash(model) == frozen, "Frozen historical model mutated")
    require_frozen_code(source_code)
    if registered is None:
        dump(args.out/"registration.json", dict(commit=commit, protocol=hash_file(args.protocol), cases=cases, honghu=hk_receipt))
    else:
        donor.require(set(cases)==set(registered["cases"]), "Frozen history was not completely replayed")
        table(args.out/"metrics.csv", data_rows)
        table(args.out/"transitions.csv", effects)
        table(args.out/"stages.csv", history)
    dump(args.out/"receipt.json", dict(cases=len(cases), arms=len(history), metrics=len(data_rows), honghu=hk_receipt,
        seconds=perf_counter()-started, real_updates=0, raw_gt_reads=0, query_reads=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "preflight", "protocol", "prior-honghu", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--registration", type=Path)
    p.add_argument("--registration-sha")
    p.add_argument("--expected-commit", required=True)
    torch.set_num_threads(1)
    run(p.parse_args())


if __name__ == "__main__":
    main()
