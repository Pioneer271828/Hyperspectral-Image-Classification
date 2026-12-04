"""Register and replay actual remote A2 edges on approved full-band development blocks."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import resource
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from evaluation import wp06_frozen_donor as donor
from evaluation.wp08_remote_slots import MODES, replay, require, timed_plan, verify_support
from model.research_config import digest
from research_runtime import code_snapshot, hash_file, require_frozen_code, tensor_hash
from scripts.run_wp06_frozen_donor import Scene, old_deletion, old_scales, pavia, xuzhou
from scripts import run_frozen_band_region as band_archive
from transfer.development_block_probe import VIEWS
from transfer.g3_training import state_hash
from transfer.native_released_points import bind
from transfer.native_released_preflight import open_bank
from transfer.native_scale_observation import from_bank


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


class ActualMultiply(TorchFunctionMode):
    def __init__(self):
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.sparse.mm:
            self.calls.append((*args, result))
        return result


def audited_native(model, scene, layer, graph):
    original = model.backbone.graph_stage2
    witness = ActualMultiply()
    started = perf_counter()
    def observe(*args, **kwargs):
        with witness:
            return original(*args, **kwargs)
    with patch.object(model.backbone, "graph_stage2", observe):
        logits = donor.render(model, scene, layer, layer.regions, graph)
    elapsed = perf_counter() - started
    require(len(witness.calls) == 1, "A2 did not traverse exactly one native sparse multiply")
    consumed, vectors, output = witness.calls[0]
    require(tensor_hash(consumed) == tensor_hash(graph), "Native A2 support differs from the registered arm")
    row, col = consumed.indices().numpy()
    source = vectors.numpy().astype(np.float64)
    expected = np.zeros_like(source)
    np.add.at(expected, row, consumed.values().double().numpy()[:, None] * source[col])
    np.testing.assert_allclose(output.numpy(), expected, rtol=2e-5, atol=4e-6)
    return logits, elapsed, float(np.max(np.abs(expected - output.numpy())))


def regional_spectra(actual, layer):
    values = actual.view.observation.spectral
    flat = np.asarray(values.reshape(-1, values.shape[-1]), dtype=np.float64)
    q = layer.q.to_dense().numpy().astype(np.float64)
    return q.T @ flat / np.maximum(q.sum(0), 1e-12)[:, None]


def metrics(scene, seed, unit, arm, labels, base, values, reachable):
    out, changes = [], []
    for name, old, logits in zip(donor.HEADS, base, values, strict=True):
        before, after = old.argmax(-1).numpy() + 1, logits.argmax(-1).numpy() + 1
        selected = np.arange(len(labels))
        relevant = logits.numpy()
        rr = relevant.copy()
        rr[selected, labels-1] = -np.inf
        oo = old.numpy().copy()
        oo[selected, labels-1] = -np.inf
        delta = relevant[selected, labels-1] - rr.max(1) - (old.numpy()[selected, labels-1] - oo.max(1))
        for scope, samples in (("released", selected), ("new_reach", selected[reachable])):
            for cls in range(logits.shape[1] + 1):
                ix = samples if cls == 0 else samples[labels[samples] == cls]
                first, second = before[ix], after[ix]
                y = labels[ix]
                pairs = Counter(zip(y.tolist(), first.tolist(), second.tolist(), strict=True))
                nbc = sum(v for (a, b, _), v in pairs.items() if a == b)
                nac = sum(v for (a, _, c), v in pairs.items() if a == c)
                require(nbc == int((first == y).sum()) and nac == int((second == y).sum()), "Paired integer mismatch")
                meta = dict(scene=scene, seed=seed, unit=unit, arm=arm, head=name, scope=scope, cls=cls)
                out.append(dict(meta, total=len(ix), before=nbc, after=nac, changed=int((first != second).sum()),
                                margin_sum=float(delta[ix].astype(np.float64).sum())))
                for (y_k, a, b), count in sorted(pairs.items()):
                    if a != b:
                        changes.append(dict(meta, truth=y_k, before=a, after=b, count=count))
    return out, changes


def table(path, rows):
    if rows:
        with path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def honghu(project, contract):
    runs = project / "runs"
    names = ("hh_scope", "hh_predictions", "hh_audit")
    pins = {k: band_archive.pin(runs / band_archive.PINS[k][0], band_archive.PINS[k][1]) for k in names}
    documents = {k: band_archive._read(v) for k, v in pins.items()}
    scope, predictions, audit = (documents[k] for k in names)
    require(audit["status"] == predictions["status"] == "passed" and
            audit["scope_sha256"] == predictions["scope_sha256"] == pins["hh_scope"]["sha256"] and
            audit["diagnostic_sha256"] == pins["hh_predictions"]["sha256"] and
            all(not x["raw_gt_loaded"] and not x["query_accessed"] for x in (scope, predictions, audit)),
            "HongHu selected endpoint violates the previously admitted scope")
    context = band_archive._honghu_context(scope)
    namespec = contract["supplemental_honghu"]["case"]
    model, seed, state, step, historical, checkpoint = band_archive._new_honghu(runs, documents, namespec, context)
    model.eval().requires_grad_(False)
    model.backbone.adapter.cache_attention = False
    model.backbone.adapter.clear_attention_cache()
    bank, _, _ = open_bank(runs, "whu-honghu")
    rows = tuple(r for r in bank.role_rows("devval") if r["samples"])
    _, reg, source_plan, geometry, old_scene, allowed = context
    case = next(r for r in scope["cases"] if r["case"]["id"] == namespec)
    released = band_archive.honghu.prior.released_roles(reg, source_plan, geometry, allowed, case["case"])["val"]
    _, _, population = band_archive.honghu.fixed_population(released, allowed, "val", old_scene["shape"][1], 5)
    require(population == case["populations"]["val"], "HongHu historical label source differs")
    expected_points = []
    for tile, local in released:
        top, _, left, _ = tile["box"]
        for y, x in zip(*np.nonzero(local), strict=True):
            expected_points.append(((top+int(y))*old_scene["shape"][1]+left+int(x), int(local[y, x])))
    require(sorted(expected_points) == sorted(tuple(p) for row in rows for p in row["samples"]),
            "HongHu released points differ from the historical window")
    old = {h: np.asarray(v) for h, v in historical["full"].items()}
    require(all(v.shape == (22, 22) and v.sum() == 110 for v in old.values()), "HongHu class axis changed")
    source = Scene("whu-honghu", bank, rows,
                   {seed: (model, dict(state=state, step=step, checkpoint=checkpoint))},
                   dict(authority=pins["hh_scope"]["sha256"], bank=bank.pin["sha256"]))
    return source, {("whu-honghu", seed): old}


@torch.no_grad()
def run(args):
    start = perf_counter()
    code = code_snapshot()
    require_frozen_code(code)
    commit = code["commit"]
    require(commit == args.expected_commit, "Use the exact registered remote-slot source")
    contract = read(args.protocol)
    previous = read(Path(contract["prior_role_contract"]))
    require(not contract["query"] and contract["role"] == "devval" and contract["view"] == "full" and
            contract["factor"] == 1 and contract["models"] == previous["seeds"], "Foreign frozen development scope")
    if args.action == "score":
        require(hash_file(args.registration) == args.registration_sha, "Frozen remote plan digest differs")
        expected = read(args.registration)
        require(expected["commit"] == commit and expected["protocol_sha256"] == hash_file(args.protocol),
                "Remote plan bind differs")
    else:
        expected = None
    sources = previous["sources"]
    original_confusions = {}
    if args.honghu:
        supplement, original_confusions = honghu(args.project, contract)
        selected = (supplement,)
        sources["whu-honghu"] = {"graph_scale": contract["supplemental_honghu"]["scale"]}
        histories = {}
    else:
        selected = (pavia(args.project, sources["paviaU"], contract["models"]),
                    xuzhou(args.project, args.preflight, sources["xuzhou"], contract["models"]))
        require([s.dataset for s in selected] == contract["scenes"], "Wrong released cohort")
        _, original_pavia = old_deletion(args.prior_deletion, sources["paviaU"])
        original_xuzhou = {(r["seed"], r["head"]): r["correct"]
                           for r in old_scales(args.prior_scale, sources["xuzhou"]) if r["arm"] == "radius1"}
        histories = {"paviaU": original_pavia, "xuzhou": original_xuzhou}
    records, graph_rows, metric_rows, changes = {}, [], [], []
    for spec in selected:
        scene = spec.dataset
        for seed, (model, identity) in spec.models.items():
            initial = state_hash(model)
            correctness = Counter()
            confusion = defaultdict(lambda: np.zeros((spec.bank.release.classes, spec.bank.release.classes), dtype=int))
            for number, row in enumerate(spec.rows, 1):
                actual, row = from_bank(spec.bank, "devval", row["id"], VIEWS["full"], 1, commit)
                layer = donor.capture(model, actual, commit, sources[scene]["graph_scale"])
                q, original_support, _, _, _, centers = donor.graph_geometry(layer, actual.lattice.shape)
                partitions = [0] * len(centers)
                spectra = regional_spectra(actual, layer)
                planned, search_seconds = timed_plan(layer.a2, centers, spectra, layer.regions.numpy(), partitions, contract)
                key = f"{scene}-{seed}-{number}"
                records[key] = dict(role=actual.receipt["role"], block=actual.receipt["namespace"],
                                    observation=actual.receipt["observation"], checkpoint=identity,
                                    descriptors=[tensor_hash(torch.from_numpy(spectra)), tensor_hash(layer.regions)],
                                    selection=planned)
                if expected is None:
                    continue
                require(expected["cases"].get(key) == records[key], "Selection differs from pre-scoring registration")
                points = bind(actual, row, commit, "devval")
                cells = np.array(points.cells, dtype=int, copy=True)
                labels = np.asarray([label for _, label in points.points], dtype=int)
                base = layer.logits[:, cells]
                correctness.update({h: int((b.argmax(-1).numpy()+1 == labels).sum())
                                    for h, b in zip(donor.HEADS, base, strict=True)})
                for head, logits in zip(donor.HEADS, base, strict=True):
                    np.add.at(confusion[head], (labels-1, logits.argmax(-1).numpy()), 1)
                initial_reachable = (q[cells] > 0).astype(int) @ original_support.astype(int) > 0
                for arm in MODES:
                    graph = replay(layer.a2, planned, arm)
                    witness = verify_support(layer.a2, graph, centers, partitions, planned, arm)
                    logits, latency, error = audited_native(model, scene, layer, graph)
                    require(torch.equal(layer.logits[2], logits[2]), "Frozen CNN changed")
                    if arm == "local" or not witness["added"]:
                        require(torch.equal(layer.logits, logits), "Zero-edge control changed original output")
                    updated = graph.to_dense().numpy() > 0
                    after_reachable = (q[cells] > 0).astype(int) @ updated.astype(int) > 0
                    reached = (~initial_reachable & after_reachable)
                    vals, moved = metrics(scene, seed, number, arm, labels, base, logits[:, cells], reached.any(1))
                    metric_rows.extend(vals)
                    changes.extend(moved)
                    zones = sorted((x["bin"] for x in planned["rows"].values()))
                    mass = sum(x["weight"] for x in planned["rows"].values()) if arm != "local" else 0
                    graph_rows.append(dict(scene=scene, seed=seed, unit=number, arm=arm,
                        nodes=int(graph.shape[0]), nonzero=witness["nonzero"], added=len(witness["added"]),
                        new_reachable_points=int(reached.any(1).sum()), new_point_source_pairs=int(reached.sum()),
                        geometry_matched_rows=len(planned["rows"]), unmatched_rows=sum(planned["failures"].values()),
                        spectral_joint_same=sum(x["added"]["spectral_remote"] == x["added"]["joint_remote"]
                                                for x in planned["rows"].values()),
                        normalized_mass_moved=mass, distance_bins=json.dumps(zones), edge_sha256=tensor_hash(graph),
                        independent_max_error=error, search_seconds=search_seconds if arm == "local" else 0,
                        native_replay_seconds=latency))
            require(state_hash(model) == initial, "Frozen model state changed")
            if expected is not None and args.honghu:
                require(all(np.array_equal(confusion[h], original_confusions[scene, seed][h]) for h in donor.HEADS),
                        "HongHu full-band confusion did not reproduce the historical window")
            if expected is not None and not args.honghu:
                require(all(correctness[h] == histories[scene][seed, h] for h in donor.HEADS),
                        "Original historical development counts differ")
    require_frozen_code(code)
    args.out.mkdir(parents=True, exist_ok=False)
    if expected is None:
        dump(args.out / "registration.json", dict(commit=commit, protocol_sha256=hash_file(args.protocol), cases=records))
    else:
        require(set(records) == set(expected["cases"]), "Released role manifest changed")
        table(args.out / "graph.csv", graph_rows)
        table(args.out / "metrics.csv", metric_rows)
        table(args.out / "transitions.csv", changes)
    dump(args.out / "receipt.json", dict(cases=len(records), output_graphs=len(graph_rows), prediction_rows=len(metric_rows),
         elapsed_seconds=perf_counter()-start, high_water_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         original_gt_reads=0, query_reads=0, backbone_updates=0, platform="CPU", cuda_allocated_bytes=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "score"))
    for key in ("project", "preflight", "prior-deletion", "prior-scale", "protocol", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--registration", type=Path)
    p.add_argument("--registration-sha")
    p.add_argument("--honghu", action="store_true")
    p.add_argument("--expected-commit", required=True)
    torch.set_num_threads(1)
    run(p.parse_args())


if __name__ == "__main__":
    main()
