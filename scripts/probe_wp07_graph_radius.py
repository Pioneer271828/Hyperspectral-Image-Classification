"""Locate the first equal operation in the original WP07 two-radius graph paths."""
import argparse
from contextlib import ExitStack
from copy import copy
import json
from math import ceil, sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from measure_wp07_native_cost import PRODUCER, inventory, require, sources, write
from model.research_config import digest
from model.region_pixel_alignment import broadcast_regions
from research_runtime import hash_file, tensor_hash
from transfer import native_released_campaign as campaign
from transfer import native_scale_device as device
from transfer import p4_runtime_device as p4
from transfer.development_blocks import array_hash
from transfer.g3_training import state_hash
from transfer.native_scale_campaign import packet, read
from transfer.native_scale_observation import forward, head_hashes
from transfer.shared_gpu_lease import observed_cuda_device, physical_lease

SENSITIVE = {"metadata", "joint", "constant_joint"}


def support_expectation(grid, radius):
    h, w = grid
    return np.array([[max(abs(i//w-j//w), abs(i%w-j%w)) <= radius for j in range(h*w)]
                     for i in range(h*w)], dtype=bool)


def sparse_block(coupled, count, offset):
    ij = coupled.indices()
    in_rows = (ij[0] >= offset) & (ij[0] < offset + count)
    in_cols = (ij[1] >= offset) & (ij[1] < offset + count)
    require(torch.equal(in_rows, in_cols), "The two radius paths have cross-edges")
    return torch.sparse_coo_tensor(ij[:, in_rows] - offset, coupled.values()[in_rows],
                                   (count, count), is_coalesced=True)


def reach_counts(q, a, b):
    """Exact positive-path supports relative to graph feature inputs at the pixels."""
    qa = q.detach().to_dense().cpu().numpy() > 0
    patterns, multiplicity = np.unique(qa, axis=0, return_counts=True)
    routes = []
    for adj in (a, b):
        reach2 = (adj.astype(np.int64) @ adj) > 0
        pixel_route = (patterns.astype(np.int64) @ reach2 @ patterns.T) > 0
        routes.append((reach2, pixel_route))
    near, wide = routes
    require(not (near[0] & ~wide[0]).any() and not (near[1] & ~wide[1]).any(), "Wide reach lost narrow paths")
    return dict(extra_two_hop_region_pairs=int(np.count_nonzero(wide[0] & ~near[0])),
                extra_pixel_pairs=int(multiplicity @ (wide[1] & ~near[1]).astype(np.int64) @ multiplicity),
                near_two_hop_region_pairs=int(np.count_nonzero(near[0])),
                near_pixel_pairs=int(multiplicity @ near[1].astype(np.int64) @ multiplicity))


def capture_graph(model, actual, condition, execution, scale, positive):
    backbone = model.backbone
    builder = backbone.learnable_graph
    run_stages, one, two = backbone.forward_stages, backbone.graph_stage1, backbone.graph_stage2
    ledger, first, second = {}, [], []

    def capture_stage1(features, adjacency, dataset=None):
        value = one(features, adjacency, dataset)
        first.append((features, adjacency.coalesce(), value))
        return value

    def capture_stage2(features, adjacency, dataset=None):
        value = two(features, adjacency, dataset)
        second.append((features, adjacency.coalesce(), value))
        return value

    def stages(cnn, inputs, q, a, *args, **kwargs):
        ledger.update(inputs=inputs, q=q.coalesce(), a=a.coalesce())
        return run_stages(cnn, inputs, q, a, *args, **kwargs)

    if positive:
        standard_graph = builder._build_graph
        wider = copy(builder)
        wider._buffers = {**builder._buffers, "graph_offsets": builder._make_offsets(2).to(execution.device)}

        def radius_comparator(tokens, grid):
            ledger["wide"] = standard_graph.__func__(wider, tokens, grid)
            return standard_graph(tokens, grid)

    with ExitStack() as stack:
        for attr, replacement in (("forward_stages", stages), ("graph_stage1", capture_stage1),
                                  ("graph_stage2", capture_stage2)):
            stack.enter_context(patch.object(backbone, attr, replacement))
        if positive:
            stack.enter_context(patch.object(builder, "_build_graph", radius_comparator))
        output, trace = forward(model, actual, PRODUCER, "devval", condition=condition, execution=execution,
                                graph_scale=scale)

    inputs, q, a = (ledger[k] for k in ("inputs", "q", "a"))
    count = q.shape[1]
    require(len(first) == len(second) == 1, "Expected exactly two graph propagation calls")
    f, coupled, y1 = first[0]
    z, propagated_support, y2 = second[0]
    require(tensor_hash(coupled) == tensor_hash(propagated_support) and torch.equal(y1, z),
            "The second stage did not use the same per-radius support and first-stage output")
    if positive:
        b = ledger["wide"].coalesce()
        require(torch.equal(f, inputs) and tensor_hash(coupled) == tensor_hash(a),
                "The fixed-weight positive changed the original narrow path")
        extra1 = one(inputs, b, actual.dataset)
        extra2 = two(extra1, b, actual.dataset)
    else:
        n, b = (sparse_block(coupled, count, offset) for offset in (0, count))
        require(tensor_hash(n) == tensor_hash(a) and all(torch.equal(f[part:part+count], inputs) for part in (0, count)),
                "The original candidates do not share exact pooled tokens and narrow adjacency")
        y1, extra1 = y1.split(count)
        y2, extra2 = y2.split(count)
        require((a._nnz(), b._nnz()) == tuple(trace["range_nnz"]), "Reported graph sizes differ from used supports")
    require(q.shape[1] == trace["grid"][0] * trace["grid"][1] and tensor_hash(q) == trace["q"],
            "Stage assignment does not bind the native grid and frozen trace")
    return output, trace, (q, a, b, y1, extra1, y2, extra2)


def differences(actual, a, b, trace, activation, targets, model, positive, original_graph_head):
    q, stage1_a, stage1_b, stage2_a, stage2_b = activation
    pixels_a, pixels_b = (broadcast_regions(q, value) for value in (stage2_a, stage2_b))
    height, width = actual.receipt["grid_shape"]
    grid = tuple(trace["grid"])
    require(grid == (ceil(height/sqrt(100)), ceil(width/sqrt(100))), "Registered scale and native grid disagree")
    patterns = []
    for radius, adj in ((1, a), (2, b)):
        dense = adj.to_dense().cpu().numpy()
        expected = support_expectation(grid, radius)
        structural = np.zeros_like(expected)
        indices = adj.indices().cpu().numpy()
        structural[indices[0], indices[1]] = True
        require(np.array_equal(structural, expected) and (np.diag(dense) > 0).all()
                and np.allclose(dense.sum(axis=1), 1, rtol=1e-6), "Boundary, row mass or self-loop differs from oracle")
        patterns.append(dense > 0)
    p, r = patterns
    require(not (p & ~r).any(), "Positive edges are not nested")
    extra = int(np.count_nonzero(r & ~p))
    result = dict(height=height, width=width, grid=list(grid), regions=q.shape[1], narrow_edges=a._nnz(),
                  wide_edges=b._nnz(), extra_positive_edges=extra, all_pairs_radius1=bool(p.all()),
                  adjacency_exact=tensor_hash(a) == tensor_hash(b), stage1_exact=torch.equal(stage1_a, stage1_b),
                  stage2_exact=torch.equal(stage2_a, stage2_b), broadcast_exact=torch.equal(pixels_a, pixels_b),
                  stage1_max_abs=float((stage1_a-stage1_b).abs().max()),
                  stage2_max_abs=float((stage2_a-stage2_b).abs().max()),
                  broadcast_max_abs=float((pixels_a-pixels_b).abs().max()), **reach_counts(q, p, r))
    if not positive:
        require(result["adjacency_exact"] and result["stage1_exact"] and result["stage2_exact"]
                and result["broadcast_exact"] and extra == 0,
                "The repeat of the previously identical candidates diverged before or during propagation")
        return result
    # Compare the frozen graph head on the exact released points. No tuning or fitting.
    head = model.hgnn_heads[actual.dataset]
    probability = [head(value).softmax(dim=-1) for value in (pixels_a, pixels_b)]
    require(torch.equal(probability[0], original_graph_head), "Fixed narrow graph-head replay differed")
    predictions = [value.argmax(dim=1).cpu().numpy() for value in probability]
    classes = actual.classes
    panel = [[0, 0, 0, 0] for _ in range(classes)]
    for (_, label), cell in zip(targets.points, targets.cells, strict=True):
        row = panel[label-1]
        row[0] += 1
        row[1] += bool(predictions[0][cell] == label-1)
        row[2] += bool(predictions[1][cell] == label-1)
        row[3] += bool(predictions[0][cell] != predictions[1][cell])
    return {**result, "graph_head_class_counts": panel}


def replay(args, row, code, pins, case, release, execution):
    key = row["case"]
    guard, _ = campaign.authorized_case(args.root, case, release, code, intake=None)
    resume = read(pins[key, "resume"], args.root)
    spec = read(resume["registration"], args.root)
    saved = packet(resume["checkpoint"], args.root)
    audit = read(pins[key, "audit"], args.root)
    seed, factor, arm = (row[k] for k in ("seed", "factor", "variant"))
    positive = arm == "off"
    require((factor, seed) == (1, 64) if positive else arm in SENSITIVE, "Unplanned endpoint")
    require(saved["registration"] == digest(spec) and saved["cursor"] == saved["selected"]["step"] == row["step"]
            and spec["registered_graph_scale"] == 100 and execution.numeric == spec["numeric"],
            "Checkpoint or original arithmetic differs")
    require(guard.contract(spec["classes"], seed, arm, factor, PRODUCER, numeric=execution.numeric) == spec,
            "Original development registration differs")
    model = guard.model_factory(guard.baseline(seed), arm, spec["module_seed"]).eval()
    model.load_state_dict(saved["selected"]["state"], strict=True)
    require(state_hash(model) == row["state"], "Selected model state differs")
    model.to(execution.device)
    originals = {(item["tile"], item["band"]): item for item in audit["validation"]["rows"]}
    measured = []
    for ordinal, event in enumerate(spec["validation"]):
        original = originals[event["tile"], event["band"]]
        actual, labels, targets = guard.materialize("devval", event, PRODUCER)
        guard.validate_observation(spec, actual, labels, targets, event)
        condition = guard.selection_condition(actual, spec)
        require(actual.receipt["observation"] == original["observation"] and array_hash(labels) == original["labels"]
                and targets.summary() == original["released"] and digest(None if condition is None else condition.source_key)
                == digest(original["condition_key"]), "Frozen source view or original condition changed")
        out, trace, (q, a, b, *states) = capture_graph(model, actual, condition, execution, 100, positive)
        require(trace == original["graph"] and head_hashes(out, actual) == original["heads"],
                "Instrumented production output differs from the frozen original")
        measured.append(dict(ordinal=ordinal, band=event["band"],
                             released_points=len(targets.points),
                             **differences(actual, a, b, trace, (q, *states), targets, model, positive, out[1])))
    require(state_hash(model) == row["state"], "Frozen model changed during inspection")
    return {**{name: row[name] for name in ("case", "scene", "seed", "factor", "variant", "checkpoint", "state", "step")},
            "status": "verified", "plan_sha256": hash_file(args.out / "plan.json"), "views": measured,
            "kind": "positive_radius_swap" if positive else "original_two_radius"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "accuracy", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    require(args.out.resolve().is_relative_to(Path("/dev/shm")), "Keep intermediate records in temporary memory")
    code, pins, matrix, releases = sources(args)
    cases = {row["id"]: row for row in matrix["cases"]}
    if args.gpu is None:
        require(not (args.out / "plan.json").exists(), "Do not replace the frozen protocol")
        roster = [row for row in inventory(args, list(cases.values()), pins)
                  if row["variant"] in SENSITIVE or (row["seed"], row["factor"], row["variant"]) == (64, 1, "off")]
        for row in roster:
            row["views"] = len(read(pins[row["case"], "audit"], args.root)["validation"]["rows"])
        require(len(roster) == 38 and sum(row["views"] for row in roster) == 570, "Original blocks differ from proposed scope")
        write(args.out / "plan.json", dict(schema="wp07_graph_radius_mechanism_v1", cases=roster, forwards=570,
              train_updates=0, query_reads=0, source=PRODUCER, role="devval"))
        print("Frozen plan: 540 original two-radius block views and 30 original-size comparators", flush=True)
        return
    plan = json.loads((args.out / "plan.json").read_bytes())
    lane = [row for row in plan["cases"] if row["device"] == args.gpu]
    require(len(lane) == 19, "Each lane must contain the original 18 sensitive models and one comparator")
    folder = args.out / args.gpu
    folder.mkdir(exist_ok=True)
    with (physical_lease(args.gpu), device.arithmetic(p4.CUDA_FP64_WEIGHT, args.gpu,
                                                     enforce_resource_thresholds=False) as execution,
          torch.inference_mode()):
        observed_cuda_device(args.gpu)
        for index, row in enumerate(lane):
            dest = folder / f"{index:03d}.json"
            if dest.exists() and json.loads(dest.read_bytes())["status"] == "verified":
                continue
            key = row["case"]
            started = perf_counter()
            try:
                result = replay(args, row, code, pins, cases[key], releases[key], execution)
            except (ValueError, RuntimeError, OSError) as error:
                result = dict(case=key, status="failed", reason=str(error))
            result["wall_seconds"] = perf_counter() - started
            write(dest, result)
            print(f"{index+1}/19 {key} {result['status']} {result.get('reason', '')}", flush=True)


if __name__ == "__main__":
    main()
