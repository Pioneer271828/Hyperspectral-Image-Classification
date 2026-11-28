"""Check the released PaviaU native graph population without fitting a model."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from evaluation import matched_edge_controls as engine
from evaluation.graph_edge_intervention import delete_support
from evaluation.matched_edge_review import coordinates
from model.research_config import digest
from research_runtime import code_snapshot, require_frozen_code, tensor_hash
from transfer import native_released_real as real
from transfer.container_runtime import training_container_kind
from transfer.g3_training import state_hash
from transfer.native_scale_campaign import read
from transfer.native_scale_observation import forward


PREFLIGHT = "61a5264dc021979803cda0d7bd279d9644f8a50505f256aeded876ab39a7b77d"
HISTORICAL = "15c8aa397239f93b1510c806ebf5acbcbf01624f27cc0e76649e0b5b535ba7ad"
SEEDS = (64, 512, 2048)
FACTORS = (1, 2, 4)
CONTROLS = ("low_weight", *(f"random:{seed}" for seed in SEEDS))
VIEWS = ("full", "even_retained_positions")


def require(value, message):
    if not value:
        raise ValueError(message)


def historical_controls(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == HISTORICAL, "Wrong frozen validation evidence")
    cases = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(raw.decode())):
        cases[int(row["seed"]), row["unit"]][row["arm"]] = {
            key: row[key] for key in ("status", "solver", "reason", "sender_l1", "distance_exact_l1")
        }
    require(len(cases) == 51 and all(set(arms) == {"none", "important", *CONTROLS}
                                   for arms in cases.values()), "Incomplete historical denominator")
    rows = [dict(seed=seed, unit=unit, controls={arm: arms[arm] for arm in CONTROLS},
                 strict=all(arms[arm]["status"] == "strict" for arm in CONTROLS))
            for (seed, unit), arms in sorted(cases.items())]
    require(sum(row["strict"] for row in rows) == 25, "Historical mismatch denominator changed")
    return rows


def distance_key(edge, grid, shape):
    """Numerator of squared distance with denominator (grid rows * grid columns)^2."""
    gh, gw = grid
    height, width = shape
    row, col = divmod(edge, gh * gw)
    ar, ac = divmod(row, gw)
    br, bc = divmod(col, gw)
    return ((ar - br) * height * gw) ** 2 + ((ac - bc) * width * gh) ** 2


def geometry(mask, grid, shape):
    n = grid[0] * grid[1]
    recv = Counter(edge // n for edge in mask)
    send = Counter(edge % n for edge in mask)
    return (len(mask), tuple(recv[i] for i in range(n)), tuple(send[i] for i in range(n)),
            tuple(sorted(Counter(distance_key(edge, grid, shape) for edge in mask).items())))


def independently_check_masks(support, important, alternatives, grid, shape):
    """Recompute the certificate from directed integers and an exact grid metric."""
    n = grid[0] * grid[1]
    loops = {i * (n + 1) for i in range(n)}
    require(set(support) >= loops, "Original stage-two graph lacks a self loop")
    want = geometry(important, grid, shape)
    for name, mask in {"important": important, **alternatives}.items():
        require(mask == sorted(set(mask)) and set(mask) <= set(support)
                and not loops.intersection(mask), "Invalid or self-loop deletion")
        require(geometry(mask, grid, shape) == want, f"Inexact directed geometry: {name}")
        require(name == "important" or mask != important, "Control repeats the important mask")
    return dict(deleted=want[0], receive=list(want[1]), send=list(want[2]),
                squared_distance_numerator=dict(want[3]), squared_distance_denominator=n*n,
                original_self_loops=n)


@lru_cache(maxsize=4096)
def independent_feasibility(support, important, grid, shape):
    """Search for a distinct mask, stopping with an explicit unresolved state at the bound."""
    n = grid[0] * grid[1]
    rows = {edge // n: edge for edge in important}
    target = geometry(important, grid, shape)
    distance_axis = {value: i for i, (value, _) in enumerate(target[3])}
    candidates = {}
    for row, anchor in rows.items():
        candidates[row] = [(edge % n, distance_axis[distance_key(edge, grid, shape)], edge != anchor)
                           for edge in support if edge // n == row and edge % n != row
                           and target[2][edge % n] and distance_key(edge, grid, shape) in distance_axis]
    order = sorted(rows, key=lambda row: (len(candidates[row]), row))
    visits = 0

    @lru_cache(maxsize=None)
    def search(i, sends, lengths, changed):
        nonlocal visits
        visits += 1
        if visits > 25000:
            raise TimeoutError
        if i == len(order):
            return changed
        for sender, distance, other in candidates[order[i]]:
            if sends[sender] and lengths[distance]:
                remaining_sends = sends[:sender] + (sends[sender] - 1,) + sends[sender + 1:]
                remaining_lengths = lengths[:distance] + (lengths[distance] - 1,) + lengths[distance + 1:]
                if search(i + 1, remaining_sends, remaining_lengths, changed or other):
                    return True
        return False

    try:
        result = "distinct_exists" if search(0, target[2], tuple(v for _, v in target[3]), False) else "infeasible"
    except TimeoutError:
        result = "search_limit"
    finally:
        search.cache_clear()
    return result, visits


def match(graph, grid, shape):
    require(graph.layout == torch.sparse_coo and graph.is_coalesced(), "Expected original sparse stage two")
    n = grid[0] * grid[1]
    require(tuple(graph.shape) == (n, n), "Stage two does not use the registered seed grid")
    ix = graph.indices().tolist()
    support = [row*n + col for row, col in zip(*ix, strict=True)]
    classes = sorted({distance_key(edge, grid, shape) for edge in support} - {0})
    lengths = [np.sqrt(value).item() / n for value in classes]
    bins = [(a+b)/2 for a, b in zip(lengths, lengths[1:])] or [lengths[0]*1.5 if lengths else 1.]
    xy = coordinates(dict(grid_shape=grid, shape=shape, node_order="row_major_seed_grid_v1",
                          node_position="grid_seed_centers"))
    solve = engine.milp

    def without_presolve(cost, *, options, **kwargs):
        return solve(cost, options={**options, "presolve": False}, **kwargs)

    with patch.object(engine, "milp", side_effect=without_presolve):
        result = engine.freeze(graph, xy, per_row=1, distance_bins=bins, seeds=SEEDS, time_limit=5.0)
    engine.verify(result, graph, xy, expected_hash=result["plan_hash"])
    important = result["baseline"]["removed"]
    alternatives = {name: value["removed"] for name, value in result["controls"].items()
                    if value["status"] == "optimal"}
    certificate = independently_check_masks(support, important, alternatives, grid, shape)
    exists, visits = independent_feasibility(tuple(support), tuple(important), grid, shape)
    require(exists != "infeasible" or not alternatives, "Independent search contradicts a solver mask")
    require(exists != "distinct_exists" or not any(value["status"] == "no_distinct_control"
                                                   for value in result["controls"].values()),
            "Independent search contradicts infeasibility")
    masks = {"none": [], "important": important, **alternatives}
    outcomes = {}
    for name, mask in masks.items():
        start = perf_counter()
        candidate = delete_support(graph, mask)
        r, c = candidate.indices()
        keep = set((r*n+c).tolist())
        require(keep == set(support) - set(mask) and int((r == c).sum()) == n,
                "Actual stage-two support or self-loop inventory differs")
        outcomes[name] = dict(mask_sha256=digest(mask), after_sha256=tensor_hash(candidate),
                              nnz=candidate._nnz(), prune_seconds=perf_counter()-start)
    return dict(weights_sha256=tensor_hash(graph.values()), support=support,
                deletion_masks=masks, certificate=certificate, outcomes=outcomes,
                controls={name: {k: v for k, v in value.items() if k in ("status", "reason", "solver_status")}
                          for name, value in result["controls"].items()},
                independent_feasibility=exists, search_states=visits,
                solver_seconds=result["elapsed_seconds"])


def capture(model, actual, commit, role, scale):
    backbone = model.backbone
    stage_two = backbone.graph_stage2
    graphs = []

    def stage(regions, adjacency, dataset_name=None):
        graphs.append(adjacency.detach().coalesce())
        return stage_two(regions, adjacency, dataset_name)

    with torch.inference_mode(), patch.object(backbone, "graph_stage2", side_effect=stage):
        timings = {}
        _, trace = forward(model, actual, commit, role, timed=timings, graph_scale=scale)
    require(len(graphs) == 1, "Expected one native stage-two support")
    return graphs[0], trace["q"], timings


def run(args):
    started = perf_counter()
    code = code_snapshot()
    require_frozen_code(code)
    commit = code["commit"]
    require(commit == args.expected_commit, "Unexpected graph audit version")
    root = args.runs.resolve(strict=True)
    out = args.out.resolve()
    require(training_container_kind() == "lxc" and out.is_relative_to(Path("/dev/shm"))
            and not out.exists() and not torch.cuda.is_available(), "Clean CPU LXC memory output required")
    preflight = {"path": str(root / "wp02-paviau-final-nov18/preflight/paviaU.json"), "sha256": PREFLIGHT}

    def reject_forbidden(event, values):
        if event == "open" and isinstance(values[0], (str, bytes)):
            path = Path(values[0].decode() if isinstance(values[0], bytes) else values[0]).resolve()
            lower = path.name.lower()
            require(not path.is_relative_to(root.parent / "datasets") and not lower.startswith(("query", "confirm"))
                    and not lower.endswith(("_gt.mat", "_gt.npy")), "Forbidden raw ground truth or sealed role")

    sys.addaudithook(reject_forbidden)
    receipt = read(preflight, root)
    history = historical_controls(args.historical)
    out.mkdir()
    contexts = []
    unique = {}
    timings = []
    case_receipts = []
    with (patch.object(torch.optim.Optimizer, "__init__", side_effect=AssertionError("Optimizer forbidden")),
          (out / "contexts.jsonl").open("x") as context_file,
          (out / "graphs.jsonl").open("x") as graph_file):
        for seed in SEEDS:
            for factor in FACTORS:
                case_id = f"paviaU/{seed}/{factor}/off"
                case = real.registered_case(receipt, case_id, engineering=False)
                guard = real.ReleasedBankValidation(root, receipt, case)
                baseline = guard.baseline(seed)
                model = guard.model_factory(baseline, "off", seed + 7321)
                model_id = state_hash(model)
                events = case["schedule"]
                schedule = {(event["tile"], event["band"]): i for i, event in enumerate(events, 1)}
                validation = {(event["tile"], event["band"]): i
                              for i, event in enumerate(guard.validation_events(factor), 1)}
                require(len(schedule) == len(events) == case["planned_updates"] == 60 and len(validation) == 82
                        and case["events"] == [0, 30, 60], "Original schedule identity differs")
                case_receipts.append(dict(seed=seed, factor=factor, arm="off", model=model_id,
                                          baseline=state_hash(baseline), schedule_sha256=digest(events),
                                          validation_sha256=digest(guard.validation_events(factor)), events=case["events"]))
                for role in ("devtrain", "devval"):
                    bank_rows = guard._bank.role_rows(role)
                    ordering = schedule if role == "devtrain" else validation
                    require(set(ordering) == {(r["id"], view) for r in bank_rows for view in VIEWS
                                              if role == "devval" or r["samples"]}, "Exposure roster differs")
                    for index, row in enumerate(bank_rows, 1):
                        for view in VIEWS:
                            event = dict(tile=row["id"], band=view, factor=factor, profile=None, condition="missing")
                            actual, labels, targets = guard.materialize(role, event, commit)
                            guard.validate_observation(None, actual, labels, targets, event)
                            graph, q_hash, clock = capture(model, actual, commit, role, guard.graph_scale)
                            ghash = tensor_hash(graph)
                            nodes = graph.shape[0]
                            height, width = actual.view.observation.shape[:2]
                            grid = tuple(actual.receipt["grid_shape"])
                            # The observation grid is a pixel lattice. The graph grid comes from
                            # the original graph builder on that lattice.
                            graph_grid = model.backbone.learnable_graph._grid_shape(height, width, guard.graph_scale)
                            graph_grid = tuple(graph_grid)
                            shape = (height, width)
                            key = digest((ghash, graph_grid, shape))
                            if key not in unique:
                                before = perf_counter()
                                try:
                                    result = match(graph, graph_grid, shape)
                                except (ValueError, RuntimeError) as exc:
                                    result = dict(verification_error=str(exc))
                                result.update(key=key, graph_sha256=ghash, grid=graph_grid,
                                              shape=shape, nodes=nodes, nnz=graph._nnz(),
                                              matching_seconds=perf_counter()-before)
                                graph_file.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
                                unique[key] = result
                            context = dict(case=case_id, seed=seed, factor=factor, role=role, slot=index, view=view,
                                           exposure_index=ordering.get((row["id"], view)), points=len(row["samples"]),
                                           observation_sha256=actual.receipt["observation"], q_sha256=q_hash,
                                           input_grid=grid, key=key)
                            context_file.write(json.dumps(context, sort_keys=True) + "\n")
                            contexts.append(context)
                            timings.append(clock)
                require(state_hash(model) == model_id, "Graph audit changed the frozen starting state")
    require(len(contexts) == 3024, "Bank denominator differs")
    publish(out, code, receipt, history, contexts, unique, timings, case_receipts, started)


def publish(out, code, receipt, history, contexts, unique, timings, cases, started):
    groups = defaultdict(Counter)
    public = []
    for row in contexts:
        graph = unique[row["key"]]
        status = {name: graph.get("controls", {}).get(name, {}).get("status", "verification_error")
                  for name in CONTROLS}
        strict = all(status[name] == "optimal" for name in CONTROLS)
        budget_strict = status["low_weight"] == status["random:64"] == "optimal"
        arms = graph.get("outcomes", {})
        distinct = budget_strict and len({arms[name]["mask_sha256"]
                                         for name in ("important", "low_weight", "random:64")}) == 3
        group = groups[row["case"], row["role"], row["exposure_index"] is not None]
        group["total"] += 1
        group["matched_all"] += int(strict)
        group["matched_main"] += int(budget_strict)
        group["distinct_main"] += int(distinct)
        group[graph.get("independent_feasibility", "verification_error")] += 1
        for name, outcome in status.items():
            group[f"{name}/{outcome}"] += 1
        public.append({**row, "original_nnz": graph["nnz"], "nodes": graph["nodes"],
                       "graph_sha256": graph["graph_sha256"], "controls": status,
                       "all_random_matched": strict, "four_arms_available": budget_strict,
                       "four_distinct": distinct, "feasibility": graph.get("independent_feasibility"),
                       "verification_error": graph.get("verification_error"),
                       "reasons": {arm: v.get("reason") for arm, v in graph.get("controls", {}).items()},
                       "arms": {arm: {k: v for k, v in data.items() if k != "prune_seconds"}
                                for arm, data in arms.items()}})
    planned = [row for row in public if row["exposure_index"] is not None]
    result = dict(commit=code["commit"], source_hash=code["source_hash"], preflight_sha256=PREFLIGHT,
                  historical_csv_sha256=HISTORICAL, bank={k:v for k,v in receipt["bank"].items() if k != "root"},
                  denominator=len(public), planned_exposures=len(planned), unique_graphs=len(unique), cases=cases,
                  full_schedule_supported=all(row["four_arms_available"] for row in planned),
                  history_51_total=len(history), history_26_unmatched=sum(not row["strict"] for row in history),
                  groups=[dict(case=case, role=role, planned=plan, **count)
                          for (case, role, plan), count in sorted(groups.items())],
                  numeric_cost=dict(single_thread_forward_seconds=sum(t["forward_seconds"] for t in timings),
                                    native_graph_seconds=sum(t.get("graph_seconds", 0) for t in timings),
                                    match_seconds=sum(g["matching_seconds"] for g in unique.values()),
                                    solver_seconds=sum(g.get("solver_seconds", 0) for g in unique.values()),
                                    prune_seconds=sum(a["prune_seconds"] for g in unique.values()
                                                      for a in g.get("outcomes", {}).values()),
                                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                    audit_seconds=perf_counter()-started),
                  theoretical_budget=dict(four_arms=4, training_steps=4*60*len(cases),
                                          devval_forwards=4*3*82*len(cases),
                                          independent_full_and_split_training_steps=2*4*60*len(cases)),
                  optimizer_updates=0, query_reads=0, raw_gt_reads=0, authorized_to_train=False)
    def write(name, data):
        (out / name).write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    write("manifest.json", result)
    write("population.json", public)
    write("historical-51.json", history)
    print(json.dumps({k:v for k,v in result.items() if k not in ("groups", "cases")}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
