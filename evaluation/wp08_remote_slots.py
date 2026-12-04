"""Matched, directed A2 slot replacement within a released observation."""

from collections import Counter
from time import perf_counter

import numpy as np
import torch

from evaluation.k10_matched_edges import require, sparse_graph
from model.research_config import digest
from research_runtime import tensor_hash


MODES = ("local", "random_remote", "spectral_remote", "joint_remote")


def normalized_rows(x):
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 2 and np.isfinite(x).all(), "Finite frozen regional descriptors required")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def seal(graph, centers, spectra, features, partitions, contract, *, receivers=None):
    """Use a single predeclared distance bin per receiver in every remote arm."""
    graph = sparse_graph(graph)
    n = graph.shape[0]
    xy = np.asarray(centers, dtype=np.float64)
    spec, hidden = normalized_rows(spectra), normalized_rows(features)
    require(xy.shape == (n, 2) and len(partitions) == len(spec) == len(hidden) == n,
            "Wrong regional coordinate, descriptor or partition axis")
    require(contract["k"] == 1, "This registration transfers exactly one edge slot")
    bins = contract["distance_bins"]
    require(len(bins) >= 2 and bins == sorted(set(bins)) and bins[0] > 0,
            "Bounded positive distance bins required")
    valid = np.isfinite(xy).all(1)
    group = np.asarray(partitions)
    ij = graph.indices().numpy()
    weights = graph.values().numpy()
    existing = [{int(c): float(v) for c, v in zip(ij[1, ij[0] == r], weights[ij[0] == r], strict=True)}
                for r in range(n)]
    require(all(group[r] == group[c] for r, cols in enumerate(existing) for c in cols),
            "Original support crosses an isolated partition")
    target_nodes = list(range(n)) if receivers is None else sorted(set(receivers))
    require(all(type(r) is int and 0 <= r < n for r in target_nodes), "Foreign receiver roster")
    rng = np.random.default_rng(contract["random_seed"])
    swaps, failures = {}, Counter()
    for row in target_nodes:
        local = [(v, c) for c, v in existing[row].items() if c != row]
        if not valid[row] or not local:
            failures["empty_geometry_or_local_slot"] += 1
            continue
        squared = np.sum((xy - xy[row]) ** 2, axis=1)
        eligible = valid & (group == group[row])
        eligible[list(existing[row])] = False
        selected_bin, candidates = None, None
        for lo, hi in zip(bins[:-1], bins[1:], strict=True):
            matches = np.flatnonzero(eligible & (squared >= lo * lo) & (squared < hi * hi))
            if len(matches) >= contract["minimum_candidates"]:
                selected_bin, candidates = (lo, hi), matches
                break
        if candidates is None:
            failures["no_distance_matched_distinct_controls"] += 1
            continue
        similarity = spec[candidates] @ spec[row]
        joint = similarity + hidden[candidates] @ hidden[row]
        spectral = int(candidates[np.argmax(similarity)])
        semantic = int(candidates[np.argmax(joint)])
        remaining = [int(c) for c in candidates if c not in (spectral, semantic)]
        require(remaining, "No random candidate distinct from scored choices")
        random = remaining[int(rng.integers(len(remaining)))]
        value, dropped = min(local)
        swaps[row] = dict(drop=dropped, weight=value, bin=list(selected_bin), candidates=len(candidates),
                          added=dict(random_remote=random, spectral_remote=spectral, joint_remote=semantic))
    record = dict(adjacency=tensor_hash(graph), coordinates=digest([[float(v) if np.isfinite(v) else None for v in row]
                for row in xy]), partition=digest(list(partitions)), mode_contract=digest(contract),
                  rows={str(k): v for k, v in swaps.items()}, failures=dict(failures), nodes=n)
    return dict(record, plan_hash=digest(record))


def replay(graph, sealed, mode):
    graph = sparse_graph(graph)
    require(mode in MODES and sealed["adjacency"] == tensor_hash(graph) and
            sealed["plan_hash"] == digest({k: v for k, v in sealed.items() if k != "plan_hash"}),
            "Remote support plan or graph identity differs")
    n = graph.shape[0]
    if mode == "local" or not sealed["rows"]:
        return graph
    rows, cols = graph.indices()
    ids = (rows * n + cols).tolist()
    values = dict(zip(ids, graph.values().tolist(), strict=True))
    for row, entry in sealed["rows"].items():
        r = int(row)
        old, new = r*n+entry["drop"], r*n+entry["added"][mode]
        require(r < n and new not in values and old in values and values[old] == entry["weight"] and
                entry["drop"] != r and entry["added"][mode] != r, "Foreign directed edge swap")
        values[new] = values.pop(old)
    ordered = sorted(values)
    keys = torch.tensor(ordered)
    ix = torch.stack((keys // n, keys % n))
    return torch.sparse_coo_tensor(ix, torch.tensor([values[k] for k in ordered], dtype=graph.dtype),
                                   graph.shape, is_coalesced=True)


def verify_support(original, expanded, centers, partitions, sealed, mode):
    """Independent integer oracle for direction, support, geometry and weight conservation."""
    def entries(graph):
        return dict(zip(zip(*graph.indices().tolist()), graph.values().tolist(), strict=True))
    first, second = entries(original), entries(expanded)
    removed, added = first.keys() - second.keys(), second.keys() - first.keys()
    require(len(first) == len(second) and Counter(i for i, _ in removed) == Counter(i for i, _ in added),
            "Remote arm changed receiver edge counts")
    require(all(first[edge] == second[edge] for edge in first.keys() & second.keys()),
            "A surviving local coefficient changed")
    if mode == "local":
        require(first == second, "Local arm is not the original graph")
    else:
        expected_rows = {int(k) for k in sealed["rows"]}
        require(len(added) == len(removed) == len(expected_rows), "Wrong membership cardinality")
        for row, sender in added:
            plan = sealed["rows"][str(row)]
            lo, hi = plan["bin"]
            distance2 = sum((float(a)-float(b))**2 for a, b in zip(centers[row], centers[sender], strict=True))
            require(row in expected_rows and sender != row and partitions[row] == partitions[sender]
                    and lo*lo <= distance2 < hi*hi and sender == plan["added"][mode]
                    and first[row, plan["drop"]] == second[row, sender], "Invalid remote slot or message mass")
    return {"added": sorted(added), "removed": sorted(removed), "nonzero": len(second)}


def timed_plan(graph, centers, spectra, features, partitions, contract):
    start = perf_counter()
    value = seal(graph, centers, spectra, features, partitions, contract)
    return value, perf_counter() - start
