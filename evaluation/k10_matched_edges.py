"""Directed, degree-matched deletion on pre-normalized native graph support."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import torch


ARMS = ("original", "important", "low_weight", "matched_random")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sparse_graph(adjacency):
    graph = adjacency.coalesce() if adjacency.is_sparse else adjacency.to_sparse().coalesce()
    n, m = graph.shape
    rows, cols = graph.indices()
    require(n == m and n > 0 and graph.device.type == "cpu" and graph.dtype == torch.float32,
            "Expected the native square CPU FP32 graph")
    require(torch.isfinite(graph.values()).all() and (graph.values() > 0).all() and int((rows == cols).sum()) == n,
            "Positive coalesced graph edges and every self-loop are required")
    return graph


def distance_bin(centers, first, second, bins):
    return int(np.searchsorted(bins, np.linalg.norm(centers[first] - centers[second]), side="right"))


def plan_masks(graph, centers, contract):
    """Only enumerate weight-discriminated K2,2 motifs with equal binned distances."""
    graph = sparse_graph(graph)
    n = graph.shape[0]
    receivers, senders = graph.indices().tolist()
    weights = dict(zip(zip(receivers, senders), graph.values().tolist(), strict=True))
    candidates = defaultdict(list)
    bins = contract["distance_bins_pixels"]
    neighbors = [[] for _ in range(n)]
    for row, col in weights:
        if row != col:
            neighbors[row].append(col)
    # Group receiver pairs whose two diagonals have identical bin multisets.
    for row, neighbors_in_row in enumerate(neighbors):
        for left, right in combinations(neighbors_in_row, 2):
            a, b = (distance_bin(centers, row, col, bins) for col in (left, right))
            # For bins a,b in the first row and c,d in the second, {a,d}={b,c}.
            # This holds when both rows are internally constant, or have identical signatures.
            signature = () if a == b else (a, b)
            candidates[left, right, signature].append(row)
    limit = min(int((len(weights) - n) * contract["delete_fraction_cap"]) // 2, contract["motif_cap"])
    used = set()
    motifs = []
    equal_mass = 0
    for (left, right, _), rows in sorted(candidates.items()):
        if len(motifs) == limit:
            break
        if left in used or right in used:
            continue
        eligible = [row for row in rows if row not in used]
        for first, second in combinations(eligible, 2):
            diagonal = [(first, left), (second, right)]
            alternate = [(first, right), (second, left)]
            a, b = (sum(weights[edge] for edge in pair) for pair in (diagonal, alternate))
            if a == b:
                equal_mass += 1
                continue
            motifs.append((diagonal, alternate) if a > b else (alternate, diagonal))
            used.update((first, second, left, right))
            break
    masks = {"original": []}
    if len(motifs) >= contract["minimum_motifs"]:
        # Uniform on binary motif choices excluding the two homogeneous masks.
        rng = np.random.default_rng(contract["control_seed"])
        mix = rng.integers(0, 2, size=len(motifs))
        while np.all(mix == mix[0]):
            mix = rng.integers(0, 2, size=len(motifs))
        for arm, choices in (("important", [0] * len(motifs)), ("low_weight", [1] * len(motifs)),
                             ("matched_random", mix)):
            masks[arm] = sorted(row * n + col for motif, choice in zip(motifs, choices, strict=True)
                                for row, col in motif[choice])
    return masks, {"distinct_weight_motifs": len(motifs), "equal_mass_rejections": equal_mass,
                   "motif_cap": limit, "incoming_off_diagonal_edges": len(weights) - n,
                   "status": "matched" if len(masks) == len(ARMS) else "insufficient_disjoint_weighted_motifs"}


def cut_edges(graph, removed):
    if not removed:
        return graph
    n = graph.shape[0]
    rows, cols = graph.indices()
    ids = rows * n + cols
    remove = torch.isin(ids, torch.tensor(removed, dtype=ids.dtype))
    require(removed == sorted(set(removed)) and int(remove.sum()) == len(removed) and
            not torch.any(rows[remove] == cols[remove]), "Foreign mask or attempted self-loop removal")
    return torch.sparse_coo_tensor(graph.indices()[:, ~remove], graph.values()[~remove], graph.shape,
                                   is_coalesced=True)
