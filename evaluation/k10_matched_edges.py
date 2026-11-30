"""Directed, degree-matched deletion on pre-normalized native graph support."""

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


def discover_motifs(graph, centers, contract, order=None):
    """Only enumerate weight-discriminated K2,2 motifs with equal binned distances."""
    graph = sparse_graph(graph)
    n = graph.shape[0]
    coordinates = np.asarray(centers, dtype=np.float64)
    require(coordinates.shape == (n, 2) and np.isfinite(coordinates).all(), "Invalid native graph coordinates")
    receiver_ids, sender_ids = graph.indices().numpy()
    receivers, senders = receiver_ids.tolist(), sender_ids.tolist()
    weights = dict(zip(zip(receivers, senders), graph.values().tolist(), strict=True))
    bins = np.square(contract["distance_bins_pixels"])
    squared = ((coordinates[receiver_ids] - coordinates[sender_ids]) ** 2).sum(1)
    distance_bins = dict(zip(weights, np.searchsorted(bins, squared, side="right").tolist(), strict=True))
    incoming = [[] for _ in range(n)]
    outgoing = [set() for _ in range(n)]
    for row, col in weights:
        if row != col:
            incoming[row].append(col)
            outgoing[col].add(row)
    limit = min(int((len(weights) - n) * contract["delete_fraction_cap"]) // 2, contract["motif_cap"])
    order = list(range(n)) if order is None else list(order)
    require(sorted(order) == list(range(n)), "Search order must visit every node once")
    rank = {node: i for i, node in enumerate(order)}
    used = set()
    motifs = []
    equal_mass = 0
    for first in order:
        if len(motifs) == limit:
            break
        if first in used:
            continue
        available = [col for col in incoming[first] if col not in used]
        for left, right in combinations(sorted(available, key=rank.get), 2):
            receivers_for_both = sorted((outgoing[left] & outgoing[right]) - used, key=rank.get)
            for second in receivers_for_both:
                if rank[second] <= rank[first]:
                    continue
                diagonal = [(first, left), (second, right)]
                alternate = [(first, right), (second, left)]
                if sorted(distance_bins[e] for e in diagonal) != sorted(distance_bins[e] for e in alternate):
                    continue
                a, b = (sum(weights[edge] for edge in pair) for pair in (diagonal, alternate))
                if a == b:
                    equal_mass += 1
                    continue
                motifs.append((diagonal, alternate) if a > b else (alternate, diagonal))
                used.update((first, second, left, right))
                break
            if first in used:
                break
    return motifs, {"distinct_weight_motifs": len(motifs), "equal_mass_rejections": equal_mass,
                   "motif_cap": limit, "incoming_off_diagonal_edges": len(weights) - n}


def plan_masks(graph, centers, contract):
    n = graph.shape[0]
    motifs, stats = discover_motifs(graph, centers, contract)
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
    return masks, dict(stats, status="matched" if len(masks) == len(ARMS) else "insufficient_disjoint_weighted_motifs")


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
