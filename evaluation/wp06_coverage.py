"""Label-free spatial ordering, nested fixed masks and row-mass controls."""

from math import ceil

import numpy as np
import torch

if __package__:
    from .k10_matched_edges import cut_edges, discover_motifs, require
else:
    from k10_matched_edges import cut_edges, discover_motifs, require


def geometric_order(centers, divisions, seed):
    xy = np.asarray(centers, dtype=np.float64)
    fractions = (xy - xy.min(0)) / np.maximum(xy.max(0) - xy.min(0), 1)
    groups = np.minimum((fractions * divisions).astype(int), divisions - 1)
    strata = groups[:, 0] * divisions + groups[:, 1]
    rng = np.random.default_rng(seed)
    pools = [iter(rng.permutation(np.flatnonzero(strata == i)).tolist())
             for i in rng.permutation(divisions * divisions)]
    output = []
    while pools:
        active = []
        for pool in pools:
            node = next(pool, None)
            if node is not None:
                output.append(node)
                active.append(pool)
        pools = active
    return output, strata


def masks_at_depth(motifs, n, seeds):
    positive = np.zeros(len(motifs), dtype=int)
    negative = np.ones(len(motifs), dtype=int)
    choices = {"important": positive, "low_weight": negative}
    checked = {tuple(positive), tuple(negative)}
    require(len(motifs) >= (len(seeds) + 1).bit_length(), "Insufficient motifs for distinct random repeats")
    for seed in seeds:
        rng = np.random.default_rng(seed)
        draw = rng.integers(0, 2, len(motifs))
        while tuple(draw) in checked:
            draw = rng.integers(0, 2, len(motifs))
        checked.add(tuple(draw))
        choices[f"random_{seed}"] = draw
    return {arm: sorted(r*n+c for motif, choice in zip(motifs, pattern, strict=True) for r, c in motif[choice])
            for arm, pattern in choices.items()}


def coverage_design(graph, centers, plan):
    n = graph.shape[0]
    depth = {str(fraction): ceil(fraction * n / 2) for fraction in plan["node_coverage"]}
    order, strata = geometric_order(centers, plan["strata_axis"], plan["traversal_seed"])
    config = dict(plan, motif_cap=max(depth.values()))
    motifs, stats = discover_motifs(graph, centers, config, order=order)
    minimum = (len(plan["random_seeds"]) + 1).bit_length()
    series = {level: masks_at_depth(motifs[:count], n, plan["random_seeds"])
              for level, count in depth.items() if minimum <= count <= len(motifs)}
    return series, strata, dict(stats, planned_motifs=depth,
                                unavailable=[level for level in depth if level not in series])


def row_sums(graph, *, off_diagonal=False):
    row, col = graph.indices()
    keep = row != col if off_diagonal else torch.ones_like(row, dtype=torch.bool)
    return torch.zeros(graph.shape[0], dtype=torch.float64).index_add_(
        0, row[keep], graph.values()[keep].double())


def materialize(graph, mask, normalization):
    require(normalization in ("retained", "fixed_row_mass"), "Unknown row normalization")
    pruned = cut_edges(graph, mask)
    if not mask or normalization == "retained":
        return pruned
    row, col = pruned.indices()
    n = graph.shape[0]
    selected = sorted({edge // n for edge in mask})
    ratio = torch.ones(n, dtype=torch.float64)
    before, after = (row_sums(x, off_diagonal=True) for x in (graph, pruned))
    require(torch.all(after[selected] > 0), "A fixed row has no surviving off-diagonal message")
    ratio[selected] = before[selected] / after[selected]
    values = pruned.values() * torch.where(row == col, 1., ratio[row]).to(pruned.dtype)
    adjusted = torch.sparse_coo_tensor(pruned.indices(), values, pruned.shape, is_coalesced=True)
    torch.testing.assert_close(row_sums(adjusted), row_sums(graph), rtol=2e-7, atol=1e-9)
    return adjusted
