import numpy as np
import pytest
import torch

from evaluation.k10_matched_edges import ARMS, cut_edges, plan_masks, sparse_graph


def graph_and_centers():
    pairs = {(i, i): 1.0 for i in range(12)}
    for base in (0, 4, 8):
        pairs.update({(base, base + 2): 0.8, (base, base + 3): 0.2,
                      (base + 1, base + 2): 0.3, (base + 1, base + 3): 0.9})
    edges, weights = zip(*sorted(pairs.items()), strict=True)
    graph = torch.sparse_coo_tensor(torch.tensor(edges).T, torch.tensor(weights), (12, 12)).coalesce()
    return graph, np.column_stack((np.zeros(12), np.arange(12)))


def contract():
    return {"distance_bins_pixels": [8, 16], "delete_fraction_cap": 0.9, "motif_cap": 3,
            "minimum_motifs": 2, "control_seed": 67242}


def test_three_distinct_controls_preserve_directed_degree_and_retained_weights():
    graph, centers = graph_and_centers()
    masks, receipt = plan_masks(graph, centers, contract())
    assert tuple(masks) == ARMS and receipt["status"] == "matched"
    assert plan_masks(graph, centers, contract())[0] == masks
    assert cut_edges(graph, []) is graph
    original = graph.to_dense()
    pair = None
    weights = []
    for arm in ARMS[1:]:
        after = cut_edges(graph, masks[arm]).to_dense()
        assert torch.equal(after.diagonal(), original.diagonal())
        assert torch.equal(after[after != 0], original[after != 0])
        current = ((after != 0).sum(0).tolist(), (after != 0).sum(1).tolist())
        pair = current if pair is None else pair
        assert current == pair
        weights.append(float((original - after).sum()))
    assert weights[0] > weights[2] > weights[1]


def test_missing_motif_and_foreign_masks_stop_without_deletion():
    graph, centers = graph_and_centers()
    masks, outcome = plan_masks(graph, centers, {**contract(), "motif_cap": 1})
    assert masks == {"original": []}
    assert outcome["status"] == "insufficient_disjoint_weighted_motifs"
    with pytest.raises(ValueError, match="Foreign mask"):
        cut_edges(graph, [0])
    with pytest.raises(ValueError, match="Foreign mask"):
        cut_edges(graph, [1])
    with pytest.raises(ValueError, match="self-loop"):
        sparse_graph(torch.zeros(12, 12))
