import json
from pathlib import Path

import pytest
import torch

from evaluation.wp06_coverage import geometric_order, materialize, row_sums
from scripts.run_wp06_controlled_matched_retraining import controlled_registration
from scripts.run_wp06_controlled_distance import assignment, synthetic_base
from transfer.wp06_fixed_stage2 import FixedStage2Run


PROTOCOL = Path(__file__).parents[1] / "docs/references/wp06-multilevel-protocol.json"


def test_round_robin_has_one_node_per_nonempty_stratum_in_first_round():
    points = [[x, y] for x in range(8) for y in range(8)]
    order, strata = geometric_order(points, 4, 67241)
    assert len(order) == len(set(order)) == 64
    assert len(set(strata[order[:16]])) == 16
    assert geometric_order(points, 4, 67241)[0] == order


def test_row_mass_same_support_self_weights_and_empty_identity():
    row = torch.tensor([0, 0, 0, 1, 2])
    col = torch.tensor([0, 1, 2, 1, 2])
    graph = torch.sparse_coo_tensor(torch.stack((row, col)), torch.tensor([.25, .6, .15, 1., 1.]),
                                   (3, 3)).coalesce()
    retained = materialize(graph, [1], "retained")
    fixed = materialize(graph, [1], "fixed_row_mass")
    assert torch.equal(fixed.indices(), retained.indices())
    assert torch.equal(fixed.to_dense().diagonal(), graph.to_dense().diagonal())
    assert row_sums(retained)[0] < row_sums(fixed)[0]
    torch.testing.assert_close(row_sums(fixed), row_sums(graph), rtol=2e-7, atol=1e-9)
    assert materialize(graph, [], "fixed_row_mass") is graph


def test_checkpoint_is_bound_to_the_registered_arm(tmp_path):
    contract = {**json.loads(PROTOCOL.read_text())["synthetic"], "steps": 1}
    first, graphs, registration, routes = controlled_registration(contract)
    assert routes["important"] == 0 and routes["low_weight"] == 1
    q, _ = assignment()
    train = synthetic_base(contract["train_stream"], 64, 1)
    arguments = (64, train, torch.zeros_like(train[0]), q, first)
    original = FixedStage2Run(*arguments, graphs["original"], registration, "original", contract)
    d = original.save(tmp_path / "partial.pt")
    foreign = FixedStage2Run(*arguments, graphs["important"], registration, "important", contract)
    with pytest.raises(ValueError, match="Foreign fixed-graph"):
        foreign.restore(tmp_path / "partial.pt", d)
    with pytest.raises(ValueError, match="digest differs"):
        original.restore(tmp_path / "partial.pt", "0" * 64)
