import json
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluation.wp08_remote_slots import replay, seal
from scripts.run_wp08_controlled_slots import fixture


PLAN = Path(__file__).parents[1] / "docs/references/wp08-remote-slots-protocol.json"


def test_controlled_slot_realizes_intended_new_path():
    _, graphs, _, reach, plan = fixture(json.loads(PLAN.read_text()))
    assert reach == {"local": 0, "random_remote": 0, "spectral_remote": 1, "joint_remote": 1}
    assert len({x._nnz() for x in graphs.values()}) == 1
    assert plan["rows"]["0"]["added"]["random_remote"] != plan["rows"]["0"]["added"]["spectral_remote"]
    for graph in graphs.values():
        assert torch.equal(graph.to_dense().diag(), graphs["local"].to_dense().diag())
        assert torch.equal(graph.to_dense().sum(1), graphs["local"].to_dense().sum(1))
    with pytest.raises(ValueError, match="plan or graph identity"):
        replay(graphs["spectral_remote"], plan, "random_remote")


def test_isolated_partition_cannot_offer_a_remote_candidate():
    dense = torch.eye(6)
    dense[0, 1] = .2
    graph = dense.to_sparse().coalesce()
    coords = np.array([[0, 0], [0, 4], [0, 12], [3, 12], [6, 12], [9, 12]])
    raw = json.loads(PLAN.read_text())
    mask = seal(graph, coords, np.eye(6), np.eye(6), [0, 0, 1, 1, 1, 1], raw, receivers=[0])
    assert not mask["rows"] and mask["failures"] == {"no_distance_matched_distinct_controls": 1}
    assert replay(graph, mask, "joint_remote") is graph
    with pytest.raises(ValueError, match="crosses"):
        seal(graph, coords, np.eye(6), np.eye(6), [0, 1, 1, 1, 1, 1], raw)
