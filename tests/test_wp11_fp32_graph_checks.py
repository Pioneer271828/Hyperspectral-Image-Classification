"""Verify identical native sparse states and fail-closed opt-in behavior."""
from unittest.mock import patch

import pytest
import torch

from inference import fp32_graph_checks as grouped
from inference.native_deployment import Runtime
from model.learnable_superpixel_graph import LearnableSuperpixelGraph


@torch.inference_mode()
def test_grouped_native_state_matches_reference_on_multiple_grids():
    torch.set_num_threads(1)
    builder = LearnableSuperpixelGraph(feature_dim=8).eval()
    for height, width, scale in ((7, 7, 50), (13, 11, 16), (28, 28, 100)):
        features = torch.rand(height, width, 8)
        reference = builder.build_graph(features, scale)
        result = grouped.build(builder, features, scale)
        for name in ("Q", "A0"):
            left, right = getattr(result, name), getattr(reference, name)
            assert torch.equal(left.indices(), right.indices())
            assert torch.equal(left.values(), right.values())
        assert torch.equal(reference.region_positions, result.region_positions)
        assert reference.diagnostics == result.diagnostics
        assert all(torch.equal(reference.regularizers[k], v) for k, v in result.regularizers.items())


@torch.inference_mode()
def test_nonfinite_grouped_graph_reaches_original_rejection():
    builder = LearnableSuperpixelGraph(feature_dim=8).eval()
    original = builder._build_graph

    def corrupted(*args):
        graph = original(*args)
        graph.values()[0] = float("nan")
        return graph

    with patch.object(builder, "_build_graph", side_effect=corrupted), pytest.raises(ValueError, match="nonnegative"):
        grouped.build(builder, torch.rand(7, 7, 8), 50)


def test_grouped_checks_require_native_cuda_and_record_backend_fallback():
    with pytest.raises(ValueError, match="native CUDA"):
        Runtime(device="cpu", full_loader=lambda: None, graph_checks="grouped")
    from collections import Counter

    runtime = Runtime.__new__(Runtime)
    runtime.graph_check_counts = Counter()
    with (patch.object(grouped, "applicable", return_value=True),
          patch.object(grouped, "build", side_effect=grouped.GroupedGraphUnavailable())):
        assert runtime._native_graph(None, lambda *a, **k: "reference", None, 50) == "reference"
    assert dict(runtime.graph_check_counts) == {"backend_fallback": 1}
