"""Coalesce the native graph's scalar checks for an opt-in FP32 CUDA deployment."""
import torch

from model.graph_state import GraphState
from model.learnable_superpixel_graph import LearnableSuperpixelGraph


class GroupedGraphUnavailable(RuntimeError):
    """The optional graph diagnostics cannot be completed by this backend."""


def applicable(builder, features, assignment_mode, adjacency_mode, graph_state):
    return (type(builder) is LearnableSuperpixelGraph and features.is_cuda and features.dtype == torch.float32
            and features.ndim == 3 and features.shape[-1] == builder.feature_dim and min(features.shape[:2]) > 0
            and assignment_mode == adjacency_mode == "learned" and graph_state is None)


def check_matrix(matrix):
    if matrix.layout != torch.sparse_coo or not matrix.is_coalesced():
        raise ValueError("Native graph must be coalesced sparse COO")
    rows, columns = matrix.indices()
    values = matrix.values()
    bounded = (rows >= 0) & (rows < matrix.shape[0]) & (columns >= 0) & (columns < matrix.shape[1])
    safe_rows = rows.clamp(0, matrix.shape[0]-1)
    sums = values.new_zeros(matrix.shape[0]).scatter_add_(0, safe_rows, values)
    valid = (bounded.all() & torch.isfinite(values).all() & (values >= 0).all()
             & torch.isclose(sums, torch.ones_like(sums), atol=1e-5, rtol=0).all())
    return valid, sums, safe_rows, columns.clamp(0, matrix.shape[1]-1), values


def build(builder, features, scale):
    """Build the original Q/A and read the validation/diagnostic scalars once."""
    Q, tokens, auxiliary = builder._build_assignment(features, scale)
    gh, gw = grid = auxiliary["grid_shape"]
    A0 = builder._build_graph(tokens, grid)
    regularizers = {name: loss for name, loss in auxiliary.items() if name.endswith("_loss")}
    ids = torch.arange(gh*gw, device=features.device)
    positions = torch.stack(((ids // gw + .5) / gh, (ids % gw + .5) / gw), dim=1).to(features.dtype)
    if (Q.shape != (features.shape[0]*features.shape[1], gh*gw) or A0.shape != (gh*gw, gh*gw)
            or any(t.dtype != features.dtype or t.device != features.device for t in (Q, A0, positions))
            or any(not torch.is_tensor(t) or t.ndim != 0 or t.device != features.device
                   for t in regularizers.values())):
        raise ValueError("Native graph dimensions or scalar regularizers differ")
    try:
        q_valid, q_sum, q_rows, q_cols, q_values = check_matrix(Q)
        a_valid, a_sum, a_rows, _, _ = check_matrix(A0)
        positions_valid = torch.isfinite(positions).all() & (positions >= 0).all() & (positions <= 1).all()
        valid = q_valid & a_valid & positions_valid & torch.stack(
            [torch.isfinite(t) for t in regularizers.values()]).all()
        mass = q_values.new_zeros(gh*gw).scatter_add_(0, q_cols, q_values)
        stats = torch.stack([valid,
            torch.bincount(q_rows, minlength=Q.shape[0]).max(),
            torch.bincount(a_rows, minlength=A0.shape[0]).max(),
            (mass == 0).sum(), mass.min(), mass.max(), (q_sum-1).abs().max(), (a_sum-1).abs().max()
        ]).cpu().tolist()
    except RuntimeError as error:
        raise GroupedGraphUnavailable("Grouped scalar transfer failed") from error
    if not stats[0]:
        # Report the original data validation error. Do not publish a bad graph.
        GraphState(Q, A0, positions, tuple(features.shape[:2]), grid, regularizers).validate(features)
        raise ValueError("Grouped native graph validation failed")
    return GraphState(Q, A0, positions, tuple(features.shape[:2]), grid, regularizers, dict(
        grid_shape=grid, assignment_mode="learned", adjacency_mode="learned", position_kind="grid_seed_centers",
        assignment_candidates=builder.assignment_offsets.shape[0], graph_candidates=builder.graph_offsets.shape[0],
        token_count=gh*gw, assignment_nnz=Q._nnz(), graph_nnz=A0._nnz(),
        assignment_max_degree=int(stats[1]), graph_max_degree=int(stats[2]), empty_region_count=int(stats[3]),
        region_mass_min=stats[4], region_mass_max=stats[5], assignment_row_error=stats[6], graph_row_error=stats[7]))
