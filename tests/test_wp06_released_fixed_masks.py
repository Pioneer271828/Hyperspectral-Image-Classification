"""Independent fixed-mask geometry and row-weight controls."""
import numpy as np
import torch

from evaluation.wp06_coverage import materialize,row_sums
from transfer.wp06_released_fixed_masks import ARMS,design
from transfer.band_graph_control import row_coo


def graph_fixture(n=8):
    edges=[(r,c) for r in range(n) for c in range(n)]
    weights=[1.+(i*i%137)/100 for i in range(len(edges))]
    return row_coo(edges,weights,n)


def test_binned_masks_preserve_degrees_and_have_distinct_weight_controls():
    graph=graph_fixture()
    centers=np.array([(0,i) for i in range(8)])
    masks,proof=design(graph,centers)
    assert proof["matched"] and set(masks)==set(ARMS)
    assert len({tuple(v) for v in masks.values()})==5
    for key,mask in masks.items():
        for norm in ("retained","fixed_row_mass"):
            a2=materialize(graph,mask,norm)
            assert a2._nnz()==graph._nnz()-len(mask)
            if norm=="fixed_row_mass":
                torch.testing.assert_close(row_sums(a2),row_sums(graph))
            else:
                assert torch.all(row_sums(a2)<=row_sums(graph))


def test_no_nonself_edges_forces_all_arms_to_fall_back():
    eye=torch.eye(4).to_sparse().coalesce()
    centers=np.array([(0,i) for i in range(4)])
    for metric in ("binned","exact"):
        missing,certificate=design(eye,centers,metric,grid=(1,4),shape=(8,24))
        assert not certificate["matched"] and all(not x for x in missing.values())
        assert materialize(eye,missing["important"],"fixed_row_mass") is eye
