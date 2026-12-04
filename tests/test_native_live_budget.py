"""Budget-driven native slot restoration and an isolated long-range signal check."""
from copy import deepcopy

import pytest
import torch

from transfer.native_live_slots import NativeLiveSlots, validate_policy


def fixture(size=5):
    coords = [(i, j) for i in range(size) for j in range(size)]
    edges = [(a,b) for a,(x,y) in enumerate(coords) for b,(i,j) in enumerate(coords)
             if abs(i-x)+abs(j-y) <= 1]
    indices = torch.tensor(edges).T
    degree = torch.bincount(indices[0])
    graph = torch.sparse_coo_tensor(indices, degree[indices[0]].reciprocal(),
                                   (len(coords),)*2).coalesce()
    generator = torch.Generator().manual_seed(64)
    descriptors = torch.randn(len(coords), 8, generator=generator)
    return dict(adjacency=graph, spectra=descriptors, graph_features=descriptors,
                identity=dict(grid=[size,size]), context=dict(role="devtrain", block="fixture",
                         node_ids=list(range(len(coords))), partitions=[0]*len(coords)))


def policy(refresh=True):
    return dict(version=2, arm="joint_remote", warmup=2, every=2, device="cpu",
                refresh=refresh, slot_schedule=[[1,8],[3,2],[5,0]])


def take(selector, entry, step):
    return selector.render(entry["adjacency"],entry["graph_features"],entry["spectra"],
                           entry["graph_features"],step=step)


@pytest.mark.parametrize("refresh",[False,True])
def test_budget_collapse_restores_local_coefficients_and_replays(refresh):
    entry = fixture()
    spec = policy(refresh)
    run = NativeLiveSlots(entry,spec,64,8)
    verifier = NativeLiveSlots(entry,spec,64,8)
    for step,used in ((1,8),(2,8),(3,2),(4,2),(5,0),(8,0)):
        out, change = take(run,entry,step)
        snap = run.snapshot()
        assert snap["budget"]["used"] == used
        assert out._nnz() == entry["adjacency"]._nnz()
        assert torch.equal(out.indices()[0],entry["adjacency"].indices()[0])
        torch.testing.assert_close(out.to_dense().sum(1),torch.ones(run.n))
        verifier.replay(step,snap,change)
        if step == 5:
            assert snap["budget"]["changes"]["restored_local"] == 2
            local = NativeLiveSlots(entry,dict(spec,refresh=False,slot_schedule=[[1,0]]),64,8)
            base,_ = take(local,entry,1)
            assert torch.equal(out.indices(),base.indices())
            assert torch.equal(out.values(),base.values())
    forged = NativeLiveSlots(entry,spec,64,8)
    with pytest.raises(ValueError):
        forged.replay(2,run.snapshot(),None)
    changed = NativeLiveSlots(entry,dict(spec,slot_schedule=[[1,7],[3,2],[5,0]]),64,8)
    fresh = NativeLiveSlots(entry,spec,64,8)
    _,record = take(fresh,entry,1)
    with pytest.raises(ValueError):
        changed.replay(1,fresh.snapshot(),record)


@pytest.mark.parametrize("schedule", [[[2,2]],[[1,2],[2,3]],[[1,2],[1,0]],[[1,2],[9,0]],[[1,True]],[[1,-1]]])
def test_reject_invalid_registered_schedule(schedule):
    with pytest.raises(ValueError):
        validate_policy(dict(policy(),slot_schedule=schedule),8)


def test_default_v1_and_no_candidate_fallback():
    entry = fixture(2)
    old_policy = dict(version=1,arm="joint_remote",warmup=2,every=2,device="cpu")
    old = NativeLiveSlots(entry,old_policy,64,8)
    new = NativeLiveSlots(entry,policy(),64,8)
    for step in (1,3,5):
        a,_ = take(old,entry,step)
        b,_ = take(new,entry,step)
        assert "budget" not in old.snapshot()
        assert new.snapshot()["budget"]["eligible"] == new.snapshot()["budget"]["used"] == 0
        assert torch.equal(a.to_dense(),b.to_dense())


@pytest.mark.parametrize("seed",[64,512,2048])
def test_long_range_signal_and_cut_path(seed):
    entry = fixture()
    net = NativeLiveSlots(entry,dict(policy(False),slot_schedule=[[1,2],[3,0]]),seed,8)
    wide,_ = take(net,entry,1)
    local,_ = take(net,entry,3)
    mask = (wide.to_dense() > 0) & (local.to_dense() == 0)
    assert int(mask.sum()) == 2
    for row, donor in mask.nonzero().tolist():
        for target in (-1.,1.):
            signal = torch.zeros(net.n,1)
            signal[donor] = target
            passed = torch.sparse.mm(wide,signal)[row,0]
            cut = torch.sparse.mm(local,signal)[row,0]
            assert float(passed.sign()) == target and float(cut) == 0.

def test_same_two_slots_fixed_and_refreshed_with_live_coefficients():
    entry = fixture()
    fixed_policy = dict(policy(False),slot_schedule=[[1,2]])
    fixed = NativeLiveSlots(entry,fixed_policy,512,8)
    live = NativeLiveSlots(entry,dict(fixed_policy,refresh=True),512,8)
    base = NativeLiveSlots(entry,dict(fixed_policy,slot_schedule=[[1,0]]),512,8)
    new = torch.randn(entry["spectra"].shape,generator=torch.Generator().manual_seed(15))
    original = entry["adjacency"]
    parts = [s.render(original,new,new,new,step=3) for s in (fixed,live,base)]
    assert parts[0][1] is None and parts[1][1] is not None
    assert fixed.snapshot()["budget"]["used"] == live.snapshot()["budget"]["used"] == 2
    assert fixed.snapshot()["indices"] != live.snapshot()["indices"]
    reference = {(r,c):weight for (r,c),weight in zip(parts[2][0].indices().T.tolist(),
                                                     parts[2][0].values().tolist(),strict=True)}
    for selector,(graph,_) in zip((fixed,live),parts[:2],strict=True):
        moves = {(r,sender):drop for r,drop,sender in selector._replacements(
            selector.active,selector.epoch,selector.step)}
        row_values = {(r,c):weight for (r,c),weight in zip(graph.indices().T.tolist(),
                                                          graph.values().tolist(),strict=True)}
        assert all(weight == reference[r,moves.get((r,c),c)] for (r,c),weight in row_values.items())
        assert all((r,r) in row_values for r in range(selector.n))
