"""Exercise the real-budget entry point's durable optimizer boundaries with tiny scenes."""
from copy import deepcopy
import os

import pytest
import torch

from joint_supervision import SupervisionRuntime, supervision_settings
from joint_training import _tree_fingerprint, run_training
from research_runtime import hash_file
from scripts.train_joint_m4 import graph_binding
from test_calibrated_selection import items
from test_joint_training import PROVENANCE, SOURCE, checkpoints, hashes, settings
from research.reproduction.m4s2_continuation.checkpoint import make_extension
from research.reproduction.m4s2_budget_real import runner
from research.reproduction.m4s2_budget_real.campaign import checked_approval, saved_comparison, tensor_difference


DEVICE=torch.device(os.environ.get("M4S2_DEVICE","cpu"))


class FixedFixture(SupervisionRuntime):
    def validation_snapshot(self,model,data):
        metric,p=super().validation_snapshot(model,data)
        return dict(metric,macro_oa=1.0),p


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    root=tmp_path_factory.mktemp("budget-origin")/"legacy"
    data=items()
    opts=supervision_settings(settings(),"x_residual","primary_only")
    prov=dict(PROVENANCE,m4_graph_binding=graph_binding(data))
    runtime=FixedFixture("x_residual","primary_only")
    run_training(opts,data,root,prov,SOURCE,device=DEVICE,runtime_adapter=runtime)
    return root,data,opts,prov,runtime,checkpoints(root)


def test_historical_replay_and_fixed_final_step_ignore_earlier_tied_best(case,tmp_path):
    root,data,opts,prov,runtime,baseline=case
    original=hashes(root)
    start=torch.load(root/"state-000009.pt",map_location="cpu",weights_only=True)
    replay=tmp_path/"replay"
    lane={"kind":"replay"}
    assert runner.run_lane(replay,lane,opts,data,start,DEVICE,runtime=runtime)==3
    rerun=runner.load_committed(replay,lane,opts)
    for k in (*runner.STATE_KEYS,"trace","history"):
        assert _tree_fingerprint(baseline[k])==_tree_fingerprint(rerun[k])
    assert rerun["endpoint"]["step"]==12 and baseline["best_step"]==3

    extended=make_extension(opts,5)
    uninterrupted=tmp_path/"uninterrupted"
    run_training(extended,data,uninterrupted,prov,SOURCE,device=DEVICE,runtime_adapter=runtime)
    terminal=checkpoints(uninterrupted)
    lane={"kind":"extend"}
    run=tmp_path/"new"
    assert runner.run_lane(run,lane,extended,data,baseline,DEVICE,stop_after=13,runtime=runtime)==1
    assert runner.run_lane(run,lane,extended,data,baseline,DEVICE,resume=True,stop_after=15,runtime=runtime)==2
    assert runner.run_lane(run,lane,extended,data,baseline,DEVICE,resume=True,runtime=runtime)==3
    got=runner.load_committed(run,lane,extended)
    assert terminal["best_step"]==3 and got["endpoint"]["step"]==18
    for k in (*runner.STATE_KEYS,"trace","history"):
        assert _tree_fingerprint(terminal[k])==_tree_fingerprint(got[k])
    end=hash_file(run/runner.PACKET)
    assert runner.run_lane(run,lane,extended,data,baseline,DEVICE,resume=True,runtime=runtime)==0
    assert hash_file(run/runner.PACKET)==end
    assert hashes(root)==original


def test_error_after_commit_resumes_at_next_step(case,tmp_path,monkeypatch):
    _,data,opts,_,runtime,baseline=case
    extended=make_extension(opts,5)
    lane={"kind":"extend"}
    run=tmp_path/"interrupted"
    publish=runner.publish
    def fault(folder,packet):
        publish(folder,packet)
        if packet["cursor"]==14:
            raise OSError("controller exited after commit")
    with monkeypatch.context() as m:
        m.setattr(runner,"publish",fault)
        with pytest.raises(OSError,match="after commit"):
            runner.run_lane(run,lane,extended,data,baseline,DEVICE,runtime=runtime)
    assert runner.load_committed(run,lane,extended)["cursor"]==14
    assert runner.run_lane(run,lane,extended,data,baseline,DEVICE,resume=True,runtime=runtime)==4
    assert [r["step"] for r in runner.load_committed(run,lane,extended)["trace"][12:]]==list(range(13,19))


def test_uncommitted_staging_and_consumed_commit_recovery(case,tmp_path,monkeypatch):
    _,data,opts,_,runtime,baseline=case
    extended=make_extension(opts,5)
    lane={"kind":"extend"}
    run=tmp_path/"interrupted"
    publish=runner.publish
    def fault(folder,packet):
        if packet["cursor"]==14:
            (folder/".pending-bad").write_bytes(b"interrupted packet")
            raise OSError("controller exited before commit")
        publish(folder,packet)
    with monkeypatch.context() as m:
        m.setattr(runner,"publish",fault)
        with pytest.raises(OSError,match="before commit"):
            runner.run_lane(run,lane,extended,data,baseline,DEVICE,stop_after=14,runtime=runtime)
    assert runner.load_committed(run,lane,extended)["cursor"]==13
    assert runner.run_lane(run,lane,extended,data,baseline,DEVICE,resume=True,runtime=runtime)==5
    with pytest.raises(ValueError,match="identity"):
        runner.load_committed(run,{"kind":"different"},extended)
    tampered=torch.load(run/runner.PACKET,map_location="cpu",weights_only=True)
    tampered["trace"][-1]["dataset"]="wrong"
    torch.save(tampered,run/runner.PACKET)
    with pytest.raises(ValueError,match="state or lane"):
        runner.load_committed(run,lane,extended)


def test_replay_receipt_and_drift_negative_controls(case,tmp_path):
    _,data,_,_,_,baseline=case
    with pytest.raises(ValueError,match="fingerprint"):
        checked_approval(tmp_path,{"commit":"fixture"},"0"*64)
    changes=saved_comparison(data,baseline["best_probabilities"],baseline["best_probabilities"])
    assert all(r["decision_changes"]==r["max_abs_probability"]==0 for by_scene in changes.values() for r in by_scene.values())
    mismatched=deepcopy(baseline["best_probabilities"])
    mismatched["paviaU"]["val"]["fused"][0]=torch.nan
    with pytest.raises(ValueError,match="invalid scored"):
        saved_comparison(data,baseline["best_probabilities"],mismatched)
    d=tensor_difference({"tensor":torch.tensor([1.,3.])},{"tensor":torch.tensor([2.,3.])})
    assert d["max_abs"]==1 and d["unequal_discrete"]==0
