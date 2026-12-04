"""Synthetic interruption at arbitrary steps and exact handoff across budgets."""
from copy import deepcopy
import os
import random

import numpy as np
import pytest
import torch

from joint_baseline import NAMES
from joint_supervision import SupervisionRuntime, supervision_settings
from joint_training import _tree_fingerprint, run_training, schedule_for
from research_runtime import hash_file
from scripts.train_joint_m4 import graph_binding
from test_calibrated_selection import items
from test_joint_training import PROVENANCE, SOURCE, checkpoints, hashes, settings
from research.reproduction.m4s2_continuation.checkpoint import (
    check_payload, extension_schedule, fixed_endpoint_decision, fork_state, identity, make_extension,
    restore_qualification, rng_probe,
)

DEVICE = torch.device(os.environ.get("M4S2_DEVICE","cpu"))


class RandomFixtureRuntime(SupervisionRuntime):
    def train_step(self, model, optimizer, name, item, config):
        # Consume every generator even when a particular original operator is deterministic.
        probe = [random.random(),float(np.random.rand()),float(torch.rand(()))]
        if DEVICE.type=="cuda":
            probe.append(float(torch.rand((),device=DEVICE)))
        return dict(super().train_step(model,optimizer,name,item,config),rng_probe=probe)


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-origin")/"base"
    cpu = items()
    old = supervision_settings(settings(),"x_residual","primary_only")
    p = dict(PROVENANCE,m4_graph_binding=graph_binding(cpu))
    runtime = RandomFixtureRuntime("x_residual","primary_only")
    run_training(old,cpu,root,p,SOURCE,device=DEVICE,runtime_adapter=runtime)
    state=checkpoints(root)
    return root,cpu,old,p,runtime,state


def test_budget_and_exact_arbitrary_resume(original,tmp_path):
    root,data,old,prov,rt,state = original
    before = hashes(root)
    new = make_extension(old,7)
    source = dict(SOURCE,commit="extension",source_hash="extension-fixture")
    expected = identity(old,prov,SOURCE,DEVICE)
    prefix,tail,events = extension_schedule(old,new)
    assert len(prefix)==12 and len(tail)==12 and events==[15,18,21,24]
    check_payload(state,expected)
    reloaded = restore_qualification(state,old,data,DEVICE)
    assert len(reloaded["group_sizes"]) == 2 and reloaded["scheduler_last_epoch"] == 4
    assert len(rng_probe(state["rng"],DEVICE)["state_hashes"]) == 4
    baseline_path=tmp_path/"reference"
    fork_path=tmp_path/"fork"
    run_training(new,data,baseline_path,prov,source,device=DEVICE,runtime_adapter=rt)
    raw=root/f"raw-validation-{state['best_step']:06d}.pt"
    fork_state(state,expected,source,new,raw,hash_file(raw),fork_path)
    assert checkpoints(fork_path)["state_fingerprints"]==state["state_fingerprints"]
    assert hashes(root)==before
    cursor=12
    for cut in (13,15,17):
        r = run_training(new,data,fork_path,prov,source,resume=True,stop_after=cut,device=DEVICE,runtime_adapter=rt)
        assert r["updates_this_call"]==cut-cursor and r["cursor"]==cut
        cursor=cut
    r=run_training(new,data,fork_path,prov,source,resume=True,device=DEVICE,runtime_adapter=rt)
    assert r["updates_this_call"]==24-cursor
    a,b=checkpoints(baseline_path),checkpoints(fork_path)
    for k in ("cursor","trace","history","rng","model","optimizer","scheduler","best_model","best_step","best_probabilities"):
        assert _tree_fingerprint(a[k])==_tree_fingerprint(b[k]),k
    assert hashes(root)==before
    done=hashes(fork_path)
    assert run_training(new,data,fork_path,prov,source,resume=True,device=DEVICE,runtime_adapter=rt)["updates_this_call"]==0
    assert hashes(fork_path)==done


def test_corrupt_prefix_moments_scheduler_and_identity(original,tmp_path):
    root,data,old,prov,_,state=original
    expected=identity(old,prov,SOURCE,DEVICE)
    new=make_extension(old,7)
    target=tmp_path/"refused"
    raw=root/f"raw-validation-{state['best_step']:06d}.pt"
    bad=deepcopy(state)
    bad["trace"][0]["dataset"]=next(n for n in NAMES if n!=bad["trace"][0]["dataset"])
    with pytest.raises(ValueError,match="task prefix"):
        fork_state(bad,expected,SOURCE,new,raw,hash_file(raw),target)
    assert not target.exists()
    bad=deepcopy(state)
    slot=next(iter(bad["optimizer"]["state"].values()))
    slot["exp_avg"].view(-1)[0]+=1
    with pytest.raises(ValueError,match="fingerprint"):
        fork_state(bad,expected,SOURCE,new,raw,hash_file(raw),target)
    assert not target.exists()
    slot["step"]+=1
    bad["state_fingerprints"]["optimizer"]=_tree_fingerprint(bad["optimizer"])
    with pytest.raises(ValueError,match="step counter"):
        restore_qualification(bad,old,data,DEVICE)
    bad=deepcopy(state)
    bad["scheduler"]["num_bad_epochs"]+=1
    bad["state_fingerprints"]["scheduler"]=_tree_fingerprint(bad["scheduler"])
    with pytest.raises(ValueError,match="scheduler replay"):
        restore_qualification(bad,old,data,DEVICE)
    changed=dict(new,schedule_seed=new["schedule_seed"]+1)
    with pytest.raises(ValueError,match="budget-only"):
        extension_schedule(old,changed)
    with pytest.raises(ValueError,match="selected raw state identity"):
        fork_state(state,expected,SOURCE,new,raw,"bad",target)
    assert not target.exists()
    bad_rng=dict(state["rng"],torch=torch.zeros(1,dtype=torch.uint8))
    with pytest.raises(RuntimeError):
        rng_probe(bad_rng,DEVICE)


def test_real_registration_schedule_is_prefix_preserving():
    original=make_extension(supervision_settings(settings(),"x_residual","primary_only"),500)
    original["val_interval"]=10
    for seed in (64,512,2048):
        original["schedule_seed"]=seed
        new=make_extension(original,600)
        prefix,tail,events=extension_schedule(original,new)
        assert prefix+tail==schedule_for(new) and len(prefix)==1503 and len(tail)==300
        assert events==list(range(1533,1804,30))


def test_fixed_last_endpoint_gain_and_protect_rare_class():
    counts={n:[10,30] for n in NAMES}
    a={n:dict(oa=96.,aa=96.,recall=[96.,96.]) for n in NAMES}
    b={n:dict(oa=97.,aa=97.,recall=[96.,98.]) for n in NAMES}
    rows=[dict(seed=s,step1503=a,step1803=b) for s in (64,512,2048)]
    assert fixed_endpoint_decision(rows,counts)["admitted"]
    b["whu-honghu"]["recall"][0]=93.
    report=fixed_endpoint_decision(rows,counts)
    assert report["mean_delta_pp"]==1 and not report["gates"]["whu-honghu/class-1"] and not report["admitted"]
