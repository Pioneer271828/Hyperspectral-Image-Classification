import copy

import pytest
import torch

from research.reproduction.m4s2_average.evaluate import (
    NAMES, SEEDS, average_parameters, check_file, confusion, decision, metrics, verify_replay,
)


def test_average_preserves_final_buffers_and_source_snapshots():
    model = torch.nn.BatchNorm1d(2)
    final = copy.deepcopy(model.state_dict())
    early = copy.deepcopy(final)
    early["weight"].fill_(3)
    early["running_mean"].fill_(13)
    early["num_batches_tracked"].fill_(33)
    assert average_parameters(model, early, final) == 2
    assert torch.equal(model.weight, torch.tensor([2.,2.]))
    assert torch.equal(model.running_mean, final["running_mean"])
    assert model.num_batches_tracked.item() == 0
    assert early["weight"][0] == 3 and final["weight"][0] == 1
    early["weight"] = torch.tensor([1])
    with pytest.raises(ValueError, match="shape or dtype"):
        average_parameters(model, early, final)


def test_mislabeled_or_noop_candidate_rejected():
    model = torch.nn.Linear(2,2)
    state = model.state_dict()
    with pytest.raises(ValueError, match="did not change"):
        average_parameters(model, state, state)
    with pytest.raises(ValueError, match="schema"):
        average_parameters(model, {}, state)


def test_primary_fused_matches_decisions_and_reports_probability_drift():
    packet = {n:{phase:{"fused":torch.tensor([[.8,.2]])} for phase in ("train","val")} for n in NAMES}
    replay = copy.deepcopy(packet)
    replay[NAMES[0]]["val"]["fused"] = torch.tensor([[.7,.3]])
    assert verify_replay(packet,replay) == pytest.approx(.1)
    replay[NAMES[-1]]["train"]["fused"] = torch.tensor([[.1,.9]])
    with pytest.raises(ValueError, match="decisions"):
        verify_replay(packet,replay)


def test_val_denominators_omit_unlabelled_rows_and_keep_absent_class_failure():
    item = {"class_num":2,"val_samples_gt":torch.tensor([1,0,2,2])}
    p = torch.tensor([[1.,0.],[.4,.6],[.8,.2]])
    result = metrics(confusion(item,"val",p))
    assert result["support"] == [1,2] and result["recall"] == [100,50] and result["aa"] == 75
    with pytest.raises(ValueError, match="unsupported"):
        metrics(torch.tensor([[1,0],[0,0]]))


def test_positive_macro_cannot_override_rare_class_floor():
    def table(arm):
        return {"source":metrics(torch.tensor([[8,2],[1,99]])), "candidate":metrics(torch.tensor([[7,3],[0,100]]))} if arm == "bad" else {
            "source":metrics(torch.tensor([[8,2],[8,92]])), "candidate":metrics(torch.tensor([[9,1],[4,96]]))}
    rows = [dict(seed=s,tables={n:{"train":table("ok"),"val":table("bad" if n==NAMES[0] else "ok")}
                                for n in NAMES}) for s in SEEDS]
    result=decision(rows)
    assert result["mean_delta_pp"] > 0 and not result["admitted"]
    assert not result["checks"][NAMES[0]+"/class-1"]
    with pytest.raises(ValueError, match="paired seeds"):
        decision(rows[:2])


def test_changed_input_refused(tmp_path):
    artifact = tmp_path/"model"
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        check_file(artifact, "0"*64)
