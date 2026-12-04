import copy

import pytest
import torch

from research.reproduction.m4s2_ensemble.evaluate import NAMES, SEEDS, aligned_mean, judge, scene_counts
from research.reproduction.m4s2_ensemble.verify import align_packet


def fixture():
    ids=torch.tensor([1,5])
    ps=[torch.tensor([[.51,.49],[.5,.5]]),torch.tensor([[.51,.49],[.5,.5]]),torch.tensor([[.01,.99],[.5,.5]])]
    return ids,{s:dict(scene="xuzhou",seed=s,ids=ids.clone(),classes=[1,2],prob=p) for s,p in zip(SEEDS,ps)}


def test_equal_probability_not_majority_and_first_class_on_tie():
    ids,packet=fixture()
    mean=aligned_mean(packet,ids,"xuzhou",2)
    assert mean.dtype==torch.float64 and mean.device.type=="cpu"
    assert mean.argmax(1).tolist()==[1,0]
    assert mean[1].tolist()==[.5,.5]


@pytest.mark.parametrize("fault",["flipped","duplicate","missing_seed","wrong_seed","class_order","scene","nonfinite",
                                  "dtype","foreign_role_ids","fractional_ids"])
def test_corrupt_input_rejected(fault):
    ids,packet=fixture()
    row=packet[512]
    if fault=="flipped": row["ids"]=ids.flip([0])
    elif fault=="duplicate": row["ids"]=torch.tensor([1,1])
    elif fault=="missing_seed": del packet[64]
    elif fault=="wrong_seed": row["seed"]=2048
    elif fault=="class_order": row["classes"].reverse()
    elif fault=="scene": row["scene"]="paviaU"
    elif fault=="nonfinite": row["prob"][1,0]=float("nan")
    elif fault=="dtype": row["prob"]=row["prob"].double()
    elif fault=="foreign_role_ids": row["ids"]=torch.tensor([1,7])
    elif fault=="fractional_ids": row["ids"]=row["ids"].float()
    with pytest.raises(ValueError):
        aligned_mean(packet,ids,"xuzhou",2)
    if fault!="missing_seed":
        with pytest.raises(ValueError):
            align_packet(row,ids,"xuzhou",512,2)


def test_corrections_wrong_to_wrong_and_vote_counts():
    truth=torch.tensor([0,1,0,1])
    p={"64":torch.tensor([1,1,1,1]),"512":torch.tensor([0,0,2,1]),
       "2048":torch.tensor([0,0,2,1]),"ensemble":torch.tensor([0,0,2,1])}
    result=scene_counts(truth,p,3)
    base=result["arms"]["64"]
    assert base["corrected"]==[1,0,0] and base["reversed"]==[0,1,0]
    assert base["changed"]==[2,1,0] and base["disagreements"]==[2,1,0]
    assert result["vote_correct_counts"]["0"]=={"total":1,"ensemble_correct":0}


def test_strict_win_and_class_gate_are_independent_of_stability():
    base={"confusion":[[1,0],[3,6]]}
    scenes={n:{"arms":{m:copy.deepcopy(base) for m in ("64","512","2048","ensemble")}} for n in NAMES}
    counts={n:[1,32] for n in NAMES}
    assert not judge(scenes,counts,True)["admitted"]
    for n in NAMES:
        scenes[n]["arms"]["ensemble"]={"confusion":[[1,0],[0,9]]}
    assert judge(scenes,counts,True)["admitted"] and not judge(scenes,counts,False)["admitted"]
    scenes[NAMES[0]]["arms"]["ensemble"]={"confusion":[[0,1],[0,9]]}
    result=judge(scenes,counts,True)
    assert result["gates"]["strictly_above_every_individual"] and not result["gates"][NAMES[0]+"/class-1"]
    assert not result["admitted"]
