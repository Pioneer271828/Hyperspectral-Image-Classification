"""Pair frozen held-out message predictions under equal-count band deletions."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code
from transfer import registered_development as dev


SOURCES = {
    "cpu": "c21e4a2406260925bba46bd80e1be0506a3afcb6ac4f4485f3c3393c24ad7eae",
    "cuda": "7ae63f18f72121348cbb47f0141368295addbf671adb3a8700c17763ec2f715c",
}
OLD_PRODUCER = "27c3a5fe6dafd8e2cc759e2dc101d64e55722336"
VIEWS = ("full","central_gap","matched_dispersed")
HEADS = ("fused","graph","cnn")
PAIRINGS = {"xz-s64-f1":(("both","local_both","combined_both"),
    ("cnn_to_graph","local_cg","combined_cg"),("graph_to_cnn","local_gc","combined_gc")),
    "xz-recovery":(("graph_to_cnn","local","combined"),)}


def identify(proof):
    return {key:point for key,point in (( (row["tile"],row["view"]), row["accuracy"]) for row in proof["rows"])
            if point is not None}


def collect(path, device):
    if hash_file(path)!=SOURCES[device]:
        raise ValueError("Frozen WP05 confirmation source hash differs")
    value=json.loads(path.read_text())
    if (value["producer"]!=OLD_PRODUCER or value["scope"]!="synthetic"
            or value["optimizer_updates"] or value["query_accessed"] or value["raw_gt_loaded"]
            or tuple(value["views"])!=VIEWS):
        raise ValueError("WP05 requires the previously qualified synthetic held-out source")
    result, predictions = [], {}
    for group,comparisons in PAIRINGS.items():
        cohort=value["cohorts"][group]
        for direction,local,combined in comparisons:
            arms=cohort["arms"]
            if arms[local]["parameters"]!=arms[combined]["parameters"] or arms[local]["phase"]!=arms[combined]["phase"]:
                raise ValueError("Message pair does not share capacity and endpoint phase")
            a,b=(identify(arms[arm]) for arm in (local,combined))
            tiles=sorted({key[0] for key in a})
            if len(tiles)!=3 or set(a)!=set(b) or set(a)!={(t,v) for t in tiles for v in VIEWS}:
                raise ValueError("Incomplete common held-out blocks and band views")
            for ordinal,tile in enumerate(tiles,1):
                ref=a[tile,"full"]
                labels=np.array(ref["truth"],dtype=np.int64)-1
                full,central,dispersed=(tuple(a[tile,v]["bands"]) for v in VIEWS)
                if (len(central)!=len(dispersed) or set(central)==set(dispersed)
                        or not set(central)<set(full) or not set(dispersed)<set(full)):
                    raise ValueError("Central and dispersed conditions do not delete equal counts of actual bands")
                for v in VIEWS:
                    if (a[tile,v]["observation"]!=b[tile,v]["observation"]
                            or any(t["order"]!=ref["order"] or t["truth"]!=ref["truth"]
                                   or t["bands"]!=a[tile,v]["bands"] for t in (a[tile,v],b[tile,v]))):
                        raise ValueError("Models or views have different observations, released points or labels")
                for head in HEADS:
                    scores=np.array([[p[tile,v]["heads"][head] for v in VIEWS] for p in (a,b)])
                    if scores.shape!=(2,3,len(labels),9) or not np.isfinite(scores).all():
                        raise ValueError("Malformed held-out probability matrix")
                    correct=scores.argmax(-1)==labels
                    wanted=np.eye(9,dtype=bool)[labels][None,None]
                    margin=np.where(wanted,scores,0.).max(-1)-np.where(wanted,-np.inf,scores).max(-1)
                    delta=correct[1].astype(int)-correct[0]
                    interaction=delta[1]-delta[2]
                    predictions[group,direction,ordinal,head]=(scores,correct,interaction)
                    for cls in range(10):
                        match=np.ones(len(labels),dtype=bool) if cls==0 else labels==cls-1
                        if not match.any():
                            continue
                        result.append(dict(group=group,seed=cohort["seed"],direction=direction,block=ordinal,
                            head=head,class_id=cls,n=int(match.sum()),full_bands=len(full),kept_bands=len(central),
                            local_full=int(correct[0,0,match].sum()),combined_full=int(correct[1,0,match].sum()),
                            local_central=int(correct[0,1,match].sum()),combined_central=int(correct[1,1,match].sum()),
                            local_dispersed=int(correct[0,2,match].sum()),combined_dispersed=int(correct[1,2,match].sum()),
                            central_rescues=int((delta[1,match]==1).sum()),central_losses=int((delta[1,match]==-1).sum()),
                            central_only_rescues=int(((delta[1,match]==1)&(delta[2,match]!=1)).sum()),
                            central_only_losses=int(((delta[1,match]==-1)&(delta[2,match]!=-1)).sum()),
                            placement_effect=int(interaction[match].sum()),
                            margin_effect_sum=float(((margin[1,1]-margin[0,1])-(margin[1,2]-margin[0,2]))[match].sum())))
    return result,predictions


def run(cpu,cuda,out,commit):
    code=code_snapshot()
    require_frozen_code(code)
    if code["commit"]!=commit:
        raise ValueError("WP05 exact consumer source differs")
    left,cpu_values=collect(cpu,"cpu")
    right,cuda_values=collect(cuda,"cuda")
    if cpu_values.keys()!=cuda_values.keys():
        raise ValueError("WP05 CPU/CUDA evidence covers different message pairs")
    max_diff,n=0.,0
    for key,(a,correct,effect) in cpu_values.items():
        b,gpu_correct,gpu_effect=cuda_values[key]
        if not np.array_equal(correct,gpu_correct) or not np.array_equal(effect,gpu_effect):
            raise ValueError("Held-out WP05 CPU/CUDA paired decision differs")
        max_diff=max(max_diff,float(abs(a-b).max()))
        n+=correct.size
    ignored={"margin_effect_sum"}
    if [{k:v for k,v in r.items() if k not in ignored} for r in left]!=[
            {k:v for k,v in r.items() if k not in ignored} for r in right]:
        raise ValueError("WP05 class-level transition recount differs")
    out=external_directory(out)
    out.mkdir()
    path=out/"message-placement-by-block.csv"
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(left[0]))
        writer.writeheader()
        writer.writerows(left)
    return dev._json_new(out/"review.json",dict(scope="synthetic_frozen_heldout",model_training=0,forward_calls=0,
        real_updates=0,query=False,source=SOURCES,producer=OLD_PRODUCER,consumer=commit,
        rows=len(left),matched_decisions=n,cpu_cuda_max_probability_difference=max_diff,table_sha256=hash_file(path)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cpu","cuda","out"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    parser.add_argument("--expected-commit",required=True)
    options=parser.parse_args()
    print(json.dumps(run(options.cpu,options.cuda,options.out,options.expected_commit)))
