"""Independent integer recount from the saved validation decisions and frozen labels."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import torch

from research_runtime import hash_file, write_json
from research.reproduction.m4s2_average.evaluate import LAUNCH, PREPARED, SEEDS, check_file, need, read, weights
from research.reproduction.m4s2_continuation.audit import PINS
from research.reproduction.m4s2_budget_real.campaign import ARCHIVE_BASE, HISTORY_RUN, PREPARED_RUN
from research.reproduction.m4s2_budget_real.runner import PACKET


SCENES=("paviaU","xuzhou","whu-honghu")
ARMS=("step1503","step1803")


def near(actual,expected):
    need(abs(float(actual)-float(expected))<1e-10,"reported statistic differs")


def save_csv(path,rows):
    with path.open("x",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(run,out):
    need(run.parent==ARCHIVE_BASE and run.name.startswith("m4s2-budget-real-20261204"),"registered run")
    check_file(HISTORY_RUN/"launch.json",LAUNCH)
    check_file(PREPARED_RUN/"manifest.json",PREPARED)
    pins=read(PINS)
    src=read(HISTORY_RUN/"launch.json")
    manifest=read(PREPARED_RUN/"manifest.json")
    result_path=run/"fixed-endpoints.json"
    result=read(result_path)
    current=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    need(result["code"]==current and result["launch"]==LAUNCH and result["prepared"]==PREPARED and
         result["optimizer_steps_per_arm"]==[1503,1803] and result["inference_forwards_per_scene_per_arm"]==1 and
         result["historical_replay_updates"]==90 and result["extension_updates"]==900 and
         result["test_labels_read"]==result["query_labels_read"]==0 and
         [r["seed"] for r in result["rows"]]==list(SEEDS),"scope or result cardinality")
    check_file(run/"replay-review.json",result["review_sha256"])
    records, classes=[],[]
    cells={}
    for row in result["rows"]:
        seed=row["seed"]
        case=f"x_residual-primary_only-{seed}"
        path=HISTORY_RUN/"reviews"/(case+".json")
        check_file(path,pins[str(seed)])
        inventory=read(path)["artifacts"]
        need(row["source_sha256"]==inventory["state-001503.pt"],"true original start identity")
        historical=HISTORY_RUN/"cases"/case/"selected-probabilities.pt"
        check_file(historical,inventory[historical.name])
        frozen=weights(historical)
        decisions=run/"private-eval"/f"{seed}.pt"
        check_file(decisions,row["decision_packet_sha256"])
        pt=weights(decisions)
        check_file(run/"extend"/str(seed)/PACKET,row["committed_training_sha256"])
        t=row["train_readout"]
        need(t["first_step"]==1504 and t["stop_step"]==1803 and sum(t["task_counts"].values())==300 and
             [r["step"] for r in t["validation"]]==list(range(1533,1804,30)),"extension coverage")
        for n in SCENES:
            f=PREPARED_RUN/(n+"-prepared.pt")
            entry=manifest["datasets"][n]
            check_file(f,entry["prepared_sha256"])
            need(not any(k.startswith(("test_","query_")) for k in entry["prepared_fields"]),"held-out input")
            item=weights(f)
            c=item["class_num"]
            counts=Counter(item["train_samples_gt"].long().flatten().tolist())
            need([counts[i] for i in range(1,c+1)]==src["train_class_counts"][n]==result["train_counts"][n],"training counts")
            y=item["val_samples_gt"].long().flatten()
            truth=(y[y>0]-1).tolist()
            need(row["stability"][n]["val"]["decision_changes"]==row["source_stability"][n]["val"]["decision_changes"]==0,
                 "endpoint replay stability")
            for arm in ARMS:
                pred=pt[arm][n].tolist()
                need(len(pred)==len(truth) and all(type(i) is int and 0<=i<c for i in pred),"prediction role/order")
                if arm=="step1503":
                    need(pred==frozen[n]["val"]["fused"].argmax(1).tolist(),"archived classifications")
                count=Counter(zip(truth,pred))
                cm=[[count[i,j] for j in range(c)] for i in range(c)]
                counts_per_class=list(map(sum,cm))
                diag=[cm[i][i] for i in range(c)]
                recalls=[Fraction(100*k,d) for k,d in zip(diag,counts_per_class)]
                oa,aa=Fraction(100*sum(diag),len(truth)),mean(recalls)
                existing=row[arm][n]["val"]
                need(existing["confusion"]==cm and existing["support"]==counts_per_class,"validation confusion")
                for a,b in zip([existing["oa"],existing["aa"],*existing["recall"]],[oa,aa,*recalls],strict=True):
                    near(a,b)
                cells[seed,n,arm]=(oa,aa,recalls)
                records.append(dict(seed=seed,scene=n,arm=arm,validation_n=len(truth),correct=sum(diag),oa=float(oa),aa=float(aa)))
                classes.extend(dict(seed=seed,scene=n,arm=arm,class_id=k+1,train_n=counts[k+1],
                                    validation_n=counts_per_class[k],correct=diag[k],recall=float(recalls[k])) for k in range(c))
    d=result["decision"]
    macro={arm:[mean(cells[s,n,arm][0] for n in SCENES) for s in SEEDS] for arm in ARMS}
    for arm in ARMS:
        for a,b in zip(d["seed_macro_oa"][arm],macro[arm],strict=True):
            near(a,b)
    delta=[b-a for a,b in zip(*macro.values(),strict=True)]
    for a,b in zip(d["paired_delta_pp"],delta,strict=True):
        near(a,b)
    near(d["mean_delta_pp"],mean(delta))
    near(d["sample_sd_pp"],stdev(delta))
    gates=dict(positive_mean=mean(delta)>0,positive_seeds=sum(x>0 for x in delta)>=2)
    contrasts=[]
    for n in SCENES:
        def gain(seed,index):
            a,b=(cells[seed,n,arm][index] for arm in ARMS)
            return b-a
        for index,key in enumerate(("oa","aa")):
            values=[gain(s,index) for s in SEEDS]
            for a,b in zip(d["per_scene_deltas_pp"][n][key],values,strict=True):
                near(a,b)
            if key=="aa" or n=="whu-honghu":
                gates[n+"/"+key]=mean(values)>=Fraction(-1,2)
            contrasts.append(dict(scene=n,metric=key,class_id="",mean_delta_pp=float(mean(values))))
        for k,amount in enumerate(result["train_counts"][n]):
            values=[cells[s,n,ARMS[1]][2][k]-cells[s,n,ARMS[0]][2][k] for s in SEEDS]
            for i,value in enumerate(values):
                near(d["per_scene_deltas_pp"][n]["recall"][i][k],value)
            if amount<=25:
                gates[f"{n}/class-{k+1}"]=mean(values)>=-2
            contrasts.append(dict(scene=n,metric="recall",class_id=k+1,mean_delta_pp=float(mean(values))))
    need(gates==d["gates"] and all(gates.values())==d["admitted"],"protection/gain disagreement")
    need(not out.exists(),"fresh evidence export required")
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"export"
        stage.mkdir()
        (stage/"fixed-endpoints.json").write_bytes(result_path.read_bytes())
        (stage/"replay-review.json").write_bytes((run/"replay-review.json").read_bytes())
        save_csv(stage/"scene-metrics.csv",records)
        save_csv(stage/"class-recalls.csv",classes)
        save_csv(stage/"paired-contrasts.csv",contrasts)
        write_json(stage/"verification.json",dict(commit=current,scene_rows=len(records),classes=len(classes),
            mean_delta_pp=float(mean(delta)),positive_seeds=sum(x>0 for x in delta),gates=gates,admitted=all(gates.values()),
            files={p.name:hash_file(p) for p in sorted(stage.iterdir())}))
        stage.rename(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    export(args.run.resolve(strict=True),args.out)
