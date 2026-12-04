"""Reconstruct all four decisions from original probabilities and the retained CUDA replay."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import torch
from model.research_config import digest
from research_runtime import tensor_hash, write_json
from research.reproduction.m4s2_average.evaluate import LAUNCH, PREPARED, SEEDS, SOURCE, check_file, hash_file, need, read, weights


MODELS=("64","512","2048","ensemble")
SCENES=("paviaU","xuzhou","whu-honghu")


def save_table(path,rows):
    with path.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def align_packet(packet,ids,scene,seed,c):
    need(packet["scene"]==scene and packet["seed"]==seed and packet["classes"]==list(range(1,c+1)) and
         packet["ids"].dtype==ids.dtype and torch.equal(packet["ids"],ids) and packet["prob"].shape==(len(ids),c),
         "corrupted replay alignment")
    p=packet["prob"]
    need(p.device.type=="cpu" and p.dtype==torch.float32 and torch.isfinite(p).all() and p.min()>=0 and p.max()<=1
         and torch.allclose(p.sum(1),torch.ones(len(ids)),atol=2e-6,rtol=0),"invalid replay probabilities")


def verify(prepared,batch,run,out):
    result=read(run/"result.json")
    current=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    need(result["consumer"]==current and result["role"]=="val" and result["producer"]==SOURCE and
         result["scene_forwards"]==9 and all(result[k]==0 for k in ("additional_optimizer_updates","test_label_reads","query_label_reads")),
         "evaluation scope")
    check_file(batch/"launch.json",LAUNCH)
    check_file(prepared/"manifest.json",PREPARED)
    need(result["launch_sha256"]==LAUNCH and result["prepared_manifest"]==PREPARED,"pinned inputs")
    pins=read(Path(__file__).parents[1]/"m4s2_average/review-pins.json")
    models=result["models"]
    need(set(models)==set(MODELS[:-1]),"exactly three source models")
    frozen={}
    for seed in SEEDS:
        name=f"x_residual-primary_only-{seed}"
        review=batch/"reviews"/(name+".json")
        check_file(review,pins[str(seed)])
        inventory=read(review)["artifacts"]
        source=batch/"cases"/name
        m=models[str(seed)]
        need(m["review_sha256"]==pins[str(seed)] and set(m["artifacts"])==
             {"primary.pt","primary.pt.json","raw-validation-001503.pt","selected-probabilities.pt"}, "source files")
        for f,h in m["artifacts"].items():
            need(h==inventory[f],"original file pin")
            check_file(source/f,h)
        state=weights(source/"primary.pt")
        need(m["state"]==digest({k:tensor_hash(v) for k,v in state.items()})
             and m["model_bytes"]==(source/"primary.pt").stat().st_size,"source state")
        frozen[str(seed)]=weights(source/"selected-probabilities.pt")
    classes,scenes=[],[]
    verify_stability=True
    macro={m:[] for m in MODELS}
    gate={}
    for n in SCENES:
        info=read(prepared/"manifest.json")["datasets"][n]
        need(not any(k.startswith(("test_","query_")) for k in info["prepared_fields"]),"development roles")
        f=prepared/(n+"-prepared.pt")
        check_file(f,info["prepared_sha256"])
        item=weights(f)
        labels=item["val_samples_gt"].reshape(-1).long()
        ids=labels.nonzero().reshape(-1)
        truth=(labels[ids]-1).tolist()
        c=item["class_num"]
        train=Counter(item["train_samples_gt"].reshape(-1).long().tolist())
        train_counts=[train[k+1] for k in range(c)]
        identity=result["alignment"][n]
        need(identity["n"]==len(ids) and identity["classes"]==c and identity["prepared_sha256"]==info["prepared_sha256"]
             and identity["ids_sha256"]==tensor_hash(ids) and identity["truth_sha256"]==tensor_hash(labels[ids]-1)
             and result["train_counts"][n]==train_counts,"frozen validation identity")
        path=run/(n+".pt")
        check_file(path,identity["packet_sha256"])
        packet=weights(path)
        need(torch.equal(packet["ids"],ids) and set(packet["replay"])==set(SEEDS),"scene packet")
        old,new={},{}
        for seed in SEEDS:
            align_packet(packet["replay"][seed],ids,n,seed,c)
            old[str(seed)]=frozen[str(seed)][n]["val"]["fused"]
            new[str(seed)]=packet["replay"][seed]["prob"]
        for inputs,key in ((old,"saved_ensemble"),(new,"replay_ensemble")):
            # Independent row and class loops use Python binary64 arithmetic and the declared seed order.
            arrays=[inputs[s].tolist() for s in MODELS[:-1]]
            data=[[(x+y+z)/3 for x,y,z in zip(*rows,strict=True)] for rows in zip(*arrays,strict=True)]
            inputs["ensemble"]=torch.tensor(data,dtype=torch.float64)
            need(torch.equal(inputs["ensemble"],packet[key]) and packet[key].dtype==torch.float64,"serialized ensemble")
        pred={}
        for arm in MODELS:
            rows=old[arm].tolist()
            pred[arm]=[row.index(max(row)) for row in rows]
            alt=[row.index(max(row)) for row in new[arm].tolist()]
            changes=sum(a!=b for a,b in zip(pred[arm],alt,strict=True))
            drift=float((old[arm].double()-new[arm].double()).abs().max())
            ties=sum(row.count(max(row))>1 for row in rows)
            need(result["stability"][n][arm]==dict(max_abs=drift,decision_changes=changes,saved_exact_top_ties=ties),
                 "stability disagreement")
            verify_stability &= changes==0
        e=pred["ensemble"]
        ensemble=result["scenes"][n]
        disagreement=[len({pred[a][i] for a in MODELS[:-1]})>1 for i in range(len(truth))]
        need(ensemble["any_disagreement"]==sum(disagreement),"disagreement denominator")
        correct_members=[sum(pred[a][i]==t for a in MODELS[:-1]) for i,t in enumerate(truth)]
        for k in range(4):
            need(ensemble["vote_correct_counts"][str(k)]==dict(total=correct_members.count(k),
                 ensemble_correct=sum(i==k and a==t for i,a,t in zip(correct_members,e,truth,strict=True))),"correct vote table")
        values={}
        for a in MODELS:
            p=pred[a]
            ref=ensemble["arms"][a]
            hist=Counter(zip(truth,p))
            cm=[[hist[i,j] for j in range(c)] for i in range(c)]
            need(ref["confusion"]==cm,"confusion matrix")
            cc,rr,dd,tt=(Counter() for _ in range(4))
            for t,b,v,d in zip(truth,p,e,disagreement,strict=True):
                cc[t]+=int(b!=t and v==t)
                rr[t]+=int(b==t and v!=t)
                dd[t]+=int(b!=v)
                tt[t]+=int(d)
            for key,co in (("corrected",cc),("reversed",rr),("changed",dd),("disagreements",tt)):
                need(ref[key]==[co[j] for j in range(c)],"transition count")
            rec=[]
            for j in range(c):
                den=sum(cm[j])
                rate=F(100*cm[j][j],den)
                rec.append(rate)
                classes.append(dict(scene=n,model=a,class_id=j+1,train_n=train_counts[j],validation_n=den,
                    correct=cm[j][j],recall_pct=float(rate),corrected=cc[j],reversed=rr[j],changed=dd[j],members_disagree=tt[j]))
            correct=sum(cm[j][j] for j in range(c))
            oa=F(100*correct,len(truth))
            values[a]=(oa,mean(rec),rec)
            macro[a].append(oa)
            scenes.append(dict(scene=n,model=a,correct=correct,validation_n=len(truth),oa_pct=float(oa),aa_pct=float(mean(rec)),
                          corrected=sum(cc.values()),reversed=sum(rr.values()),changed=sum(dd.values()),members_disagree=sum(disagreement)))
        def gain(index):
            return values["ensemble"][index]-mean(values[a][index] for a in MODELS[:-1])
        gate[n+"/aa"]=gain(1)>=F(-1,2)
        if n=="whu-honghu":
            gate[n+"/oa"]=gain(0)>=F(-1,2)
        for j,count in enumerate(train_counts):
            if count<=25:
                gate[f"{n}/class-{j+1}"]=values["ensemble"][2][j]-mean(values[a][2][j] for a in MODELS[:-1])>=-2
    means={a:mean(v) for a,v in macro.items()}
    singles=[means[a] for a in MODELS[:-1]]
    gate["strictly_above_every_individual"]=means["ensemble"]>max(singles)
    accepted=all(gate.values()) and verify_stability
    decision=dict(macro_oa={a:float(x) for a,x in means.items()},individual_mean=float(mean(singles)),
                  strongest_individuals=[a for a in MODELS[:-1] if means[a]==max(singles)],
                  delta_to_mean_pp=float(means["ensemble"]-mean(singles)),
                  delta_to_strongest_pp=float(means["ensemble"]-max(singles)),gates=gate,stable=verify_stability,admitted=accepted)
    need(decision==result["decision"],"decision mismatch")
    need(not out.exists(),"fresh export required")
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"export"
        stage.mkdir()
        save_table(stage/"scenes.csv",scenes)
        save_table(stage/"classes.csv",classes)
        (stage/"result.json").write_bytes((run/"result.json").read_bytes())
        write_json(stage/"verification.json",dict(commit=current,scene_rows=len(scenes),class_rows=len(classes),
            exact_saved_replay_decisions_checked=sum(row["validation_n"] for row in scenes),gates=gate,admitted=accepted,
            files={p.name:hash_file(p) for p in sorted(stage.iterdir())}))
        stage.rename(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("prepared","batch","run","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    args=parser.parse_args()
    verify(args.prepared,args.batch,args.run,args.out)
