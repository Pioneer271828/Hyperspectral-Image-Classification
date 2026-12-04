"""Recount the retained development decisions independently with integer cross-tabs."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import torch


SEEDS = (64,512,2048)
SCENES = ("paviaU","xuzhou","whu-honghu")
MANIFEST = "414084cb22aef1c1866bb6512fa1f99c4397425de625c6fc2608ce0fb3eb1b6b"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda:stream.read(1<<20), b""):
            h.update(buf)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(prepared, batch, run, out):
    summary = read(run/"summary.json")
    check(summary["seeds"] == list(SEEDS) and summary["development_only"] and
          summary["additional_optimizer_updates"] == summary["query_label_reads"] == summary["test_label_reads"] == 0,
          "scope or exposures")
    root = Path(__file__).resolve().parents[3]
    check(subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip() ==
          summary["consumer_commit"], "consumer commit")
    check(sha(prepared/"manifest.json") == summary["prepared_sha256"] == MANIFEST, "manifest digest")
    entries = read(prepared/"manifest.json")["datasets"]
    pins = read(Path(__file__).with_name("review-pins.json"))
    records, class_rows, metrics = [], [], {}
    for scene in SCENES:
        path = prepared / (scene+"-prepared.pt")
        check(sha(path) == entries[scene]["prepared_sha256"] and
              not any(k.startswith(("test_", "query_")) for k in entries[scene]["prepared_fields"]), "role packet")
        item = torch.load(path, map_location="cpu", weights_only=True)
        c = item["class_num"]
        for seed in SEEDS:
            folder = run/str(seed)
            check(sha(folder/"evaluation.json") == summary["case_sha256"][str(seed)], "case digest")
            e = read(folder/"evaluation.json")
            case = f"x_residual-primary_only-{seed}"
            review = batch/"reviews"/(case+".json")
            check(sha(review) == pins[str(seed)] == summary["review_sha256"][str(seed)], "historical review")
            legacy = batch/"cases"/case/"selected-probabilities.pt"
            check(sha(legacy) == read(review)["artifacts"][legacy.name], "source endpoint digest")
            frozen = torch.load(legacy,map_location="cpu",weights_only=True)[scene]
            check(e["seed"] == seed and sha(folder/"development-decisions.pt") == e["decision_file_sha256"]
                  and sha(folder/"candidate.pt") == e["candidate_file_sha256"] and
                  sha(folder/"raw-average.pt") == e["raw_average_sha256"], "candidate identity")
            predictions = torch.load(folder/"development-decisions.pt",map_location="cpu",weights_only=True)[scene]
            for phase in ("train","val"):
                gt = item[phase+"_samples_gt"].reshape(-1).long()
                truth = (gt[gt>0]-1).tolist()
                for arm in ("source","candidate"):
                    pred = predictions[phase][arm].tolist()
                    check(len(pred) == len(truth) and all(0 <= v < c for v in pred), "prediction denominator")
                    if arm == "source":
                        check(pred == frozen[phase]["fused"].argmax(1).tolist(), "baseline changed")
                    counts = Counter(zip(truth,pred))
                    cm = [[counts[a,b] for b in range(c)] for a in range(c)]
                    table = e["tables"][scene][phase][arm]
                    support = list(map(sum,cm))
                    check(table["confusion"] == cm and table["support"] == support and min(support)>0, "confusion")
                    recalls = [Fraction(100*cm[k][k],support[k]) for k in range(c)]
                    oa = Fraction(100*sum(cm[k][k] for k in range(c)),len(truth))
                    aa = sum(recalls)/c
                    for report, value in zip([table["oa"],table["aa"],*table["recall"]],[oa,aa,*recalls],strict=True):
                        check(abs(report-float(value)) < 1e-10, "metric disagreement")
                    metrics[seed,scene,phase,arm] = oa,aa,recalls,support
                    records.append(dict(seed=seed,scene=scene,role=phase,arm=arm,n=len(truth),oa=float(oa),aa=float(aa)))
                    for k,r in enumerate(recalls):
                        class_rows.append(dict(seed=seed,scene=scene,role=phase,arm=arm,class_id=k+1,
                                               n=support[k],correct=cm[k][k],recall=float(r)))
    def value(seed,scene,arm):
        return metrics[seed,scene,"val",arm]
    def diff(seed,scene,j):
        return value(seed,scene,"candidate")[j] - value(seed,scene,"source")[j]
    macro = {arm:[sum(value(seed,n,arm)[0] for n in SCENES)/3 for seed in SEEDS] for arm in ("source","candidate")}
    delta = [b-a for a,b in zip(macro["source"],macro["candidate"])]
    gates = {"mean_macro_gain":sum(delta)>0,"positive_seeds":sum(x>0 for x in delta)>=2}
    for arm, vals in macro.items():
        check(all(abs(a-float(b))<1e-10 for a,b in zip(summary["macro_oa_percent"][arm],vals,strict=True)),
              "macro OA disagreement")
    check(all(abs(a-float(b))<1e-10 for a,b in zip(summary["delta_pp"],delta,strict=True)), "paired differences")
    for scene in SCENES:
        gates[scene+"/aa"] = sum(diff(s,scene,1) for s in SEEDS)/3 >= Fraction(-1,2)
        if scene == "whu-honghu":
            gates[scene+"/oa"] = sum(diff(s,scene,0) for s in SEEDS)/3 >= Fraction(-1,2)
        counts = metrics[64,scene,"train","source"][3]
        for k,n in enumerate(counts):
            if n<=25:
                gates[f"{scene}/class-{k+1}"] = sum(value(s,scene,"candidate")[2][k] -
                                                      value(s,scene,"source")[2][k] for s in SEEDS)/3 >= -2
    check(gates == summary["checks"] and all(gates.values()) == summary["admitted"], "admission disagreement")
    out.mkdir(mode=0o700)
    for filename, rows in (("scene-metrics.csv",records),("class-recall.csv",class_rows)):
        with (out/filename).open("x",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out/"summary.json").write_bytes((run/"summary.json").read_bytes())
    receipt = dict(source=summary["source_commit"],candidate=summary["consumer_commit"],role="train-val",
                   verified_matrices=len(records),verified_class_recalls=len(class_rows),
                   mean_delta_pp=float(sum(delta)/3),positive_seeds=sum(x>0 for x in delta),
                   verified_gates=gates,admitted=all(gates.values()), optimizer_updates=0,
                   files={p.name:sha(p) for p in sorted(out.iterdir())})
    (out/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prepared","batch","run","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    args = parser.parse_args()
    verify(args.prepared,args.batch,args.run,args.out)
