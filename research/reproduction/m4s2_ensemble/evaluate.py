"""Replay the three original fused heads and measure one fixed ensemble on validation."""
import argparse
from fractions import Fraction
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import torch

from joint_baseline import NAMES, forward
from joint_supervision import SupervisionRuntime
from joint_supervision_study import EXPECTED, select_case
from model.bn_calibration import state_digest
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code, tensor_hash, write_json
from scripts.train_joint_m4 import graph_binding
from transfer.container_runtime import training_container_kind
from research.reproduction.m4s2_average.evaluate import (
    LAUNCH, PREPARED, RAW_FINAL, SEEDS, SOURCE, check_file, development_items, need, read, weights,
)

PINS = Path(__file__).parents[1] / "m4s2_average/review-pins.json"
ARMS = [str(s) for s in SEEDS] + ["ensemble"]


def aligned_mean(packets, ids, name, classes):
    need(list(packets) == list(SEEDS), "seed identity or order")
    need(ids.dtype == torch.long and ids.ndim == 1 and len(ids)>0 and (ids[1:] > ids[:-1]).all(), "pixel order")
    parts = []
    for seed,row in packets.items():
        need(row["seed"] == seed and row["scene"] == name and row["classes"] == list(range(1,classes+1))
             and row["ids"].dtype == torch.long and torch.equal(row["ids"], ids), "scene, class or pixel alignment")
        prob = row["prob"]
        need(prob.device.type == "cpu" and prob.dtype == torch.float32 and prob.shape == (len(ids),classes)
             and torch.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1 and
             torch.allclose(prob.sum(1),torch.ones(len(ids)),atol=2e-6,rtol=0), "fused probability packet")
        parts.append(prob.double())
    return (parts[0]+parts[1]+parts[2])/3


def scene_counts(truth, predictions, classes):
    out = {}
    ens = predictions["ensemble"]
    votes = torch.stack([predictions[str(s)] for s in SEEDS])
    disagree = (votes != votes[0]).any(0)
    top = {}
    for arm in ARMS:
        pred = predictions[arm]
        cm = torch.bincount(truth*classes+pred,minlength=classes**2).reshape(classes,classes)
        ok = pred == truth
        fixed, lost = (~ok & (ens==truth)), (ok & (ens!=truth))
        counts = torch.stack([torch.bincount(truth[mask],minlength=classes) for mask in (fixed,lost,disagree,pred!=ens)])
        out[arm]=dict(confusion=cm.tolist(),corrected=counts[0].tolist(),reversed=counts[1].tolist(),
                      disagreements=counts[2].tolist(),changed=counts[3].tolist())
    ok = votes == truth
    for k in range(4):
        mask = ok.sum(0) == k
        top[str(k)] = dict(total=int(mask.sum()), ensemble_correct=int(((ens==truth)&mask).sum()))
    return dict(arms=out, vote_correct_counts=top, any_disagreement=int(disagree.sum()))


def rates(matrix):
    diagonal = [r[i] for i,r in enumerate(matrix)]
    support = list(map(sum,matrix))
    need(min(support)>0,"missing validation class")
    recall = [Fraction(100*correct,n) for correct,n in zip(diagonal,support)]
    return Fraction(100*sum(diagonal),sum(support)),mean(recall),recall


def judge(scenes, train_counts, stable):
    values = {n:{arm:rates(scenes[n]["arms"][arm]["confusion"]) for arm in ARMS} for n in NAMES}
    macro = {a:mean(values[n][a][0] for n in NAMES) for a in ARMS}
    singles = ARMS[:-1]
    best = max(macro[a] for a in singles)
    avg = mean(macro[a] for a in singles)
    gates = {"strictly_above_every_individual":macro["ensemble"]>best}
    for n in NAMES:
        v = values[n]
        gates[n+"/aa"] = v["ensemble"][1] - mean(v[a][1] for a in singles) >= Fraction(-1,2)
        if n=="whu-honghu":
            gates[n+"/oa"] = v["ensemble"][0] - mean(v[a][0] for a in singles) >= Fraction(-1,2)
        for k,c in enumerate(train_counts[n]):
            if c<=25:
                gates[f"{n}/class-{k+1}"] = v["ensemble"][2][k] - mean(v[a][2][k] for a in singles) >= -2
    return dict(macro_oa={a:float(v) for a,v in macro.items()},individual_mean=float(avg),
                strongest_individuals=[a for a in singles if macro[a]==best],
                delta_to_mean_pp=float(macro["ensemble"]-avg),delta_to_strongest_pp=float(macro["ensemble"]-best),
                gates=gates,stable=stable,admitted=stable and all(gates.values()))


def collect(batch, launch, items, moved, ids, saved, replay):
    reviews = read(PINS)
    evidence = {}
    for seed in SEEDS:
        case = select_case(launch,launch["code"],EXPECTED,"x_residual","primary_only",seed)
        folder = batch/"cases"/case["name"]
        need(folder.resolve()==Path(case["out"]).resolve(),"case path")
        review_path = batch/"reviews"/(case["name"]+".json")
        check_file(review_path,reviews[str(seed)])
        review = read(review_path)
        need(review["name"]==case["name"] and review["updates"]==review["selected_step"]==1503
             and review["code"]==launch["code"] and review["test_scoring"] is False,"review identity")
        names = ("primary.pt","primary.pt.json",RAW_FINAL,"selected-probabilities.pt")
        for f in names:
            check_file(folder/f, review["artifacts"][f])
        model = SupervisionRuntime("x_residual","primary_only").load_selected(
            folder/"primary.pt",items,folder/RAW_FINAL,device="cuda")
        meta = model.training_config
        need(meta["training_code"]==launch["code"] and meta["checkpoint_optimizer_step"]==1503 and
             model.export_config()["class_counts"]=={n:items[n]["class_num"] for n in NAMES}, "checkpoint identity")
        historical = weights(folder/"selected-probabilities.pt")
        source_state = state_digest(model)
        timing = {}
        for n in NAMES:
            fields = dict(seed=seed,scene=n,classes=list(range(1,items[n]["class_num"]+1)),ids=ids[n])
            need(set(historical[n]["val"])=={"fused"}, "original active head")
            saved[n][seed]=dict(fields,prob=historical[n]["val"]["fused"])
            torch.cuda.synchronize()
            start = perf_counter()
            with torch.no_grad():
                output = forward(model,n,moved[n])[0]
                p = output.index_select(0,ids[n].to(output.device)).cpu()
            torch.cuda.synchronize()
            timing[n]=(perf_counter()-start)*1000
            replay[n][seed]=dict(fields,prob=p)
            del output
        need(state_digest(model)==source_state,"source model changed")
        evidence[seed]=dict(state=source_state,review_sha256=reviews[str(seed)],
                            artifacts={f:review["artifacts"][f] for f in names},model_bytes=(folder/"primary.pt").stat().st_size,
                            forward_gather_ms=timing)
        for f in names:
            check_file(folder/f, review["artifacts"][f])
        del model, historical
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit",required=True)
    for key in ("batch","prepared","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    args = parser.parse_args()
    code = code_snapshot()
    need(training_container_kind()=="lxc" and not code["dirty"] and code["commit"]==args.expected_commit,
         "clean registered LXC checkout")
    need(os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8" and torch.cuda.device_count()==1,"CUDA context")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    check_file(args.batch/"launch.json",LAUNCH)
    launch=read(args.batch/"launch.json")
    source=launch["code"]
    need(source["commit"]==SOURCE and all(code["files"].get(k)==h for k,h in source["files"].items())
         and args.prepared.resolve()==Path(launch["prepared"]).resolve(),"frozen source or preparation")
    items=development_items(args.prepared)
    need(graph_binding(items)==launch["provenance"]["m4_graph_binding"],"graph binding")
    out=external_directory(args.out)
    need(not any(out.is_relative_to(p.resolve()) for p in (args.batch,args.prepared,Path(launch["data_root"]))),
         "output intersects original source")
    out.mkdir(mode=0o700)
    ids,truth,counts,moved={},{},{},{}
    for n,item in items.items():
        label=item["val_samples_gt"].reshape(-1).long()
        ids[n]=torch.where(label>0)[0]
        truth[n]=label[ids[n]]-1
        counts[n]=torch.bincount(item["train_samples_gt"].reshape(-1).long(),minlength=item["class_num"]+1)[1:].tolist()
        need(counts[n]==launch["train_class_counts"][n],"training support")
        moved[n]={k:(v.cuda() if torch.is_tensor(v) else v) for k,v in item.items()
                  if k in ("net_input","Q","A","wavelengths","fwhm","superpixel_scale")}
    saved,replay=({n:{} for n in NAMES} for _ in range(2))
    models=collect(args.batch,launch,items,moved,ids,saved,replay)
    scenes,stability,alignment={},{},{}
    for n in NAMES:
        c=items[n]["class_num"]
        p0=aligned_mean(saved[n],ids[n],n,c)
        p1=aligned_mean(replay[n],ids[n],n,c)
        old={str(s):saved[n][s]["prob"] for s in SEEDS}
        new={str(s):replay[n][s]["prob"] for s in SEEDS}
        old["ensemble"],new["ensemble"]=p0,p1
        stability[n]={a:dict(max_abs=float((old[a].double()-new[a].double()).abs().max()),
                             decision_changes=int((old[a].argmax(1)!=new[a].argmax(1)).sum()),
                             saved_exact_top_ties=int(((old[a]==old[a].amax(1,keepdim=True)).sum(1)>1).sum()))
                      for a in ARMS}
        scenes[n]=scene_counts(truth[n],{a:p.argmax(1) for a,p in old.items()},c)
        alignment[n]=dict(n=len(ids[n]),classes=c,ids_sha256=tensor_hash(ids[n]),truth_sha256=tensor_hash(truth[n]),
                          prepared_sha256=read(args.prepared/"manifest.json")["datasets"][n]["prepared_sha256"])
        # Keep row-level artifacts in the authorized LXC only.
        path=out/(n+".pt")
        torch.save(dict(ids=ids[n],replay=replay[n],saved_ensemble=p0,replay_ensemble=p1),path)
        alignment[n]["packet_sha256"]=hash_file(path)
    stable=all(v["decision_changes"]==0 for scene in stability.values() for v in scene.values())
    require_frozen_code(code)
    check_file(args.batch/"launch.json",LAUNCH)
    write_json(out/"result.json",dict(consumer=code["commit"],producer=SOURCE,launch_sha256=LAUNCH,
               prepared_manifest=PREPARED,models=models,alignment=alignment,stability=stability,
               train_counts=counts,scenes=scenes,decision=judge(scenes,counts,stable),role="val",
               scene_forwards=9,additional_optimizer_updates=0,test_label_reads=0,query_label_reads=0))


if __name__=="__main__":
    main()
