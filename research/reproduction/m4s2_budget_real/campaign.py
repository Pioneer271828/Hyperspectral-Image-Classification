"""Run the two registered M4-S2 phases and evaluate the independently fixed final endpoint."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from joint_baseline import NAMES
from joint_supervision import SupervisionRuntime
from joint_supervision_study import EXPECTED, select_case
from joint_training import _atomic_torch_save, _tree_fingerprint
from model.bn_calibration import CONTEXT, verify_calibration_binding
from model.research_config import ResearchConfig, digest
from research_runtime import code_snapshot, hash_file, require_frozen_code, write_json
from scripts.train_joint_m4 import graph_binding
from transfer.container_runtime import training_container_kind
from research.reproduction.m4s2_average.evaluate import (
    LAUNCH, PREPARED, RAW_FINAL, SEEDS, SOURCE, check_file, confusion, development_items, metrics, need, read, weights,
)
from research.reproduction.m4s2_continuation.audit import PINS, audit_case
from research.reproduction.m4s2_continuation.checkpoint import (
    END, START, check_payload, extension_schedule, fixed_endpoint_decision, identity, make_extension,
    restore_qualification, rng_probe,
)
from research.reproduction.m4s2_budget_real.runner import (
    PACKET, STATE_KEYS, load_committed, owned_lane, run_lane,
)

EARLY=1473
ARCHIVE_BASE=Path("/home/lbx/hsi-pioneer271828/runs")
HISTORY_RUN=ARCHIVE_BASE/"m4s2-issue135-full01"
PREPARED_RUN=ARCHIVE_BASE/"base97a-honghu-issue97-20261103-prepared01"
PROTOCOL="m4s2_step1503_vs_1803_fixed_endpoint_v1"
DEVICE=torch.device("cuda")


def original_environment(numerical_endpoint=False):
    need(torch.cuda.device_count()==1,"expose one physical CUDA device")
    uuid=os.environ.get("CUDA_VISIBLE_DEVICES","")
    actual=str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    need(uuid.startswith("GPU-") and uuid[4:].lower()==actual,"physical device identity")
    if numerical_endpoint:
        need(os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","NUM-2 cuBLAS workspace")
    else:
        need(not os.environ.get("CUBLAS_WORKSPACE_CONFIG"),"use the original default training workspace")
    torch.set_num_threads(2 if numerical_endpoint else 1)
    torch.use_deterministic_algorithms(numerical_endpoint)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=numerical_endpoint
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    return dict(torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                numpy=np.__version__,gpu=str(torch.cuda.get_device_name()),physical_uuid=uuid,
                threads=torch.get_num_threads(),deterministic=numerical_endpoint,cudnn_tf32=True,matmul_tf32=False)


def saved_comparison(items, original, replay):
    out={}
    for n in NAMES:
        out[n]={}
        for role in ("train","val"):
            a=original[n][role]["fused"]
            b=replay[n][role]["fused"]
            old=metrics(confusion(items[n],role,a))
            new=metrics(confusion(items[n],role,b))
            flip=a.argmax(1)!=b.argmax(1)
            margins=a.topk(2,dim=1).values.diff(dim=1).abs().flatten()
            out[n][role]=dict(points=len(a),decision_changes=int(flip.sum()),max_abs_probability=float((a-b).abs().max()),
                              archived_margin_max_changed=float(margins[flip].max()) if flip.any() else 0.,
                              old_oa=old["oa"],new_oa=new["oa"],old_aa=old["aa"],new_aa=new["aa"],
                              recall_delta_pp=[y-x for x,y in zip(old["recall"],new["recall"],strict=True)])
    return out


def tensor_difference(a,b):
    """Aggregate finite continuous drift separately from integer or structured mismatches."""
    amounts=[]
    unequal_discrete=0
    exact=0
    def walk(x,y):
        nonlocal exact,unequal_discrete
        if isinstance(x,dict):
            need(isinstance(y,dict) and x.keys()==y.keys(),"execution state keys differ")
            for k in x:
                walk(x[k],y[k])
        elif torch.is_tensor(x):
            need(torch.is_tensor(y) and x.shape==y.shape and x.dtype==y.dtype,"execution state tensor schema differs")
            if torch.equal(x,y):
                exact+=1
            if x.is_floating_point():
                delta=x.double()-y.double()
                need(torch.isfinite(delta).all(),"nonfinite execution-state drift")
                amounts.append((float(delta.abs().max()) if delta.numel() else 0.,float(delta.square().sum()),delta.numel()))
            else:
                unequal_discrete+=int((x!=y).sum())
        else:
            unequal_discrete+=int(x!=y)
    walk(a,b)
    return dict(exact_tensors=exact,float_elements=sum(n for _,_,n in amounts),
                max_abs=max((m for m,_,_ in amounts),default=0.),
                rmse=math.sqrt(sum(s for _,s,_ in amounts)/max(1,sum(n for _,_,n in amounts))),
                unequal_discrete=unequal_discrete)


def authenticate_source(code):
    source_path=HISTORY_RUN/"launch.json"
    check_file(source_path,LAUNCH)
    launch=read(source_path)
    source=launch["code"]
    need(source["commit"]==SOURCE and not source["dirty"] and source["source_hash"]==digest(source["files"]) and
         all(code["files"].get(n)==h for n,h in source["files"].items()) and
         PREPARED_RUN.resolve()==Path(launch["prepared"]).resolve(),"frozen producer source and prepared location")
    return launch


def lane_identity(code, seed, phase, source_sha, approval, environment):
    return dict(protocol=PROTOCOL,code=code["commit"],launch=LAUNCH,prepared=PREPARED,seed=seed,phase=phase,
                source_sha256=source_sha,approved_replay_sha256=approval,environment=environment)


def read_origin(launch, items, seed, start):
    source=launch["code"]
    case=select_case(launch,source,EXPECTED,"x_residual","primary_only",seed)
    pins=read(PINS)
    review=audit_case(HISTORY_RUN,launch,case,source,items,pins[str(seed)],DEVICE)
    folder=HISTORY_RUN/"cases"/case["name"]
    name=f"state-{start:06d}.pt"
    review_file=HISTORY_RUN/"reviews"/(case["name"]+".json")
    check_file(review_file,pins[str(seed)])
    archived=read(review_file)["artifacts"]
    check_file(folder/name,archived[name])
    state=weights(folder/name)
    old=case["settings"]
    if start==EARLY:
        raw=f"raw-validation-{EARLY:06d}.pt"
        check_file(folder/raw,archived[raw])
        expect=identity(old,launch["provenance"],source,DEVICE)
        short=make_extension(old,490)
        short_identity=identity(short,launch["provenance"],source,DEVICE)
        need(state["identity"]==expect and state["start_code"]==source and
             state["trace"]==read(folder/"trace.json")[:EARLY] and
             state["history"]==read(folder/"history.json")[:50],"archived step 1473 is not the original prefix")
        check_payload(dict(state,identity=short_identity),short_identity)
        need(state["state_fingerprints"]["model"]==_tree_fingerprint(weights(folder/raw)),"early raw state differs")
        restore_qualification(state,old,items,DEVICE)
        rng_probe(state["rng"],DEVICE)
    return case,review,state,archived[name]


def replay_receipt(origin, packet, early_sha, device):
    case, historical, target, target_sha=origin
    need(packet["cursor"]==START and packet["endpoint"]["step"]==START,"replay incomplete")
    need([r["dataset"] for r in packet["trace"]]==[r["dataset"] for r in target["trace"]]
         and packet["trace"][:EARLY]==target["trace"][:EARLY]
         and packet["history"][:-1]==target["history"][:-1],"replay task/validation prefix")
    old, new=target["trace"][EARLY:],packet["trace"][EARLY:]
    need(len(new)==len(old)==30,"one registered replay")
    for a,b in zip(old,new,strict=True):
        keys=("dataset","epoch","step","learning_rates","supervision_policy","inactive_auxiliary_changed_elements")
        need(all(a[k]==b[k] for k in keys),"replay step ledger differs")
    model=tensor_difference(target["model"],packet["model"])
    a,b=target["optimizer"],packet["optimizer"]
    need(a["param_groups"]==b["param_groups"] and a["state"].keys()==b["state"].keys() and
         all(torch.equal(a["state"][k]["step"],b["state"][k]["step"]) for k in a["state"]),"replay Adam groups or clock changed")
    adam=tensor_difference(a["state"],b["state"])
    s,t=target["scheduler"],packet["scheduler"]
    need({k:v for k,v in s.items() if k!="best"}=={k:v for k,v in t.items() if k!="best"},"replay scheduler structure changed")
    need(model["unequal_discrete"]==adam["unequal_discrete"]==0,"discrete model or optimizer changed")
    need(set(target["rng"])==set(packet["rng"]),"replay RNG membership")
    rng=rng_probe(packet["rng"],device)
    best=packet["endpoint"]["calibrated"]
    return dict(seed=case["seed"],step_range=[EARLY,START],updates=len(new),archived_early_sha256=early_sha,
                historical_target_sha256=target_sha,schedule_sha256=historical["historical_schedule_sha256"],
                finite_state=True,model_difference=model,optimizer_difference=adam,
                scheduler_best_diff=t["best"]-s["best"],nll_diff=packet["history"][-1]["val_loss"]-target["history"][-1]["val_loss"],
                macro_oa_delta_pp=100*(packet["history"][-1]["macro_oa"]-target["history"][-1]["macro_oa"]),
                max_step_loss_abs_delta=max(abs(x["loss"]["total"]-y["loss"]["total"]) for x,y in zip(old,new,strict=True)),
                task_order=[[r["step"],r["dataset"]] for r in new],calibrated_model_difference=tensor_difference(target["best_model"],best),
                state_exact={k:_tree_fingerprint(packet[k])==_tree_fingerprint(target[k]) for k in STATE_KEYS},
                rng_equal={k:_tree_fingerprint(target["rng"][k])==v for k,v in rng["state_hashes"].items()},
                train_seconds=packet["train_seconds"],validation_seconds=packet["validation_seconds"],structural_pass=True)


def checked_approval(root, code, approval):
    approval_path=root/"replay-review.json"
    check_file(approval_path,approval)
    replay=read(approval_path)
    need(replay["code"]==code["commit"] and replay["launch"]==LAUNCH and replay["prepared"]==PREPARED and
         replay["seeds"]==list(SEEDS) and replay["replay_updates"]==90,"approval does not cover all three cases")
    need(set(replay["cases"])=={str(s) for s in SEEDS},"approval completeness")
    for seed in SEEDS:
        folder=root/"replay"/str(seed)
        record=replay["cases"][str(seed)]
        check_file(folder/PACKET,record["packet_sha256"])
        need(record["receipt"]["seed"]==seed and record["receipt"]["structural_pass"] and
             record["receipt"]["updates"]==30,"unqualified replay case")
    return replay


def evaluate_fixed(packet, old, items, origin, device):
    """Rehydrate the calibrated state inside the explicitly frozen final validation packet."""
    case, historical, source, _=origin
    need(packet["cursor"]==END and packet["endpoint"]["step"]==END,"never substitute a best checkpoint for 1803")
    endpoint=packet["endpoint"]
    raw=endpoint["raw_archive"].numpy().tobytes()
    raw_sha=sha256(raw).hexdigest()
    need(raw_sha==endpoint["calibration"]["source_checkpoint_sha256"],"fixed endpoint raw archive changed")
    need(_tree_fingerprint(torch.load(BytesIO(raw),weights_only=True,map_location="cpu"))==
         _tree_fingerprint(packet["model"]),"fixed endpoint raw state differs from trained state")
    rt=SupervisionRuntime("x_residual","primary_only")
    config=ResearchConfig.from_dict(old["config"])
    model=rt.build_model(config,{n:items[n]["class_num"] for n in NAMES}).to(device)
    model.load_state_dict(endpoint["calibrated"],strict=True)
    model.training_config={"bn_calibration":endpoint["calibration"]}
    model.eval()
    from joint_calibrated_selection import observations
    verify_calibration_binding(model,observations(items),context=CONTEXT,source_checkpoint_sha256=raw_sha)
    moved={n:{k:(v.to(device) if torch.is_tensor(v) else v) for k,v in i.items()} for n,i in items.items()}
    started=perf_counter()
    _, first=rt.validation_snapshot(model,moved)
    _, second=rt.validation_snapshot(model,moved)
    eval_seconds=perf_counter()-started
    stability=saved_comparison(items,first,second)
    context=saved_comparison(items,endpoint["training_probabilities"],first)
    need(all(stability[n][r]["decision_changes"]==0 for n in NAMES for r in ("train","val")),
         "under NUM-2, two fixed-endpoint replays changed decisions")
    folder=HISTORY_RUN/"cases"/case["name"]
    pins=historical["input_artifacts"]
    original=rt.load_selected(folder/"primary.pt",items,folder/RAW_FINAL,device=device)
    started=perf_counter()
    _,historical_replay=rt.validation_snapshot(original,moved)
    base_eval_seconds=perf_counter()-started
    source_stability=saved_comparison(items,source["best_probabilities"],historical_replay)
    need(all(source_stability[n][r]["decision_changes"]==0 for n in NAMES for r in ("train","val")),
         "historical NUM-2 decisions changed")
    endpoint_rows={}
    for arm,probs in (("step1503",source["best_probabilities"]),("step1803",first)):
        endpoint_rows[arm]={n:{r:metrics(confusion(items[n],r,probs[n][r]["fused"])) for r in ("train","val")} for n in NAMES}
    for n,h in pins.items():
        check_file(folder/n,h)
    training_trace=dict(
        task_counts=dict(Counter(r["dataset"] for r in packet["trace"][START:])),
        stop_step=packet["cursor"],first_step=packet["trace"][START]["step"],
        lr_at_first=packet["trace"][START]["learning_rates"],lr_at_last=packet["trace"][-1]["learning_rates"],
        validation=[{k:r[k] for k in ("step","macro_oa","val_loss")} for r in packet["history"] if r["step"]>START],
        first_maximum=max(packet["history"],key=lambda r:r["macro_oa"])["step"],
        train_seconds=packet["train_seconds"],validation_seconds=packet["validation_seconds"],invocations=packet["invocations"])
    decisions={arm:{n:probs[n]["val"]["fused"].argmax(1) for n in NAMES}
               for arm,probs in (("step1503",source["best_probabilities"]),("step1803",first))}
    training_env={k:v for k,v in packet["identity"]["environment"].items() if k!="physical_uuid"}
    row=dict(seed=case["seed"],**endpoint_rows,stability=stability,training_to_eval_drift=context,
                source_stability=source_stability,train_readout=training_trace,source_sha256=origin[-1],
                fixed_calibrated_sha256=_tree_fingerprint(endpoint["calibrated"]),fixed_raw_sha256=raw_sha,
                validated_source_forward_seconds=base_eval_seconds,two_target_forward_seconds=eval_seconds,
                source_forwards=3,target_repeat_forwards=6,training_updates_in_analysis=0,training_environment=training_env)
    return row,decisions


def command():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("replay","review","extend","evaluate"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--expected-commit",required=True)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--stop-after",type=int)
    p.add_argument("--approved-replay-sha256")
    args=p.parse_args()
    code=code_snapshot()
    need(training_container_kind()=="lxc" and code["commit"]==args.expected_commit and not code["dirty"],
         "clean expected checkout on the authorized LXC")
    env=original_environment(args.action=="evaluate")
    root=args.root.resolve(strict=True)
    need(root.parent==ARCHIVE_BASE and root.name.startswith("m4s2-budget-real-20261204") and
         root not in (HISTORY_RUN,PREPARED_RUN) and not root.is_relative_to(ROOT),"persistent isolated run required")
    if args.action in ("replay","extend"):
        need(args.seed in SEEDS,"one registered seed required")
    else:
        need(args.seed is None and args.stop_after is None and not args.resume,"read-only training-input analysis")
    approved=None
    if args.action in ("extend","evaluate"):
        need(args.approved_replay_sha256 is not None,"supply the SHA of the reviewed three-seed replay")
        approved=checked_approval(root,code,args.approved_replay_sha256)
    else:
        need(args.approved_replay_sha256 is None,"approval applies to the extension only")
    launch=authenticate_source(code)
    items=development_items(PREPARED_RUN)
    need(graph_binding(items)==launch["provenance"]["m4_graph_binding"],"frozen graph identity")
    if args.action in ("replay","extend"):
        replay=args.action=="replay"
        start=EARLY if replay else START
        case,_,state,state_sha=read_origin(launch,items,args.seed,start)
        old=case["settings"]
        settings=old if replay else make_extension(old,600)
        if not replay:
            need(approved["cases"][str(args.seed)]["receipt"]["historical_target_sha256"]==state_sha,
                 "extension must fork the reviewed original 1503")
            _,tail,validation=extension_schedule(old,settings)
            need(len(tail)==300 and validation==list(range(1533,1804,30)),"registered extension schedule")
        lane=lane_identity(code,args.seed,args.action,state_sha,args.approved_replay_sha256,env)
        print({"start":start,"target":settings["optimizer_steps"],
               "environment":{k:v for k,v in env.items() if k!="physical_uuid"}},flush=True)
        used=run_lane(root/args.action/str(args.seed),lane,settings,items,state,DEVICE,
                      resume=args.resume,stop_after=args.stop_after)
        print(f"optimizer_updates_committed_this_call={used}",flush=True)
    elif args.action=="review":
        cases={}
        for seed in SEEDS:
            origin=read_origin(launch,items,seed,START)
            case,_,_,early_sha=read_origin(launch,items,seed,EARLY)
            folder=root/"replay"/str(seed)
            with owned_lane(folder,create=False):
                packet_sha=hash_file(folder/PACKET)
                training_env=weights(folder/PACKET)["identity"]["environment"]
                packet=load_committed(folder,lane_identity(code,seed,"replay",early_sha,None,training_env),case["settings"])
            receipt=replay_receipt(origin,packet,early_sha,DEVICE)
            comparisons=saved_comparison(items,origin[2]["best_probabilities"],packet["endpoint"]["training_probabilities"])
            receipt["decisions"]=comparisons
            receipt["decision_changes"]=sum(v["decision_changes"] for x in comparisons.values() for v in x.values())
            cases[str(seed)]=dict(packet_sha256=packet_sha,receipt=receipt,
                                 environment={k:v for k,v in training_env.items() if k!="physical_uuid"})
        result=dict(code=code["commit"],launch=LAUNCH,prepared=PREPARED,seeds=list(SEEDS),replay_updates=90,cases=cases,
                    test_labels_read=0,query_labels_read=0)
        path=root/"replay-review.json"
        if path.exists():
            need(read(path)==result,"existing review artifact differs")
        else:
            write_json(path,result)
        print(f"replay_review_sha256={hash_file(path)}",flush=True)
    else:
        path=root/"fixed-endpoints.json"
        need(not path.exists(),"fixed endpoint result already published")
        private=root/"private-eval"
        private.mkdir(mode=0o700,exist_ok=True)
        rows=[]
        for seed in SEEDS:
            origin=read_origin(launch,items,seed,START)
            old=origin[0]["settings"]
            folder=root/"extend"/str(seed)
            with owned_lane(folder,create=False):
                packet_path=folder/PACKET
                serialized=weights(packet_path)
                training_env=serialized["identity"]["environment"]
                packet=load_committed(folder,lane_identity(code,seed,"extend",origin[-1],args.approved_replay_sha256,
                                                            training_env),make_extension(old,600))
                trained_sha=hash_file(packet_path)
            reference=origin[2]
            need(packet["trace"][:START]==reference["trace"] and packet["history"][:51]==reference["history"],
                 "extension lost the original frozen 1503 trajectory")
            row,decisions=evaluate_fixed(packet,old,items,origin,DEVICE)
            row["committed_training_sha256"]=trained_sha
            private_path=private/f"{seed}.pt"
            _atomic_torch_save(decisions,private_path)
            row["decision_packet_sha256"]=hash_file(private_path)
            rows.append(row)
        fused=[dict(seed=r["seed"],**{a:{n:r[a][n]["val"] for n in NAMES} for a in ("step1503","step1803")}) for r in rows]
        result=dict(code=code["commit"],launch=LAUNCH,prepared=PREPARED,review_sha256=args.approved_replay_sha256,
                    rows=rows,train_counts=launch["train_class_counts"],decision=fixed_endpoint_decision(fused,launch["train_class_counts"]),
                    historical_replay_updates=90,extension_updates=900,optimizer_steps_per_arm=[1503,1803],
                    inference_forwards_per_scene_per_arm=1,eval_environment={k:v for k,v in env.items() if k!="physical_uuid"},
                    test_labels_read=0,query_labels_read=0)
        write_json(path,result)
        print(f"fixed_endpoints_sha256={hash_file(path)}",flush=True)
    check_file(HISTORY_RUN/"launch.json",LAUNCH)
    check_file(PREPARED_RUN/"manifest.json",PREPARED)
    require_frozen_code(code)


if __name__=="__main__":
    command()
