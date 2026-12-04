"""Read-only qualification of the three registered raw CUDA states. There is no training command."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import torch

from joint_baseline import NAMES
from joint_supervision_study import EXPECTED, select_case
from joint_training import _tree_fingerprint
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code, tensor_hash, write_json
from scripts.train_joint_m4 import graph_binding
from transfer.container_runtime import training_container_kind
from research.reproduction.m4s2_average.evaluate import (
    LAUNCH, PREPARED, RAW_FINAL, SEEDS, SOURCE, check_file, confusion, development_items, metrics, need, read, weights,
)
from research.reproduction.m4s2_continuation.checkpoint import (
    END, START, check_payload, extension_schedule, identity, make_extension, restore_qualification, rng_probe,
)

PINS = Path(__file__).parents[1]/"m4s2_average/review-pins.json"


def audit_case(batch,launch,case,source,items,review_pin,device):
    folder = batch/"cases"/case["name"]
    need(not folder.is_symlink() and folder.resolve()==Path(case["out"]).resolve(),"archived case path")
    review_file = batch/"reviews"/(case["name"]+".json")
    check_file(review_file,review_pin)
    review = read(review_file)
    need(review["name"]==case["name"] and review["code"]==source and
         review["updates"]==review["selected_step"]==START and review["test_scoring"] is False,"frozen review")
    names = ("identity.json","progress.json","result.json","trace.json","history.json","state-001503.pt",
             RAW_FINAL,"last.pt","last.pt.json","primary.pt","primary.pt.json","selected-probabilities.pt")
    pins = {n:review["artifacts"][n] for n in names}
    for n,h in pins.items():
        check_file(folder/n,h)
    old = case["settings"]
    progress,result = (read(folder/n) for n in ("progress.json","result.json"))
    state_name = f"state-{START:06d}.pt"
    need(progress["status"]==result["status"]=="completed" and progress["state_file"]==state_name and
         progress["cursor"]==progress["best_step"]==result["optimizer_steps"]==result["selected_step"]==START
         and progress["state_sha256"]==pins[state_name] and result["start_code"]==source
         and result["test_scoring"] is False,"completed historical cursor")
    expected = identity(old,launch["provenance"],source,device)
    need(read(folder/"identity.json")==result["identity"]==expected and result["settings"]==old,"source identity")
    state = weights(folder/state_name)
    prefix = check_payload(state,expected)
    expanded = make_extension(old,600)
    old_schedule,tail,events = extension_schedule(old,expanded)
    need(old_schedule==prefix and len(tail)==END-START and events==list(range(1533,1804,30)),"registered budget")
    need(state["start_code"]==source and state["trace"]==read(folder/"trace.json") and
         state["history"]==read(folder/"history.json") and state["best_score"]==progress["best_score"] and
         result["schedule_sha256"]==digest(prefix) and result["per_dataset_updates"]==dict(Counter(prefix)),
         "trace, validation history or source changed")
    raw = state["state_fingerprints"]["model"]
    need(raw==_tree_fingerprint(weights(folder/RAW_FINAL))==_tree_fingerprint(weights(folder/"last.pt"))
         ==result["last_model_fingerprint"], "raw training model and last artifact differ")
    best_sha = _tree_fingerprint(weights(folder/"primary.pt"))
    meta,best_meta = (read(folder/name)["training_config"] for name in ("last.pt.json","primary.pt.json"))
    calib = state["best_calibration"]
    need(best_sha==_tree_fingerprint(state["best_model"]) and
         calib["source_checkpoint_sha256"]==pins[RAW_FINAL] and best_meta["bn_calibration"]==calib
         and not (folder/"last.pt").is_symlink(),"calibrated model identity")
    for m in (meta,best_meta):
        need(m["training_code"]==source and m["checkpoint_optimizer_step"]==START and
             m["provenance"]==launch["provenance"] and m["research_config"]==old["config"],"archived model metadata")
    saved = weights(folder/"selected-probabilities.pt")
    need(_tree_fingerprint(saved)==_tree_fingerprint(state["best_probabilities"]), "archived selected predictions")
    historical = {}
    role_receipts = {}
    for n,item in items.items():
        historical[n] = {}
        roles = {}
        for phase in ("train","val"):
            need(set(saved[n][phase])=={"fused"},"archived primary head")
            table = metrics(confusion(item,phase,saved[n][phase]["fused"]))
            original = result["selected_validation"]["metrics"][n][phase]["fused"]
            need(table["confusion"]==original["confusion"],"historical decisions and role order")
            if phase=="train":
                need(table["support"]==launch["train_class_counts"][n],"training class counts")
            historical[n][phase] = table
            labels = item[phase+"_samples_gt"].reshape(-1).long()
            ids = (labels>0).nonzero().flatten()
            roles[phase] = dict(n=len(ids),ids_sha256=tensor_hash(ids),labels_sha256=tensor_hash(labels[ids]))
        role_receipts[n] = roles
    restored = restore_qualification(state,old,items,device)
    generators = rng_probe(state["rng"],device)
    for n,h in pins.items():
        check_file(folder/n,h)
    check_file(review_file,review_pin)
    return dict(seed=case["seed"],cursor=START,selected=state["best_step"],original_validation_events=len(state["history"]),
                first_extension_tasks=tail[:3],historical_task_counts=dict(Counter(prefix)),
                extension_task_counts=dict(Counter(tail)),historical_schedule_sha256=digest(prefix),
                extension_tail_sha256=digest(tail),full_schedule_sha256=digest(prefix+tail),next_validation_steps=events,
                state_fingerprints=state["state_fingerprints"],selected_model_sha256=best_sha,
                archived_review_sha256=review_pin,input_artifacts=pins,optimizer=restored,rng=generators,
                role_identity=role_receipts,source_endpoint=historical,verified_read_only=True,
                optimizer_updates=0,real_model_forwards=0,test_labels_read=0,query_labels_read=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit",required=True)
    for key in ("batch","prepared","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    args = parser.parse_args()
    code = code_snapshot()
    need(training_container_kind()=="lxc" and not code["dirty"] and code["commit"]==args.expected_commit,
         "clean registered LXC checkout")
    need(os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8" and torch.cuda.device_count()==1,"CUDA restore context")
    torch.set_num_threads(2)
    device=torch.device("cuda")
    source_path=args.batch/"launch.json"
    check_file(source_path,LAUNCH)
    launch=read(source_path)
    source=launch["code"]
    need(source["commit"]==SOURCE and source["source_hash"]==digest(source["files"]) and not source["dirty"] and
         all(code["files"].get(n)==h for n,h in source["files"].items()) and
         args.prepared.resolve()==Path(launch["prepared"]).resolve(),"frozen production inputs")
    items=development_items(args.prepared)
    need(graph_binding(items)==launch["provenance"]["m4_graph_binding"],"graph identity")
    out=external_directory(args.out)
    need(not any(out.is_relative_to(p.resolve()) for p in (args.batch,args.prepared,Path(launch["data_root"]))),
         "output intersects historical inputs")
    pins=read(PINS)
    rows=[audit_case(args.batch,launch,select_case(launch,source,EXPECTED,"x_residual","primary_only",s),
                     source,items,pins[str(s)],device) for s in SEEDS]
    check_file(source_path,LAUNCH)
    check_file(args.prepared/"manifest.json",PREPARED)
    for n,entry in read(args.prepared/"manifest.json")["datasets"].items():
        check_file(args.prepared/(n+"-prepared.pt"),entry["prepared_sha256"])
    require_frozen_code(code)
    out.mkdir(mode=0o700)
    for row in rows:
        write_json(out/(str(row["seed"])+".json"),row)
    write_json(out/"summary.json",dict(consumer=code["commit"],producer=SOURCE,launch_sha256=LAUNCH,
               prepared_manifest_sha256=PREPARED,seeds=list(SEEDS),qualified=len(rows),planned_budget_per_seed=[START,END],
               torch=str(torch.__version__),cuda=torch.version.cuda,device_kind=torch.cuda.get_device_name(),
               real_optimizer_updates=0,real_model_forwards=0,test_labels_read=0,query_labels_read=0,
               qualification_sha256={str(s):hash_file(out/(str(s)+".json")) for s in SEEDS}))


if __name__=="__main__":
    main()
