"""Qualify and fork a completed raw M4-S2 training state."""
from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch

from joint_baseline import NAMES
from joint_calibrated_selection import first_maximum
from joint_supervision import SupervisionRuntime
from joint_training import (
    _atomic_torch_save, _restore_rng, _rng_state, _tree_fingerprint, schedule_for, validation_epochs,
)
from model.research_config import ResearchConfig, digest
from research_runtime import external_directory, hash_file, write_json
from research.reproduction.m4s2_average.evaluate import SEEDS, check_file, need, read, weights

START = 1503
END = 1803
STATE_KEYS = ("model","optimizer","scheduler")


def identity(settings, provenance, source, device):
    return dict(protocol=settings["protocol"],settings_hash=digest(settings),settings=settings,
                execution_device=str(torch.device(device)),consumer_source_hash=source["source_hash"],
                prepared=provenance,schedule_sha256=digest(schedule_for(settings)))


def make_extension(settings, epochs):
    extended = deepcopy(settings)
    extended["epochs"] = extended["config"]["training"]["epochs"] = epochs
    extended["optimizer_steps"] = (epochs+1) * extended["steps_per_epoch"]
    return extended


def check_payload(state, expected):
    old = expected["settings"]
    schedule = schedule_for(old)
    n = len(schedule)
    history = state["history"]
    need(state["identity"] == expected and state["cursor"] == old["optimizer_steps"] == n, "source identity or cursor")
    need([r["dataset"] for r in state["trace"]] == schedule and
         [r["step"] for r in state["trace"]] == list(range(1,n+1)) and
         [r["epoch"] for r in state["trace"]] == [i//old["steps_per_epoch"] for i in range(n)],
         "historical task prefix")
    epochs = validation_epochs(old)
    need([r["epoch"] for r in history] == epochs and
         [r["step"] for r in history] == [(e+1)*old["steps_per_epoch"] for e in epochs]
         and all(math.isfinite(r["val_loss"]) for r in history), "historical validation cadence")
    best = first_maximum(history)
    need((state["best_step"],state["best_score"]) == (best["step"],best["macro_oa"]), "historical first best")
    fps = {k:_tree_fingerprint(state[k]) for k in STATE_KEYS}
    need(fps==state["state_fingerprints"], "raw model, optimizer or scheduler fingerprint")
    return schedule


def restore_qualification(state, settings, items, device):
    """Build the producer's ordered model, Adam and scheduler and restore without stepping."""
    runtime = SupervisionRuntime("x_residual","primary_only")
    runtime.validate(settings)
    config = ResearchConfig.from_dict(settings["config"])
    model = runtime.build_model(config,{n:items[n]["class_num"] for n in NAMES}).to(device)
    named = {id(p):n for n,p in model.named_parameters() if p.requires_grad}
    backbone = list(model.backbone.parameters())
    heads = [p for name in ("heads","hgnn_heads","cnn_heads") for p in getattr(model,name).parameters()]
    groups = [[named[id(p)] for p in group] for group in (backbone,heads)]
    need(len({n for group in groups for n in group}) == len(named) == sum(map(len,groups)), "optimizer registration")
    beta = dict(factor=settings["scheduler"]["factor"],patience=settings["scheduler"]["patience"],
                threshold=settings["scheduler"]["threshold"],threshold_mode="rel",mode="min")
    adam = torch.optim.Adam([dict(params=backbone,lr=config.training.lr),dict(params=heads,lr=config.training.head_lr)],
                            weight_decay=config.training.weight_decay)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(adam,**beta)
    # Plateau can be independently reconstructed from validation losses; no model or optimizer updates are involved.
    for record in state["history"]:
        plateau.step(record["val_loss"])
    need(_tree_fingerprint(plateau.state_dict())==state["state_fingerprints"]["scheduler"], "scheduler replay from validation history")
    observed = adam.state_dict()["param_groups"]
    archived = state["optimizer"]["param_groups"]
    need(observed==archived,"Adam group order, learning rate or options")
    active = dict(zip([i for group in archived for i in group["params"]],backbone+heads,strict=True))
    names = dict(zip(active,[n for group in groups for n in group],strict=True))
    moments = state["optimizer"]["state"]
    need(set(moments)<=set(active),"unexpected Adam parameter keys")
    # Adam state for a fused head advances only when its own scene is drawn.
    steps = Counter(r["dataset"] for r in state["trace"])
    active_names = {names[i] for i in moments}
    need({n for n in named.values() if n.startswith("heads.") and steps[n.split(".")[1]]} <= active_names
         and not any(n.startswith(("hgnn_heads.","cnn_heads.")) for n in active_names),
         "unexpected active fused or inactive auxiliary Adam state")
    for i, slot in moments.items():
        p, name = active[i], names[i]
        scene = name.split(".")[1] if name.startswith("heads.") else next(
            (n for n in NAMES if f".norms.{n}." in name),None)
        exp = steps[scene] if scene is not None else state["cursor"]
        need(set(slot)=={"step","exp_avg","exp_avg_sq"} and slot["step"].numel()==1 and
             slot["step"].item()==exp and
             all(slot[key].shape==p.shape and slot[key].dtype==p.dtype and torch.isfinite(slot[key]).all()
                 for key in ("exp_avg","exp_avg_sq")) and (slot["exp_avg_sq"]>=0).all(),
             "Adam moment shape, values or step counter")
    model.load_state_dict(state["model"],strict=True)
    adam.load_state_dict(state["optimizer"])
    plateau.load_state_dict(state["scheduler"])
    got = dict(model=model.state_dict(),optimizer=adam.state_dict(),scheduler=plateau.state_dict())
    need({k:_tree_fingerprint(v) for k,v in got.items()}==state["state_fingerprints"], "restored execution state")
    return dict(group_sizes=list(map(len,groups)),group_names_sha256=digest(groups),sets=len(moments),
                inactive_backbone=[n for n in groups[0] if n not in active_names],
                group_hyperparameters=[{k:v for k,v in g.items() if k!="params"} for g in observed],
                learning_rates=[g["lr"] for g in archived],scheduler_last_epoch=plateau.last_epoch,
                scheduler_best=plateau.best,scheduler_bad_epochs=plateau.num_bad_epochs)


def rng_probe(state, device):
    """Round-trip archived generators and test the next draws, then restore caller state."""
    import random
    import numpy as np

    current = _rng_state(device)
    try:
        results = []
        for _ in range(2):
            _restore_rng(state,device)
            got = _rng_state(device)
            need(_tree_fingerprint(got)==_tree_fingerprint(state),"archived RNG round trip")
            record = dict(python=[random.random() for _ in range(4)],numpy=np.random.random(4).tolist(),
                          torch_cpu=torch.rand(4).tolist())
            if device.type=="cuda":
                record["torch_cuda"] = torch.rand(4,device=device).tolist()
            results.append({name:digest(value) for name,value in record.items()})
        need(results[0]==results[1],"archived RNG next draws")
        return dict(state_hashes={k:_tree_fingerprint(v) for k,v in state.items()},probe_hashes=results[0])
    finally:
        _restore_rng(current,device)


def extension_schedule(old, new):
    need(new==make_extension(old,new["epochs"]) and new["epochs"]>old["epochs"], "budget-only extension")
    prefix, full = schedule_for(old), schedule_for(new)
    need(len(prefix)==old["optimizer_steps"] and len(full)==new["optimizer_steps"] and full[:len(prefix)]==prefix,
         "changed schedule prefix")
    earlier = validation_epochs(old)
    later = validation_epochs(new)
    need(later[:len(earlier)]==earlier,"changed historical validation cadence")
    return prefix, full[len(prefix):], [(n+1)*new["steps_per_epoch"] for n in later[len(earlier):]]


def fork_state(state, expected, consumer, extension, raw_selected, raw_sha, target):
    """Publish a private, atomic resume bundle. Neither this helper nor audit runs training."""
    check_payload(state,expected)
    extension_schedule(expected["settings"],extension)
    need(state["best_calibration"]["source_checkpoint_sha256"]==raw_sha, "selected raw state identity")
    check_file(raw_selected,raw_sha)
    target=external_directory(target)
    need(not target.exists(), "fresh fork required")
    need(not target.is_relative_to(raw_selected.resolve().parent), "fork intersects original training artifacts")
    fork_id=identity(extension,expected["prepared"],consumer,expected["execution_device"])
    payload=dict(state,identity=fork_id)
    cursor=state["cursor"]
    state_name=f"state-{cursor:06d}.pt"
    raw_name=f"raw-validation-{state['best_step']:06d}.pt"
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/"resume"
        stage.mkdir(mode=0o700)
        _atomic_torch_save(payload,stage/state_name)
        with raw_selected.open("rb") as src, (stage/raw_name).open("xb") as dst:
            from shutil import copyfileobj
            copyfileobj(src,dst)
        check_file(stage/raw_name,raw_sha)
        write_json(stage/"identity.json",fork_id)
        write_json(stage/"progress.json",dict(cursor=cursor,status="interrupted",state_file=state_name,
            state_sha256=hash_file(stage/state_name),best_step=state["best_step"],best_score=state["best_score"]))
        stage.rename(target)
    return fork_id


def fixed_endpoint_decision(rows, counts):
    """Development-only 1503 vs 1803 fused comparisons in percentage points."""
    need([row["seed"] for row in rows]==list(SEEDS),"three original seeds")
    arms=("step1503","step1803")
    per_scene={}
    gate={}
    for n in NAMES:
        for k in ("oa","aa","recall"):
            need(all(k in row[arm][n] for row in rows for arm in arms),"missing fixed endpoint metric")
        val=[{a:row[a][n] for a in arms} for row in rows]
        need(all(len(v[a]["recall"])==len(counts[n]) for v in val for a in arms),"changed class columns")
        oa=[v[arms[1]]["oa"]-v[arms[0]]["oa"] for v in val]
        aa=[v[arms[1]]["aa"]-v[arms[0]]["aa"] for v in val]
        recall=[[b-a for a,b in zip(v[arms[0]]["recall"],v[arms[1]]["recall"],strict=True)] for v in val]
        per_scene[n]=dict(oa=oa,aa=aa,recall=recall)
        gate[n+"/aa"]=mean(aa)>=-.5-1e-12
        if n=="whu-honghu":
            gate[n+"/oa"]=mean(oa)>=-.5-1e-12
        for k,c in enumerate(counts[n]):
            if c<=25:
                gate[f"{n}/class-{k+1}"]=mean(r[k] for r in recall)>=-2-1e-12
    macro={a:[mean(row[a][n]["oa"] for n in NAMES) for row in rows] for a in arms}
    delta=[b-a for a,b in zip(*macro.values(),strict=True)]
    gate.update(positive_mean=mean(delta)>0,positive_seeds=sum(d>0 for d in delta)>=2)
    return dict(seed_macro_oa=macro,paired_delta_pp=delta,mean_delta_pp=mean(delta),
                sample_sd_pp=stdev(delta),per_scene_deltas_pp=per_scene,gates=gate,admitted=all(gate.values()))
