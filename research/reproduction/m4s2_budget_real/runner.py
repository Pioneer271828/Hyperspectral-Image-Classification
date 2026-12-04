"""Explicit fixed-endpoint continuation with one durable commit per optimizer step."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import torch

from joint_baseline import NAMES
from joint_calibrated_selection import validation_candidate
from joint_supervision import SupervisionRuntime
from joint_training import _restore_rng, _rng_state, _tree_fingerprint, schedule_for, validation_epochs
from model.research_config import ResearchConfig
from research_runtime import hash_file
from research.reproduction.m4s2_average.evaluate import need, weights


STATE_KEYS = ("model", "optimizer", "scheduler", "rng")
PACKET = "committed.pt"


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(folder, packet):
    """The replacement is the commit point. Recovery ignores unfinished temp files."""
    path = folder / PACKET
    temp = None
    try:
        with NamedTemporaryFile(dir=folder, prefix=".pending-", delete=False) as stream:
            temp = Path(stream.name)
            torch.save(pack_state(packet), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        sync_directory(folder)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def pack_state(packet):
    fields = {key: packet[key] for key in (*STATE_KEYS, "trace", "history", "endpoint", "identity",
                                           "cursor", "train_seconds", "validation_seconds", "invocations")}
    return dict(fields, fingerprint=_tree_fingerprint(fields))


@contextmanager
def owned_lane(folder, create):
    if create:
        folder.mkdir(mode=0o700)
        sync_directory(folder.parent)
    need(folder.is_dir() and not folder.is_symlink(), "owned lane directory required")
    path = folder / ".lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_trajectory(packet, settings):
    schedule = schedule_for(settings)
    cursor = packet["cursor"]
    need(type(cursor) is int and 0 < cursor <= len(schedule), "committed cursor outside budget")
    width = settings["steps_per_epoch"]
    expected = [(i+1, i//width, task) for i,task in enumerate(schedule[:cursor])]
    need([(r["step"],r["epoch"],r["dataset"]) for r in packet["trace"]]==expected,"task trajectory changed")
    expected = [(e,(e+1)*width) for e in validation_epochs(settings) if (e+1)*width<=cursor]
    need([(r["epoch"],r["step"]) for r in packet["history"]]==expected and
         all(math.isfinite(r["val_loss"]) and math.isfinite(r["macro_oa"]) for r in packet["history"]),
         "validation trajectory changed")
    return schedule


def load_committed(folder, lane, settings):
    path = folder / PACKET
    need(path.is_file() and not path.is_symlink(), "missing committed state; inspect the lane before resuming")
    packet = weights(path)
    checksum = packet.pop("fingerprint")
    need(_tree_fingerprint(packet)==checksum and packet["identity"]==lane, "committed state or lane identity changed")
    check_trajectory(packet, settings)
    return packet


def restore(packet, settings, items, runtime, device):
    runtime.validate(settings)
    config = ResearchConfig.from_dict(settings["config"])
    model = runtime.build_model(config, {n:items[n]["class_num"] for n in NAMES}).to(device)
    heads = list(model.heads.parameters())+list(model.hgnn_heads.parameters())+list(model.cnn_heads.parameters())
    optimizer = torch.optim.Adam([{"params":model.backbone.parameters(),"lr":config.training.lr},
                                  {"params":heads,"lr":config.training.head_lr}],
                                 weight_decay=config.training.weight_decay)
    groups = [id(p) for group in optimizer.param_groups for p in group["params"]]
    need(len(set(groups))==len(groups) and set(groups)=={id(p) for p in model.parameters() if p.requires_grad},
         "changed optimizer registration")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",
                factor=settings["scheduler"]["factor"],patience=settings["scheduler"]["patience"],
                threshold=settings["scheduler"]["threshold"],threshold_mode="rel")
    model.load_state_dict(packet["model"],strict=True)
    optimizer.load_state_dict(packet["optimizer"])
    scheduler.load_state_dict(packet["scheduler"])
    _restore_rng(packet["rng"],device)
    got = (model.state_dict(),optimizer.state_dict(),scheduler.state_dict(),_rng_state(device))
    need(all(_tree_fingerprint(a)==_tree_fingerprint(packet[k]) for k,a in zip(STATE_KEYS,got,strict=True)),
         "execution state changed after load")
    return config, model, optimizer, scheduler


def score_at_validation(model, runtime, moved, folder, step, freeze):
    model.eval()
    with TemporaryDirectory(prefix=".calibration-", dir=folder) as tmp:
        raw = Path(tmp)/"raw.pt"
        candidate, calibration = validation_candidate(model,moved,raw)
        metric, probabilities = runtime.validation_snapshot(candidate,moved)
        endpoint = None
        if freeze:
            endpoint = dict(step=step, calibration=calibration,
                            calibrated={n:t.detach().cpu().clone() for n,t in candidate.state_dict().items()},
                            raw_archive=torch.frombuffer(bytearray(raw.read_bytes()), dtype=torch.uint8),
                            training_probabilities=probabilities)
    return metric, endpoint


def run_lane(folder, lane, settings, items, initial, device, *, resume=False, stop_after=None, runtime=None):
    """Apply exactly admitted steps. Stop or analysis errors leave committed work available."""
    runtime = runtime or SupervisionRuntime("x_residual","primary_only")
    need(tuple(items)==NAMES and not any(k.startswith(("test_","query_")) for item in items.values() for k in item),
         "expected development train/val inputs")
    limit = settings["optimizer_steps"]
    stop = limit if stop_after is None else stop_after
    need(type(stop) is int and initial["cursor"] < stop <= limit, "stop cursor outside lane")
    with owned_lane(folder, create=not resume):
        if resume:
            packet = load_committed(folder,lane,settings)
        else:
            packet = dict(deepcopy(initial),identity=lane,endpoint=None,train_seconds=0.,validation_seconds=0.,
                          invocations=0)
            check_trajectory(packet,settings)
            publish(folder,packet)
        begin = packet["cursor"]
        if begin==limit:
            need(packet["endpoint"]["step"]==limit,"missing fixed endpoint")
            return 0
        if begin==stop:
            return 0
        need(begin<stop,"stop cursor precedes latest commit")
        schedule=check_trajectory(packet,settings)
        width=settings["steps_per_epoch"]
        epochs=set(validation_epochs(settings))
        moved={n:{k:(v.to(device) if torch.is_tensor(v) else v) for k,v in i.items()} for n,i in items.items()}
        config,model,optimizer,scheduler=restore(packet,settings,items,runtime,device)
        packet["invocations"] += 1
        for index in range(begin,stop):
            step,epoch,task=index+1,index//width,schedule[index]
            started=perf_counter()
            row=runtime.train_step(model,optimizer,task,moved[task],config)
            if device.type=="cuda":
                torch.cuda.synchronize(device)
            packet["train_seconds"]+=perf_counter()-started
            need(row["dataset"]==task and all(math.isfinite(v) for v in row["loss"].values())
                 and all(math.isfinite(v) for v in row["gradient_norms"].values()),"invalid training trace")
            packet["trace"].append(dict(row,step=step,epoch=epoch))
            if step%width==0 and epoch in epochs:
                started=perf_counter()
                metric,endpoint=score_at_validation(model,runtime,moved,folder,step,step==limit)
                scheduler.step(metric["val_loss"])
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                packet["validation_seconds"]+=perf_counter()-started
                packet["history"].append(dict(metric,step=step,epoch=epoch))
                packet["endpoint"]=endpoint
            packet.update(cursor=step,model=model.state_dict(),optimizer=optimizer.state_dict(),
                          scheduler=scheduler.state_dict(),rng=_rng_state(device))
            if step==limit:
                need(packet["endpoint"] is not None and packet["endpoint"]["step"]==step,"missing fixed endpoint")
            publish(folder,packet)
            if step%width==0 and epoch in epochs:
                print(f"committed_step={step} dataset_counts={dict(Counter(schedule[begin:step]))}",flush=True)
    return stop-begin
