"""Dispatch an approved WP08 seed on one physical device for all five arms."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import torch

from evaluation.frozen_training_stages import file_pin, json_pin, pinned
from research_runtime import external_directory
from transfer import native_live_pair as design, native_live_pair_execution as run
from transfer import registered_development as dev
from transfer.p4_runtime_device import CPU, CUDA_FP64_WEIGHT, UUID, WORKSPACE, ResourceUnavailable, lease
from transfer.wp_paired_structure_run import write_once


QUEUE = "wp08_seed_pair_queue_v2"


def qualify(root, out, code, devices):
    from transfer import native_live_pair_fixture as fixture

    root,out=map(external_directory,(root,out))
    if not out.is_relative_to(root) or len(devices)!=2 or len(set(devices))!=2 or not all(UUID.fullmatch(x) for x in devices):
        raise ValueError("Synthetic qualification requires two distinct physical devices")
    out.mkdir()
    fixture.init(out/"fixture")
    proposal=design.prepare(root,out/"proposal.json",code,fixture=out/"fixture")
    plan=json_pin(root,proposal)
    cases=[]
    for i,(scene,seed) in enumerate(fixture.SCENE_SEEDS.items()):
        uuid=devices[i] if i<2 else None
        destination=out/scene
        approve=dict(schema=design.ENGINEERING_RELEASE,decision="approved",proposal=proposal,
            producer=code["commit"],source_hash=code["source_hash"],destination=str(destination),scene=scene,seed=seed,
            arms=list(design.ARMS),updates=len(design.ARMS)*plan["scopes"][scene]["steps"],physical_uuid=uuid,
            protocol=CPU if uuid is None else CUDA_FP64_WEIGHT,training_route="durable_queue",
            resource_policy="physical_lock_and_telemetry",raw_gt_authorized=False,query_authorized=False)
        pin=dev._json_new(out/f"scope-{scene}.json",approve)
        cases.append(dict(scene=scene,seed=seed,destination=str(destination),approval=pin))
    return dev._json_new(out/"queue.json",dict(schema=QUEUE,proposal=proposal,cases=cases,oom_case="paviaU/64"))


def load(root, queue, code):
    root=external_directory(root)
    data=json_pin(root,queue)
    if set(data)!={"schema","proposal","cases","oom_case"} or data["schema"]!=QUEUE or not data["cases"]:
        raise ValueError("Invalid WP08 paired queue manifest")
    ids,folders=set(),[]
    members={}
    scopes={}
    for row in data["cases"]:
        if set(row)!={"scene","seed","destination","approval"}:
            raise ValueError("Invalid WP08 queue entry")
        scene,seed,destination,approval=(row[k] for k in ("scene","seed","destination","approval"))
        _,folder,scope,token=run._scope(root,destination,data["proposal"],approval,code,scene,seed)
        key=f"{scene}/{seed}"
        if key in ids or any(folder==x or folder in x.parents or x in folder.parents for x in folders):
            raise ValueError("Duplicate or overlapping WP08 pair")
        ids.add(key)
        folders.append(folder)
        members[key]=row
        scopes[key]=(scope,token,folder)
    if data["oom_case"] is not None and (data["oom_case"] not in scopes or any(
            scope["engineering_fixture"] is None for scope,_,_ in scopes.values())):
        raise ValueError("OOM injection must be limited to a separate engineering queue")
    return root,data,members,scopes


def worker(root, queue, code, key):
    root,data,members,scopes=load(root,queue,code)
    scope,token,folder=scopes[key]
    scene,seed,approval=(members[key][k] for k in ("scene","seed","approval"))
    pair=(root,folder,data["proposal"],approval,code,scene,seed)
    folder.mkdir(parents=True,exist_ok=True)
    with lease(folder/".paired-worker.lock"):
        accepted=folder/"accepted.json"
        if accepted.is_file():
            pin=file_pin(accepted)
            saved=json_pin(root,pin)
            observation=json_pin(root,saved["audit"])
            if (saved["queue"]!=queue or saved["case"]!=key or saved["device"]!=token["physical_uuid"]
                    or observation["actual_updates"]!=token["updates"] or observation["proposal"]!=data["proposal"]
                    or set(observation["arms"])!=set(design.ARMS)):
                raise ValueError("Accepted paired receipt differs")
            for arm in observation["arms"].values():
                for artifact in (arm["registration"],arm["completed"],*arm["lineage"]):
                    pinned(root,artifact)
            return dict(status="accepted",updates=0,receipt=pin)
        total=0
        try:
            for arm in design.ARMS:
                for phase in ("prefix","resume","completed"):
                    observed=run.stage(*pair,arm,phase,inject_oom=key==data["oom_case"] and arm=="joint_remote" and phase=="resume")
                    total+=observed["updates"]
                    if observed["status"]!="complete":
                        return dict(observed,updates=total)
            audit=run.audit(*pair)
        except ResourceUnavailable as error:
            return dict(status="waiting_lease",updates=total,reason=str(error))
        except torch.OutOfMemoryError:
            return dict(status="waiting_oom",updates=total,reason="Allocation failed before committing the next interval")
        receipt=write_once(root,accepted,dict(queue=queue,case=key,audit=audit,device=token["physical_uuid"],
            optimizer_updates=token["updates"],real_updates=0 if scope["engineering_fixture"] is not None else token["updates"]))
        return dict(status="accepted",updates=total,receipt=receipt)


def queue_run(root, queue, code, workers):
    root,data,_,scopes=load(root,queue,code)
    if not 1<=workers<=8:
        raise ValueError("Use a bounded number of paired queue workers")
    logdir=Path(queue["path"]).parent/"wp08-queue-logs"
    logdir.mkdir(exist_ok=True)
    cwd=Path(__file__).resolve().parents[1]
    lanes=defaultdict(list)
    for key,(_,token,_) in scopes.items():
        lanes[token["physical_uuid"]].append(key)

    def execute(lane):
        uuid,cases=lane
        results={}
        for key in cases:
            log=logdir/f"{key.replace('/','-')}-{uuid4().hex[:12]}.log"
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid or "",CUBLAS_WORKSPACE_CONFIG=WORKSPACE,
                OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
            command=[sys.executable,"-B","scripts/run_native_support.py","--expected-commit",code["commit"],
                "pair-worker","--runs",str(root),"--queue",queue["path"],queue["sha256"],"--case",key]
            with log.open("xb") as stream:
                result=subprocess.run(command,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"WP08 worker failed. See {log}")
            report=json.loads(log.read_text().splitlines()[-1])
            results[key]=report
            if report["status"]!="accepted":
                break
        return results

    with lease(logdir/".queue.lock"), ThreadPoolExecutor(max_workers=workers) as pool:
        rows={case:row for group in pool.map(execute,lanes.items()) for case,row in group.items()}
    return dict(status="complete" if len(rows)==len(scopes) and all(
        row["status"]=="accepted" for row in rows.values()) else "waiting",
        cases=rows,updates=sum(row["updates"] for row in rows.values()))
