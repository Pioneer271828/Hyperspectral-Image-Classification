"""Prepare, run and audit the separately authorized WP06 fixed-A2 experiment."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from evaluation.frozen_training_stages import file_pin, json_pin, require
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, require_frozen_code
from scripts.run_native_released_points import arithmetic
from transfer import native_long_run as journal, native_scale_training as training, wp06_released_fixed_masks as masks
from transfer.native_coverage_queue import case_lock
from transfer.wp_paired_structure_run import memory, write_once
from transfer import registered_development as dev


def scope(root,plan,permit,code,group,out):
    out=external_directory(out)
    require(root in out.parents,"WP06 output must be within the separate authorized root")
    return out,masks.approve(root,plan,permit,code,group,out)


def stage(root,plan,permit,code,group,out,arm,norm,phase):
    out,(case,token)=scope(root,plan,permit,code,group,out)
    require(arm in masks.ARMS and norm in masks.NORMS and phase in ("prefix","resume","completed","full")
            and (phase!="full" or token["schema"]==masks.ENGINEERING),"Invalid WP06 stage")
    place=out/norm/arm
    place.parent.mkdir(parents=True,exist_ok=True)
    gpu=token["physical_uuid"]
    with case_lock(place), arithmetic(root,gpu,telemetry_only=bool(gpu)) as execution, journal.drain_on_signal() as drain:
        provider=masks.FixedMaskProvider(root,plan,group,code,arm,norm,permit,out)
        spec=provider.contract(case["scope"]["classes"],case["seed"],arm,1,code["commit"],numeric=execution.numeric)
        registration=write_once(root,place/"registration.json",spec)
        contract=digest(spec)
        stages=journal.checkpoints(root,place,contract,steps=spec["steps"])
        position=stages[-1]["step"] if stages else 0
        require((phase!="resume" or position>=spec["prefix"]) and
                (phase!="completed" or position==spec["steps"]) and (phase!="full" or not stages),"Wrong WP06 stage")
        run=training.Run(spec,code["commit"],execution=execution,released=provider)
        run.timing.update(backward_seconds=0.,adam_seconds=0.)
        def measured(name, operation):
            def call(*args,**kwargs):
                execution.sync()
                begin=perf_counter()
                result=operation(*args,**kwargs)
                execution.sync()
                run.timing[name]+=perf_counter()-begin
                return result
            return call
        started=perf_counter()
        if stages:
            packet=journal.packet(root,stages[-1]["pin"])["training"]
            run.restore(packet,position)
        else:
            initial=dict(run.timing)
            run.start()
            stages.append(journal.append(place,run,None,0,0,contract,initial,"initial",started,cuda_peak=memory(execution)))
        if phase=="completed":
            require(training._exact(packet,run.pack()),"WP06 completed re-entry changed exact continuation")
            receipt=write_once(root,place/"completed.json",dict(registration=registration,checkpoint=stages[-1]["pin"],
                                                                 cursor=position,updates=0))
            return dict(updates=0,cursor=position,receipt=receipt)
        limit=spec["prefix"] if phase=="prefix" else spec["steps"]
        start=position
        while position<limit and drain["requested"] is None:
            left=position
            clock=min(limit,position+16,next(k for k in spec["events"] if k>position))
            began,prior=perf_counter(),dict(run.timing)
            memory(execution,reset=True)
            for event in spec["training"][position:clock]:
                if drain["requested"]:
                    break
                with patch.object(torch.Tensor,"backward",measured("backward_seconds",torch.Tensor.backward)), \
                        patch.object(run.optimizer,"step",measured("adam_seconds",run.optimizer.step)):
                    run.update(event)
                position=event["step"]
            if position==left:
                break
            stages.append(journal.append(place,run,stages[-1]["pin"]["sha256"],left,position,contract,prior,"stage",
                                         began,cuda_peak=memory(execution)))
        provider.bank.verify_authority(provider.bank.pin)
        return dict(updates=position-start,cursor=position)


@torch.no_grad()
def diagnostic(provider, run, events):
    """Report fixed-window direct and all released points under the diagnostic A2."""
    provider.diagnostic=True
    classes=provider.item["scope"]["classes"]
    totals={head:{part:dict(support=np.zeros(classes,dtype=int),correct=np.zeros(classes,dtype=int),
                           margin=np.zeros(classes,dtype=float)) for part in ("all","direct")} for head in masks.HEADS}
    try:
        for event in events:
            actual,labels,points=provider.materialize("devval",event,provider.producer)
            provider.validate_observation(None,actual,labels,points,event)
            q,_,identity=provider._bound(actual,"devval")
            # Use one fixed common receiver set so every arm shares denominators,
            # including the full-graph control.
            receivers={edge//q.region_count for edge in identity["masks"]["important"]}
            row,col=q.Q.indices().tolist()
            touched={i for i,g,w in zip(row,col,q.Q.values().tolist(),strict=True) if w>0 and g in receivers}
            direct=np.asarray([int(i) in touched for i in points.cells],dtype=bool)
            y=np.asarray(labels[:,1],dtype=int)-1
            values,_,_=provider.registered_forward(run.model,actual,"devval",run.execution)
            for head,p in zip(masks.HEADS,values[:3],strict=True):
                rows=p.detach().cpu().numpy()[points.cells]
                correct=(rows.argmax(1)==y).astype(int)
                logs=np.log(np.maximum(rows.astype(np.float64),1e-8))
                truth=logs[np.arange(len(y)),y].copy()
                logs[np.arange(len(y)),y]=-np.inf
                margin=truth-logs.max(axis=1)
                for part,use in (("all",np.ones(len(y),dtype=bool)),("direct",direct)):
                    entry=totals[head][part]
                    np.add.at(entry["support"],y[use],1)
                    np.add.at(entry["correct"],y[use],correct[use])
                    np.add.at(entry["margin"],y[use],margin[use])
    finally:
        provider.diagnostic=False
    return {head:{part:{k:v.tolist() for k,v in entry.items()} for part,entry in stats.items()}
            for head,stats in totals.items()}


@torch.no_grad()
def audit(root,plan,permit,code,group,out):
    from transfer.g3_training import state_hash

    out,(case,token)=scope(root,plan,permit,code,group,out)
    results={}
    started=perf_counter()
    for norm in masks.NORMS:
        results[norm]={}
        for arm in masks.ARMS:
            place=out/norm/arm
            provider=masks.FixedMaskProvider(root,plan,group,code,arm,norm,permit,out)
            gpu=token["physical_uuid"]
            with arithmetic(root,gpu,telemetry_only=bool(gpu)) as numeric:
                spec=provider.contract(case["scope"]["classes"],case["seed"],arm,1,code["commit"],numeric=numeric.numeric)
                registration=file_pin(place/"registration.json")
                require(json_pin(root,registration)==spec,"WP06 registration was changed")
                rows=journal.checkpoints(root,place,digest(spec),steps=spec["steps"],read_all=True)
                completed=json_pin(root,file_pin(place/"completed.json"))
                require(completed==dict(registration=registration,checkpoint=rows[-1]["pin"],
                                        cursor=spec["steps"],updates=0),"WP06 completion differs")
                packet=rows[-1]["item"]["training"]
                run=training.Run(spec,code["commit"],execution=numeric,released=provider)
                run.restore(packet,spec["steps"])
                endpoints={}
                for label,weights,step in (("selected",packet["selected"]["state"],packet["selected"]["step"]),
                                            ("last",packet["model"],spec["steps"])):
                    saved=next(v for v in packet["validation"] if v["step"]==step)
                    run.model.load_state_dict(weights,strict=True)
                    before=state_hash(run.model)
                    observed=run.evaluate(step,detailed=True)
                    require(before==state_hash(run.model) and observed["fused_nll"]==saved["fused_nll"]
                          and [r["heads"] for r in observed["rows"]]==[r["heads"] for r in saved["rows"]],
                          "Independent WP06 frozen outputs differ")
                    heads={}
                    for name in masks.HEADS:
                        matrix=np.sum([r["scores"][name]["point_confusion"] for r in observed["rows"]],axis=0)
                        probability_hashes=[r["scores"][name]["point_prediction_sha256"] for r in observed["rows"]]
                        require(matrix.sum(1).tolist()==[5]*spec["classes"],"WP06 class denominators differ")
                        heads[name]=dict(correct=int(matrix.trace()),n=int(matrix.sum()),counts=matrix.diagonal().tolist(),
                             confusion=matrix.tolist(),probabilities=digest(probability_hashes),
                             nll=float(sum(r["scores"][name]["nll_sum"] for r in observed["rows"])/matrix.sum()))
                    endpoints[label]=dict(step=step,heads=heads)
                readout=diagnostic(provider,run,spec["validation"])
                results[norm][arm]=dict(endpoints=endpoints,diagnostic_last=readout,updates=spec["steps"],reentry=0,
                     a2_trace_sha256=digest([r["graph"]["fixed_a2"] for r in packet["history"]]),
                     checkpoint_bytes=sum(Path(r["pin"]["path"]).stat().st_size for r in rows),
                     stage_cost=[dict(timing=r["timing"],seconds=r["wall_seconds"]) for r in rows])
    return dev._json_new(out/"independent.json",dict(schema=masks.PLAN,group=group,producer=code["commit"],
         engineering=token["schema"]==masks.ENGINEERING,query=False,results=results,
         audit_wall_seconds=perf_counter()-started))


def pin(pair):
    return dict(path=str(Path(pair[0]).resolve(strict=True)),sha256=pair[1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",required=True)
    parser.add_argument("--expected-commit",required=True)
    sub=parser.add_subparsers(dest="action",required=True)
    for action in ("prepare","stage","audit"):
        p=sub.add_parser(action)
        p.add_argument("--out",required=True)
        if action=="prepare":
            p.add_argument("--roster",nargs=2,required=True)
            p.add_argument("--engineering",action="store_true")
            p.add_argument("--metric",choices=tuple(masks.POLICIES),default="binned")
        else:
            p.add_argument("--plan",nargs=2,required=True)
            p.add_argument("--approval",nargs=2,required=True)
            p.add_argument("--group",required=True)
        if action=="stage":
            p.add_argument("--arm",choices=masks.ARMS,required=True)
            p.add_argument("--normalization",choices=masks.NORMS,required=True)
            p.add_argument("--phase",choices=("full","prefix","resume","completed"),required=True)
    args=parser.parse_args()
    code=code_snapshot()
    require_frozen_code(code)
    require(code["commit"]==args.expected_commit,"Wrong fixed A2 producer")
    torch.set_num_threads(1)
    root=external_directory(args.runs)
    if args.action=="prepare":
        result=dev._json_new(external_directory(args.out),masks.register(root,pin(args.roster),code,engineering=args.engineering,metric=args.metric))
    else:
        work=(root,pin(args.plan),pin(args.approval),code,args.group,args.out)
        result=stage(*work,args.arm,args.normalization,args.phase) if args.action=="stage" else audit(*work)
    print(json.dumps(result))

if __name__=="__main__":
    main()
