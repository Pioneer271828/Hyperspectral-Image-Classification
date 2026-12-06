"""Prepare, run and audit the separately authorized WP06 fixed-A2 experiment."""
import argparse
from errno import EDQUOT, ENOSPC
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
from transfer import wp08_compact_journal as compact_journal
from transfer.native_coverage_queue import case_lock
from transfer.wp_paired_structure_run import memory, write_once
from transfer import registered_development as dev


def _storage(compact):
    return compact_journal if compact else journal


def _guard_format(place, compact):
    if compact:
        require(not any(place.glob("clock-*.pt")),"Legacy and compact checkpoints cannot share an arm")
    else:
        require(not any(place.glob("compact-*.json")) and not (place/"objects").exists(),
                "Legacy and compact checkpoints cannot share an arm")


def _last_training(storage, root, row):
    return row["item"]["training"] if "item" in row else storage.packet(root,row["pin"])["training"]


def _committed_bytes(root, place, rows, compact):
    index_bytes=sum(Path(r["pin"]["path"]).stat().st_size for r in rows)
    if not compact:
        return index_bytes,dict(index_bytes=index_bytes,object_bytes=0,unique_objects=0)
    seen={}
    for row in rows:
        manifest=json_pin(root,row["pin"])
        for ref in manifest["objects"].values():
            sha=ref["sha256"]
            if sha not in seen:
                seen[sha]=(place/"objects"/f"{sha}.z").stat().st_size
    object_bytes=sum(seen.values())
    return index_bytes+object_bytes,dict(index_bytes=index_bytes,object_bytes=object_bytes,unique_objects=len(seen))


def scope(root,plan,permit,code,group,out,*,compact=False,
          edge_budget=masks.DEFAULT_EDGE_BUDGET,edge_disjoint=False):
    out=external_directory(out)
    require(root in out.parents,"WP06 output must be within the separate authorized root")
    return out,masks.approve(root,plan,permit,code,group,out,compact=compact,
                             edge_budget=edge_budget,edge_disjoint=edge_disjoint)


def stage(root,plan,permit,code,group,out,arm,norm,phase,*,compact=False,
          edge_budget=masks.DEFAULT_EDGE_BUDGET,edge_disjoint=False):
    out,(case,token)=scope(root,plan,permit,code,group,out,compact=compact,
                           edge_budget=edge_budget,edge_disjoint=edge_disjoint)
    require(arm in masks.ARMS and norm in masks.NORMS and phase in ("prefix","resume","completed","full")
            and (phase!="full" or token["schema"] in masks.ENGINEERING_SCHEMAS),"Invalid WP06 stage")
    storage=_storage(compact)
    place=out/norm/arm
    place.parent.mkdir(parents=True,exist_ok=True)
    gpu=token["physical_uuid"]
    with case_lock(place), arithmetic(root,gpu,telemetry_only=bool(gpu)) as execution, journal.drain_on_signal() as drain:
        provider=masks.FixedMaskProvider(root,plan,group,code,arm,norm,permit,out,compact=compact,
                                         edge_budget=edge_budget,edge_disjoint=edge_disjoint)
        spec=provider.contract(case["scope"]["classes"],case["seed"],arm,1,code["commit"],numeric=execution.numeric)
        _guard_format(place,compact)
        registration=write_once(root,place/"registration.json",spec)
        contract=digest(spec)
        stages=storage.checkpoints(root,place,contract,steps=spec["steps"])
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
        start=position
        try:
            if stages:
                packet=_last_training(storage,root,stages[-1])
                run.restore(packet,position)
            else:
                initial=dict(run.timing)
                run.start()
                stages.append(storage.append(place,run,None,0,0,contract,initial,"initial",started,cuda_peak=memory(execution)))
            if phase=="completed":
                require(training._exact(packet,run.pack()),"WP06 completed re-entry changed exact continuation")
                done=dict(registration=registration,checkpoint=stages[-1]["pin"],cursor=position,updates=0)
                if compact:
                    done["journal_format"]=masks.COMPACT_FORMAT
                receipt=write_once(root,place/"completed.json",done)
                return dict(updates=0,cursor=position,receipt=receipt)
            limit=spec["prefix"] if phase=="prefix" else spec["steps"]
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
                stages.append(storage.append(place,run,stages[-1]["pin"]["sha256"],left,position,contract,prior,"stage",
                                             began,cuda_peak=memory(execution)))
            provider.bank.verify_authority(provider.bank.pin)
            return dict(updates=position-start,cursor=position)
        except OSError as error:
            if not compact or error.errno not in (ENOSPC,EDQUOT):
                raise
            current=storage.checkpoints(root,place,contract,steps=spec["steps"])
            saved=current[-1]["step"] if current else 0
            return dict(status="waiting_storage",updates=saved-start,cursor=saved,uncommitted_state_discarded=True)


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
def audit(root,plan,permit,code,group,out,*,compact=False,
          edge_budget=masks.DEFAULT_EDGE_BUDGET,edge_disjoint=False):
    from transfer.g3_training import state_hash

    out,(case,token)=scope(root,plan,permit,code,group,out,compact=compact,
                           edge_budget=edge_budget,edge_disjoint=edge_disjoint)
    storage=_storage(compact)
    results={}
    started=perf_counter()
    for norm in masks.NORMS:
        results[norm]={}
        for arm in masks.ARMS:
            place=out/norm/arm
            provider=masks.FixedMaskProvider(root,plan,group,code,arm,norm,permit,out,compact=compact,
                                             edge_budget=edge_budget,edge_disjoint=edge_disjoint)
            gpu=token["physical_uuid"]
            with arithmetic(root,gpu,telemetry_only=bool(gpu)) as numeric:
                spec=provider.contract(case["scope"]["classes"],case["seed"],arm,1,code["commit"],numeric=numeric.numeric)
                _guard_format(place,compact)
                registration=file_pin(place/"registration.json")
                require(json_pin(root,registration)==spec,"WP06 registration was changed")
                io_stats={}
                if compact:
                    rows=storage.checkpoints(root,place,digest(spec),steps=spec["steps"],read_all=True,io_stats=io_stats)
                else:
                    rows=storage.checkpoints(root,place,digest(spec),steps=spec["steps"],read_all=True)
                require(bool(rows),"Missing WP06 checkpoints")
                completed=json_pin(root,file_pin(place/"completed.json"))
                expected_done=dict(registration=registration,checkpoint=rows[-1]["pin"],cursor=spec["steps"],updates=0)
                if compact:
                    expected_done["journal_format"]=masks.COMPACT_FORMAT
                require(completed==expected_done,"WP06 completion differs")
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
                    if compact:
                        endpoints[label]["validation_sha256"]=digest(saved)
                        endpoints[label]["head_probability_sha256"]=digest([r["heads"] for r in observed["rows"]])
                readout=diagnostic(provider,run,spec["validation"])
                total_bytes,breakdown=_committed_bytes(root,place,rows,compact)
                entry=dict(endpoints=endpoints,diagnostic_last=readout,updates=spec["steps"],reentry=0,
                     a2_trace_sha256=digest([r["graph"]["fixed_a2"] for r in packet["history"]]),
                     checkpoint_bytes=total_bytes,
                     stage_cost=[dict(timing=r["timing"],seconds=r["wall_seconds"]) for r in rows])
                if compact:
                    entry["journal_format"]=masks.COMPACT_FORMAT
                    entry["lineage"]=[r["pin"] for r in rows]
                    entry["storage_breakdown"]=breakdown
                    entry["read_bytes"]=io_stats
                results[norm][arm]=entry
    payload=dict(schema=masks.COMPACT_PLAN if compact else masks.PLAN,group=group,producer=code["commit"],
         engineering=token["schema"] in masks.ENGINEERING_SCHEMAS,query=False,results=results,
         audit_wall_seconds=perf_counter()-started)
    if compact:
        payload["journal_format"]=masks.COMPACT_FORMAT
    if edge_budget != masks.DEFAULT_EDGE_BUDGET or edge_disjoint:
        payload["edge_budget"]=edge_budget
        payload["edge_disjoint"]=edge_disjoint
    return dev._json_new(out/"independent.json",payload)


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
        p.add_argument("--compact-journal",action="store_true")
        p.add_argument("--edge-budget",type=int,default=masks.DEFAULT_EDGE_BUDGET)
        p.add_argument("--edge-disjoint",action="store_true")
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
    masks.validate_contract_options(args.edge_budget,args.edge_disjoint)
    code=code_snapshot()
    require_frozen_code(code)
    require(code["commit"]==args.expected_commit,"Wrong fixed A2 producer")
    torch.set_num_threads(1)
    root=external_directory(args.runs)
    if args.action=="prepare":
        result=dev._json_new(external_directory(args.out),masks.register(root,pin(args.roster),code,
                             engineering=args.engineering,metric=args.metric,compact=args.compact_journal,
                             edge_budget=args.edge_budget,edge_disjoint=args.edge_disjoint))
    else:
        work=(root,pin(args.plan),pin(args.approval),code,args.group,args.out)
        result=(stage(*work,args.arm,args.normalization,args.phase,compact=args.compact_journal,
                      edge_budget=args.edge_budget,edge_disjoint=args.edge_disjoint)
                if args.action=="stage" else
                audit(*work,compact=args.compact_journal,
                      edge_budget=args.edge_budget,edge_disjoint=args.edge_disjoint))
    print(json.dumps(result))

if __name__=="__main__":
    main()
