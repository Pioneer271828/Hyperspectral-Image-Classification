"""Append-only, independently released WP08 paired execution and audit."""

import csv
from errno import EDQUOT, ENOSPC
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.frozen_training_stages import json_pin
from model.research_config import digest
from research_runtime import external_directory
from scripts.run_native_released_points import arithmetic
from transfer import native_long_run as journal, native_scale_training as training, registered_development as dev
from transfer.g3_training import state_hash
from transfer.native_coverage_queue import case_lock
from transfer.native_live_pair import HEADS, PLAN, SEEDS, BUDGET_PLAN, BUDGET_SCHEMAS, COMPACT_PLAN, PairedRefreshProvider, approval, registered_arms
from transfer import wp08_compact_journal as compact
from transfer.p4_runtime_device import snapshot
from transfer.wp_paired_structure_run import memory, write_once


def _scope(root, destination, proposal, release, code, scene, seed):
    root, destination = map(external_directory, (root, destination))
    if destination == root or not destination.is_relative_to(root) or destination.exists() and not destination.is_dir():
        raise ValueError("WP08 destination must be a distinct external child of the runs root")
    plan, token = approval(root,proposal,release,code,destination,scene,seed)
    return root,destination,plan["scopes"][scene],token


def _provider(root, destination, proposal, release, code, scene, seed, arm, scope, token):
    return PairedRefreshProvider(root,proposal,scope,code,scene,seed,arm,approval_pin=release,
                                 token=token,destination=destination/arm)


def _journal(scope):
    return compact if scope.get("journal_format")==compact.FORMAT else journal


def _last(storage, root, row):
    return row["item"]["training"] if "item" in row else storage.packet(root,row["pin"])["training"]


def stage(root, destination, proposal, release, code, scene, seed, arm, phase, *, inject_oom=False):
    root,destination,scope,token = _scope(root,destination,proposal,release,code,scene,seed)
    if phase not in ("prefix","resume","completed"):
        raise ValueError("WP08 requires the approved split path")
    storage = _journal(scope)
    provider = _provider(root,destination,proposal,release,code,scene,seed,arm,scope,token)
    folder = provider.destination
    folder.parent.mkdir(parents=True,exist_ok=True)
    uuid = token["physical_uuid"]
    if inject_oom and (scope["engineering_fixture"] is None or uuid is None or phase != "resume"):
        raise ValueError("OOM injection is only available in the separate CUDA engineering run")
    telemetry = snapshot(uuid) if uuid else None
    with case_lock(folder), arithmetic(root,uuid,telemetry_only=uuid is not None) as execution, journal.drain_on_signal() as drain:
        spec = provider.contract(scope["classes"],seed,arm,1,code["commit"],numeric=execution.numeric)
        path = folder/"registration.json"
        registration = write_once(root,path,spec)
        contract = digest(spec)
        rows = storage.checkpoints(root,folder,contract,steps=spec["steps"])
        first = rows[-1]["step"] if rows else 0
        limit = spec["prefix"] if phase == "prefix" else spec["steps"]
        if (phase=="resume" and first<spec["prefix"]) or (phase=="completed" and first!=spec["steps"]):
            raise ValueError("WP08 checkpoint belongs to another interval")
        if phase=="completed":
            previous=_last(storage,root,rows[-1])
            run=training.Run(spec,code["commit"],execution=execution,released=provider)
            run.restore(previous,first)
            if not training._exact(previous,run.pack()):
                raise ValueError("Completed WP08 re-entry changed state")
            receipt=write_once(root,folder/"completed.json",dict(registration=registration,checkpoint=rows[-1]["pin"],
                                                                 cursor=first,new_updates=0))
            return dict(status="complete",updates=0,receipt=receipt)
        if first>=limit:
            return dict(status="complete",updates=0,cursor=first)
        started=perf_counter()
        try:
            memory(execution,reset=True)
            run=training.Run(spec,code["commit"],execution=execution,released=provider)
            if rows:
                run.restore(_last(storage,root,rows[-1]),first)
            else:
                prior=dict(run.timing)
                run.start()
                rows.append(storage.append(folder,run,None,0,0,contract,prior,"initial",started,
                                            cuda_peak=memory(execution)))
            cursor=first
            while cursor<limit and drain["requested"] is None:
                memory(execution,reset=True)
                begin,started,prior=cursor,perf_counter(),dict(run.timing)
                until=min(limit, cursor+16, next(x for x in spec["events"] if x>cursor))
                for event in spec["training"][cursor:until]:
                    if drain["requested"]:
                        break
                    run.update(event)
                    cursor=event["step"]
                    if inject_oom and not (folder/"oom-0001.json").exists():
                        raise torch.OutOfMemoryError("engineering injection after one in-memory update")
                if begin==cursor:
                    break
                provider.bank.verify_authority(provider.bank.pin)
                rows.append(storage.append(folder,run,rows[-1]["pin"]["sha256"],begin,cursor,contract,prior,
                    drain["requested"] or ("complete" if cursor==spec["steps"] else "interval"),started,
                    cuda_peak=memory(execution)))
            return dict(status="complete" if cursor==limit else "drained",updates=cursor-first,cursor=cursor,
                        telemetry=telemetry)
        except torch.OutOfMemoryError:
            current=storage.checkpoints(root,folder,contract,steps=spec["steps"])
            last=current[-1] if current else None
            index=len(list(folder.glob("oom-*.json")))+1
            saved=0 if last is None else last["step"]
            pin=dev._json_new(folder/f"oom-{index:04d}.json",dict(registration=registration,phase=phase,
                kind="synthetic_injection" if inject_oom else "allocator",physical_uuid=uuid,telemetry=telemetry,
                cursor=saved,checkpoint=None if last is None else last["pin"],uncommitted_state_discarded=True,
                seconds_since_interval_start=perf_counter()-started))
            return dict(status="waiting_oom",updates=saved-first,cursor=saved,receipt=pin)
        except OSError as error:
            if storage is not compact or error.errno not in (ENOSPC,EDQUOT):
                raise
            current=storage.checkpoints(root,folder,contract,steps=spec["steps"])
            saved=current[-1]["step"] if current else 0
            return dict(status="waiting_storage",updates=saved-first,cursor=saved,uncommitted_state_discarded=True)


@torch.no_grad()
def audit(root, destination, proposal, release, code, scene, seed):
    root,destination,scope,token = _scope(root,destination,proposal,release,code,scene,seed)
    result = {}
    storage = _journal(scope)
    uuid=token["physical_uuid"]
    with arithmetic(root,uuid,telemetry_only=uuid is not None) as numeric:
        for arm in token["arms"]:
            provider = _provider(root,destination,proposal,release,code,scene,seed,arm,scope,token)
            folder = provider.destination
            path = dev._pin(folder/"registration.json")
            spec = provider.contract(scope["classes"],seed,arm,1,code["commit"],numeric=numeric.numeric)
            if json_pin(root,path) != spec:
                raise ValueError("Published run registration differs")
            rows=storage.checkpoints(root,folder,digest(spec),steps=scope["steps"],read_all=True)
            done=json_pin(root,dev._pin(folder/"completed.json"))
            if (not rows or rows[-1]["step"]!=scope["steps"] or done!={"registration":path,
                "checkpoint":rows[-1]["pin"],"cursor":scope["steps"],"new_updates":0}):
                raise ValueError("Independent audit found an incomplete checkpoint lineage")
            state=rows[-1]["item"]["training"]
            run = training.Run(spec,code["commit"],execution=numeric,released=provider)
            run.restore(state,scope["steps"])
            endpoints = {}
            for label,weights,index in (("last",state["model"],scope["steps"]),
                    ("selected",state["selected"]["state"],state["selected"]["step"])):
                run.model.load_state_dict(weights)
                before = state_hash(run.model)
                observed = run.evaluate(index,detailed=True)
                expected = next(e for e in state["validation"] if e["step"] == index)
                if before != state_hash(run.model) or observed["fused_nll"] != expected["fused_nll"]:
                    raise ValueError("Independent WP08 endpoint changed predictions or model state")
                if storage is compact and [r["heads"] for r in observed["rows"]] != [r["heads"] for r in expected["rows"]]:
                    raise ValueError("Independent compact three-head probability digests differ")
                heads = {}
                for head in HEADS:
                    matrix = np.sum([np.array(row["scores"][head]["point_confusion"],dtype=np.int64)
                                     for row in observed["rows"]],axis=0)
                    if matrix.sum(1).tolist() != [5]*scope["classes"]:
                        raise ValueError("Independent frozen head does not preserve released denominator")
                    heads[head] = dict(n=int(matrix.sum()),correct=int(matrix.trace()),
                        per_class_correct=matrix.diagonal().tolist(),confusion=matrix.tolist())
                endpoints[label]=dict(step=index,heads=heads)
                if storage is compact:
                    endpoints[label]["validation_sha256"] = digest(expected)
                    endpoints[label]["head_probability_sha256"] = digest([r["heads"] for r in observed["rows"]])
            result[arm] = dict(endpoints=endpoints,updates=scope["steps"],timing={
                str(row["step"]): dict(**row["timing"],wall_seconds=row["wall_seconds"],
                    **{f"peak_{k}_bytes":v for k,v in row.get("cuda_peak",{}).items()}) for row in rows},
                registration=path,lineage=[row["pin"] for row in rows],
                completed=dev._pin(folder/"completed.json"),reentry_updates=0)
            if "slot_budget" in spec:
                budgets = [r["graph"]["live_support"]["snapshot"]["budget"] for r in state["history"]]
                result[arm]["slot_budget"] = dict(policy_sha256=digest(spec["slot_budget"]),
                    planned=sum(b["cap"] for b in budgets), actual=sum(b["used"] for b in budgets),
                    final_cap=budgets[-1]["cap"], unavailable_visits=sum(b["eligible"]==0 for b in budgets),
                    restored_local=sum(b["changes"]["restored_local"] for b in budgets))
    engineering=scope["engineering_fixture"] is not None
    budget_comparison = {}
    if "budget_policies" in scope:
        a,b = (result[x]["slot_budget"] for x in ("tighten_a","tighten_b"))
        budget_comparison["tighten_a/tighten_b"] = dict(planned_match=a["planned"]==b["planned"],
            actual_match=a["actual"]==b["actual"],final_match=a["final_cap"]==b["final_cap"])
    return write_once(root,destination/"wp08-independent-audit.json",dict(
        schema=COMPACT_PLAN if storage is compact else BUDGET_PLAN if "budget_policies" in scope else PLAN,
        scope="synthetic_engineering" if engineering else "released_development",
        proposal=proposal, scene=scene, seed=seed, planned_updates=token["updates"], actual_updates=token["updates"],
        real_updates=0 if engineering else token["updates"],
        audit_updates=0,raw_gt=False,query=False,fixed_validation="fixed_local_topology_live_values",arms=result,
        **({"budget_comparison":budget_comparison} if budget_comparison else {})))


def summarize(root, proposal, audit_pins, output):
    root = external_directory(root)
    plan = json_pin(root,proposal)
    arms = registered_arms(plan)
    if plan["query"] or plan["actual_updates"]:
        raise ValueError("Expected read-only WP08 paired proposal")
    values = [json_pin(root,pin) for pin in audit_pins]
    if (any(row["schema"]!=plan["schema"] or row["proposal"]!=proposal or row["scope"]!=plan["scope"] or row["query"]
            or row["raw_gt"] or row["audit_updates"] or set(row["arms"])!=set(arms)
            or row["scene"] not in plan["scopes"] or row["seed"] not in SEEDS
            or row["actual_updates"] != plan["scopes"][row["scene"]]["steps"]*len(arms)
            or row["planned_updates"] != row["actual_updates"]
            or row["real_updates"] != (row["actual_updates"] if plan["scope"]=="released_development" else 0)
            for row in values)
            or len(values)!=len({(row["scene"],row["seed"]) for row in values})):
        raise ValueError("Different or duplicate paired audits")
    output = external_directory(output)
    output.mkdir(parents=True,exist_ok=False)
    with (output/"coverage.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("scene","role","blocks","released_points","receivers","matchable","empty","updates_per_arm"))
        for scene,scope in plan["scopes"].items():
            for role,entry in scope["roles"].items():
                writer.writerow((scene,role,*(entry[k] for k in ("blocks","points","receivers","matchable","empty")),scope["steps"]))
    with (output/"paired-devval.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("scene","seed","arm","endpoint","head","correct","n","focus_classes_within_protection"))
        for row in values:
            scene=row["scene"]
            focus=plan["scopes"][scene]["focus_classes"]
            for arm,evidence in row["arms"].items():
                for label,endpoint in evidence["endpoints"].items():
                    for head,score in endpoint["heads"].items():
                        common=[row["arms"][k]["endpoints"][label]["heads"][head] for k in ("local","fixed") if k!=arm]
                        guard=all(score["per_class_correct"][j-1]+1>=base["per_class_correct"][j-1]
                                  for j in focus for base in common)
                        writer.writerow((scene,row["seed"],arm,label,head,score["correct"],score["n"],guard))
    with (output/"stage-cost.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("scene","seed","arm","cursor","component","value","unit"))
        for row in values:
            for arm,evidence in row["arms"].items():
                for phase,timing in evidence["timing"].items():
                    for component,value in sorted(timing.items()):
                        writer.writerow((row["scene"],row["seed"],arm,phase,component,value,
                                         "bytes" if component.endswith("_bytes") else "seconds"))
    with (output/"per-class.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("scene","seed","arm","endpoint","head","class","correct","support"))
        for row in values:
            for arm,evidence in row["arms"].items():
                for endpoint,item in evidence["endpoints"].items():
                    for head,score in item["heads"].items():
                        for i,(total,correct) in enumerate(zip(score["confusion"],score["per_class_correct"],strict=True),1):
                            writer.writerow((row["scene"],row["seed"],arm,endpoint,head,i,correct,sum(total)))
    with (output/"paired-effects.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("scene","seed","comparison","endpoint","head","correct_delta","n",
                         "minimum_focus_correct_delta", *(("actual_slot_match", "final_cap_match") if plan["schema"] in BUDGET_SCHEMAS else ())))
        for row in values:
            scene = row["scene"]
            focus = plan["scopes"][scene]["focus_classes"]
            for comparison in plan["comparisons"]:
                candidate,control = comparison.split("/")
                for endpoint in ("last","selected"):
                    for head in HEADS:
                        left,right = (row["arms"][a]["endpoints"][endpoint]["heads"][head]
                                      for a in (candidate,control))
                        if left["n"] != right["n"] or left["n"] != plan["scopes"][scene]["roles"]["devval"]["points"]:
                            raise ValueError("WP08 counterfactual result changed its paired denominator")
                        focus_delta = min(left["per_class_correct"][i-1]-right["per_class_correct"][i-1]
                                          for i in focus)
                        writer.writerow((scene,row["seed"],comparison,endpoint,head,left["correct"]-right["correct"],
                                         left["n"],focus_delta, *((row["arms"][candidate]["slot_budget"]["actual"] ==
                                             row["arms"][control]["slot_budget"]["actual"],
                                             row["arms"][candidate]["slot_budget"]["final_cap"] ==
                                             row["arms"][control]["slot_budget"]["final_cap"])
                                             if plan["schema"] in BUDGET_SCHEMAS else ())))
    return dev._json_new(output/"receipt.json",dict(schema=plan["schema"],scope=plan["scope"],planned_updates=plan["planned_updates"],
        actual_updates=sum(v["actual_updates"] for v in values),paired_audits=len(values),
        real_updates=sum(v["real_updates"] for v in values),
        complete_three_seed_scene={s:{v["seed"] for v in values if v["scene"]==s}==set(SEEDS) for s in plan["scopes"]},
        query=False,raw_gt=False, files={f.name:dev._pin(f)["sha256"] for f in sorted(output.glob("*.csv"))}))


@torch.no_grad()
def zero_audit(root, proposal, code, output):
    """Exercise the released production forward and graph clock without an optimizer."""
    root = external_directory(root)
    plan = json_pin(root,proposal)
    arms = registered_arms(plan)
    budgeted = plan["schema"] in BUDGET_SCHEMAS
    if plan["code"] != {k:code[k] for k in ("commit","source_hash")} or plan["actual_updates"]:
        raise ValueError("Foreign WP08 zero-update proposal")
    result = {}
    started = perf_counter()
    for scene,scope in plan["scopes"].items():
        for seed in map(int, scope["pairs"]):
            training_events = scope["pairs"][str(seed)]["training"]
            per_tile = {}
            for row in training_events:
                per_tile[row["tile"]] = per_tile.get(row["tile"],0)+1
                if str(row["tile"]) not in scope["tiles"]["devtrain"]:
                    raise ValueError("Frozen exposure references a block outside the training role")
            visits = sum(count*scope["tiles"]["devtrain"][str(tile)]["release"]["points"]
                         for tile,count in per_tile.items())
            if set(per_tile.values()) != {5} or visits != scope["pairs"][str(seed)]["point_visits"]:
                raise ValueError("Independent per-model exposure count differs")
        reference = None
        probe_seed = min(map(int, scope["pairs"]))
        rows = {}
        for arm in arms:
            provider = PairedRefreshProvider(root,proposal,scope,code,scene,probe_seed,arm)
            model = provider.model_factory(provider.baseline(probe_seed),arm,probe_seed+7321)
            before = state_hash(model)
            training_events = scope["pairs"][str(probe_seed)]["training"]
            exposed = []
            model.train()
            period = scope["visit_period"]
            tested_steps = (1,period+1) if not budgeted else range(1,scope["steps"]+1)
            for step in tested_steps:
                event = training_events[step-1]
                observed,labels,points = provider.materialize("devtrain",event,code["commit"])
                provider.validate_observation(None,observed,labels,points,event)
                _, graph, _ = provider.registered_forward(model,observed,"devtrain",None)
                changed = graph["live_support"]["refresh"]
                wanted = step>period and arm not in ("local","fixed")
                if (changed is not None) != wanted or graph["live_support"]["stage2_nnz"]!=graph["a0_nnz"]:
                    raise ValueError("Zero-update WP08 forward violated its matched refresh clock")
                evidence = dict(step=step, receivers=graph["q_shape"][1], refresh=changed is not None,
                                candidate_rows=0 if changed is None else len(changed["plan"]["rows"]))
                if budgeted:
                    budget = graph["live_support"]["snapshot"]["budget"]
                    evidence["budget"] = budget
                    if changed is not None:
                        from transfer.native_live_audit import candidates
                        selector = provider.selectors["devtrain",event["tile"]]
                        rows2, misses = candidates(selector,changed["spectra"],changed["graph"],changed["epoch"])
                        if rows2 != changed["plan"]["rows"] or misses != changed["plan"]["failures"]:
                            raise ValueError("Independent projected candidate selection differs")
                exposed.append(evidence)
            model.eval()

            def materialize(event):
                observed, labels, targets = provider.materialize("devval",event,code["commit"])
                provider.validate_observation(None,observed,labels,targets,event)
                return observed,labels,targets

            def forward(actual, role, _):
                output, graph, _ = provider.registered_forward(model,actual,role,None)
                live=graph["live_support"]
                if live["snapshot"]["step"] or live["snapshot"]["epoch"] or live["refresh"] is not None:
                    raise ValueError("Frozen local validation attempted to change support")
                return output, graph, None

            evaluated = training.evaluate_validation(model,scope["validation"],0,materialize,forward,released=provider)
            signatures = [row["heads"] for row in evaluated["rows"]]
            if state_hash(model) != before or (reference is not None and signatures!=reference):
                raise ValueError("Paired initial local validation changed weights or predictions across arms")
            reference = signatures
            record = dict(forwards=len(tested_steps)+len(evaluated["rows"]),
                          validated_points=scope["roles"]["devval"]["points"],support_checks=exposed)
            if budgeted:
                projection = scope["pairs"][str(probe_seed)]["slot_exposures"][arm]
                used = sum(row["budget"]["used"] for row in exposed)
                estimated = sum(x[1] for x in projection)
                if used != estimated:
                    raise ValueError("Observed zero-update slots differ from projection")
                record.update(planned_slots=sum(x[0] for x in projection), projected_slots=estimated,
                              unavailable_blocks=scope["roles"]["devtrain"]["empty"],
                              final_cap=projection[-1][0], slots_seen=used)
            rows[arm] = record
        result[scene]=rows
    return dev._json_new(external_directory(output),dict(schema=plan["schema"],scope="authorized_zero_optimizer_native",
        proposal=proposal,scenes=result,actual_updates=0,query=False,raw_gt=False,wall_seconds=perf_counter()-started))
