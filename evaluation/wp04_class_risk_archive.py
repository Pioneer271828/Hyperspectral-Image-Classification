"""Read only the released M4-S2 aggregate matrices and authorized train/validation history."""

import argparse
from collections import Counter
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean
from struct import pack, unpack
import sys
from tempfile import TemporaryDirectory

from evaluation import wp04_class_risk as risk
from evaluation import wp12_classification_review as old
from evaluation import wp12_release_results as legacy
from joint_calibrated_selection import first_maximum
from model.research_config import digest
from research_runtime import ROOT, code_snapshot, external_directory, hash_file, require_frozen_code, write_json


PROTOCOL = ROOT / "docs/references/wp04-wp06-class-risk-protocol.json"
CASE_ROOT = "m4s2-issue135-full01/cases"
FROZEN = "m4s2-issue135-analysis02/frozen.json"
SELECTOR = "macro_fused_validation_oa_strict_first_maximum"
require = legacy.require


def read_archive(root, name, sha256):
    return legacy.document(root, dict(path=str(root / name), sha256=sha256))


def same(value, expected):
    return value is expected is None or (None not in (value, expected)
                                         and isclose(value, expected, rel_tol=0, abs_tol=1e-11))


def historical_scene_oa(value):
    # Legacy evaluate_performance divided the original per-scene correct and support counts in float32.
    return unpack("f", pack("f", value))[0]


def approved_heads(arm):
    return {"fused"} if arm.endswith("primary_only") else {"fused", "graph", "cnn"}


def axis(cfg, scene):
    return tuple(range(1, cfg["scenes"][scene]+1))


def selected_decisions(recorded, published):
    require(all(recorded[key] == published[key] for key in ("macro_oa","legacy_val_oa"))
            and recorded["metrics"].keys() == published["metrics"].keys(), "Selected validation summary changed")
    nll = []
    for scene, roles in recorded["metrics"].items():
        require(roles.keys() == published["metrics"][scene].keys(), "Selected observation roles changed")
        for role, heads in roles.items():
            require(heads.keys() == published["metrics"][scene][role].keys(), "Selected trained heads changed")
            for head, values in heads.items():
                final = published["metrics"][scene][role][head]
                require(all(final[key] == values[key] for key in ("confusion","oa","aa","recall")),
                        "Selected training/validation decisions do not match the observed event")
                nll.append(abs(final["nll"]-values["nll"]))
    scheduler_loss = published["val_loss"]-recorded["val_loss"]
    require(all(map(isfinite,[scheduler_loss,*nll])), "Historical non-finite NLL")
    return dict(fields_with_nonzero_nll_rounding=sum(v != 0 for v in nll), max_abs_nll_rounding=max(nll),
                scheduler_loss_difference=scheduler_loss)


def cohort(root, cfg, launch, splits, frozen):
    updates = launch["study"]["updates_per_case"]
    steps = list(range(3, updates+1, 30))
    planned = {item["name"]:item for item in launch["cases"]}
    require(launch["expected_updates"] == 12*updates
            and set(planned) == {f"{arm}-{seed}" for arm,seed in product(cfg["historical_factorial"],cfg["seeds"])},
            "Expected the original four arms and three seeds")
    records, metadata, series, chosen, rosters = {}, {}, {}, {}, {}
    for name, item in planned.items():
        arm = f"{item['mode']}-{item['supervision']}"
        seed = item["seed"]
        folder = root / CASE_ROOT / name
        def sealed(basename):
            path = folder / basename
            return read_archive(root, path.relative_to(root), frozen["training_artifacts"][str(path)])
        history, result, trace, identity, sidecar = (sealed(filename) for filename in
            ("history.json","result.json","trace.json","identity.json","primary.pt.json"))
        stats = result["settings"]
        require(stats == item["settings"] and stats["validation_policy"]["selection"] == SELECTOR
                and result["identity"] == identity and result["optimizer_steps"] == updates
                and identity["settings"] == stats and identity["schedule_sha256"] == result["schedule_sha256"]
                and result["test_scoring"] is False and [row["step"] for row in history] == steps
                and [row["step"] for row in trace] == list(range(1,updates+1)),
                "Unexpected historical optimizer budget, settings, head policy or event chronology")
        recorded = first_maximum(history)
        selected = recorded["step"]
        require(result["selected_step"] == selected, "The original first-maximum selection changed")
        numerical = selected_decisions(recorded,result["selected_validation"])
        raw_checkpoint = folder / f"raw-validation-{selected:06d}.pt"
        weight = frozen["training_artifacts"][str(folder/"primary.pt")]
        binding = sidecar["training_config"]
        require(binding["checkpoint_optimizer_step"] == selected and binding["training_code"]["commit"] == frozen["source"]["commit"]
                and binding["bn_calibration"]["source_checkpoint_sha256"] == frozen["training_artifacts"][str(raw_checkpoint)]
                and result["artifacts"]["primary.pt"] == weight
                and sidecar["class_counts"] == cfg["scenes"], "The calibrated endpoint is not tied to its original precursor")
        schedule = [item["dataset"] for item in trace]
        require(dict(Counter(schedule)) == result["per_dataset_updates"] and set(schedule)==set(splits),
                "Archived dataset task counters changed")
        rosters.setdefault(seed, []).append((result["schedule_sha256"],schedule))
        prepared = identity["prepared"]["prepared_manifest_sha256"]
        require(prepared in launch["inputs"].values(), "Unexpected prepared manifest")
        chosen[arm,seed] = selected
        metadata[name] = dict(arm=arm, seed=seed, selected_step=selected, optimizer_steps=updates,
            scene_updates=result["per_dataset_updates"], schedule=result["schedule_sha256"], prepared_manifest=prepared,
            selected_weight=weight, raw_precursor=binding["bn_calibration"]["source_checkpoint_sha256"],
            permitted_heads=sorted(approved_heads(arm)), selected_state_identity=binding["bn_calibration"]["state_sha256"],
            scene_updates_before_validation={}, selected_nll_difference=numerical)
        per_scene = Counter()
        for block, event in enumerate(history):
            step = event["step"]
            previous = history[block-1]["step"] if block else 0
            per_scene.update(schedule[previous:step])
            metadata[name]["scene_updates_before_validation"][step] = dict(per_scene)
            require(set(event["metrics"])==set(splits), "Missing registered scene")
            for scene, roles in event["metrics"].items():
                require(set(roles) == {"train","val"}, "Only original train and validation roles are admitted")
                for role, heads in roles.items():
                    require(set(heads) == approved_heads(arm), "Historical result included an untrained or missing head")
                    for head, saved in heads.items():
                        row = risk.Counts(scene,seed,role,splits[scene],step,head,axis(cfg,scene),saved["confusion"])
                        key = (scene,role)
                        if role == "train":
                            require(row.support == tuple(launch["train_class_counts"][scene]), "Unequal original train labels")
                        support = series.setdefault(key,row.support)
                        require(row.support == support and same(row.oa,saved["oa"]) and same(row.aa,saved["aa"])
                                and all(same(hit/n if n else None, value) for hit,n,value in
                                        zip(row.correct,row.support,saved["recall"],strict=True)), "Saved class integers or scores changed")
                        records[arm,seed,step,scene,role,head] = row
            legacy_oa = {scene:historical_scene_oa(records[arm,seed,step,scene,"val","fused"].oa)
                         for scene in splits}
            require(legacy_oa == event["legacy_val_oa"] and same(fmean(legacy_oa.values()),event["macro_oa"]),
                    "The recorded float32 selection score differs from same-event validation")
        metadata[name]["train_loss"] = dict(initial=fmean(row["loss"]["total"] for row in trace[:30]),
                                           final=fmean(row["loss"]["total"] for row in trace[-30:]),
                                           comparable_only_with_same_supervision=True)
    require(all(len(rows)==4 and all(rows[0]==row for row in rows[1:]) for rows in rosters.values()),
            "Same-seed arms did not share the actual scene exposure order")
    return records, metadata, steps, chosen, series


def final_archive(root, cfg, splits, selected, frozen):
    published = legacy.document(root,old.pin(root,"result"))
    independent = legacy.document(root,old.pin(root,"audit"))
    require(published["status"]=="completed" and published["source"]["commit"]==frozen["source"]["commit"]
            and published["consumer"]["commit"]==frozen["consumer"]["commit"]
            and published["policy"]==frozen["policy"]==independent["policy"] and independent["status"]=="passed"
            and published["optimizer_updates"]==independent["optimizer_updates"]==0
            and published["training_artifacts_unchanged"]==independent["training_artifacts_unchanged"]
                ==len(frozen["training_artifacts"])
            and published["inputs_unchanged"]==independent["inputs_unchanged"]==13,
            "Published final aggregate changed")
    data = {}
    for item in published["rows"]:
        arm = f"{item['mode']}-{item['supervision']}"
        seed, scene, precision = (item[k] for k in ("seed","dataset","precision"))
        require(set(item["scores"]) == approved_heads(arm), "The archived final head was untrained or omitted")
        for head, saved in item["scores"].items():
            row = risk.Counts(scene,seed,"archived_final_aggregate",splits[scene],selected[arm,seed],
                              head,axis(cfg,scene),saved["confusion"])
            key=(arm,seed,scene,precision,head)
            require(key not in data and same(row.oa,saved["oa"]) and same(row.aa,saved["aa"]),
                    "Archived final aggregate is duplicated or miscounted")
            data[key]=row
    require(len(data)==independent["metrics_recomputed"]==144, "Incomplete archived approved aggregates")
    return data


def devrow(development, selected, arm, seed, scene, role="val", head="fused"):
    return development[arm,seed,selected[arm,seed],scene,role,head]


def summarize_effects(records, cfg, scenes, selected, readout):
    arms = cfg["historical_factorial"]
    outputs = []
    for scene, seed in product(scenes,cfg["seeds"]):
        rows = [readout(records,arm,seed,scene) for arm in arms]
        for label,weights in cfg["effects"].items():
            cmp = risk.net_cells(rows,weights,selected=selected)
            outputs.append(dict(scene=scene,seed=seed,effect=label,role=rows[0].role,split=rows[0].split,
                                head=rows[0].head, exposed_steps=[row.step for row in rows],
                                correct_by_arm=[list(row.correct) for row in rows],**cmp))
    return outputs


def relevant_cells(data, cfg, precision, fp32_focus=None):
    arms = cfg["historical_factorial"]
    left, right = arms[-2:]
    out = {}
    for scene, label in cfg["focus"].items():
        pairs = [(data[left,seed,scene,precision,"fused"],data[right,seed,scene,precision,"fused"]) for seed in cfg["seeds"]]
        weights = [sum(b.matrix[label-1][i] - a.matrix[label-1][i] for a,b in pairs)
                   for i in range(cfg["scenes"][scene])]
        rivals = ([r-1 for r in fp32_focus[scene]["rivals"]] if fp32_focus is not None else
                  sorted((i for i in range(len(weights)) if i!=label-1 and weights[i]),
                         key=lambda i:(-abs(weights[i]),i))[:2])
        details = []
        for old,new in pairs:
            n = old.support[label-1]
            a,b = old.correct[label-1],new.correct[label-1]
            details.append(dict(seed=old.seed,n=n,base_correct=a,candidate_correct=b,
                before_step=old.step,after_step=new.step,correct_net=b-a,oa_numerator_scene_net=sum(new.correct)-sum(old.correct),
                same_point_margin_bounds=risk.switch_bounds(a,b,n),recall_resolution_pp=100/n,
                rivals=[dict(label=i+1,out_before=old.matrix[label-1][i],out_after=new.matrix[label-1][i],
                    reverse_before=old.matrix[i][label-1],reverse_after=new.matrix[i][label-1],
                    n=old.support[i],correct_before=old.correct[i],correct_after=new.correct[i]) for i in rivals]))
        out[scene]=dict(label=label,rivals=[r+1 for r in rivals],per_seed=details)
    return out


def history_signals(cfg, steps, cuts, rows, selected, targets):
    out = {}
    arms = cfg["historical_factorial"]
    for scene, labels in targets.items():
        group = out.setdefault(scene,{})
        for label in labels:
            group[label]={}
            for effect, weights in cfg["effects"].items():
                values, same_step = {}, {}
                for seed in cfg["seeds"]:
                    values[seed] = {}
                    for step in steps:
                        if step >= cuts[seed]:
                            break
                        frames = [rows[a, seed, step, scene, "val", "fused"] for a in arms]
                        support = frames[0].support[label-1]
                        change = sum(w*f.correct[label-1] for w,f in zip(weights,frames,strict=True))
                        values[seed][step]=dict(n=support,net=change,delta_pp=100*change/support if support else None,
                            correct_by_arm=[r.correct[label-1] for r in frames])
                    same_step[seed] = list(values[seed])[-1]
                out[scene][label][effect]=dict(**risk.preselection_signals(values,steps,cuts,cfg["window"]),
                    latest_same_step= {seed:dict(step=step,**values[seed][step]) for seed,step in same_step.items()},
                    selection_steps={seed:[selected[a,seed] for a in arms] for seed in cfg["seeds"]})
    return out


def release_replay(cfg, launch, development, selected):
    policy = launch["study"]["gate"]
    arms = cfg["historical_factorial"]
    result = {}
    for control in arms[1:3]:
        by_scene = {}
        for scene in cfg["scenes"]:
            pairs = [(devrow(development,selected,arms[-1],seed,scene),
                      devrow(development,selected,control,seed,scene)) for seed in cfg["seeds"]]
            by_scene[scene] = risk.replay_gate_by_validation(pairs,policy,cfg["seeds"],
                                                               {scene:launch["train_class_counts"][scene]})
        complete = all(item["status"] == "evaluated" for item in by_scene.values())
        checks = {}
        if complete:
            deltas = [fmean(item["seed_oa_delta_pp"][i] for item in by_scene.values()) for i in range(len(cfg["seeds"]))]
            checks = dict(macro_gain=fmean(deltas)>100*policy["macro_oa_mean_delta_gt"],
                          positive_seeds=sum(x>0 for x in deltas)>=policy["positive_seed_count_gte"],
                          all_scene_aa=all(item["aa_pass"] for item in by_scene.values()),
                          honghu_oa=fmean(by_scene["whu-honghu"]["seed_oa_delta_pp"])>=100*policy["honghu_oa_floor"],
                          all_protected=all(row["passing"] is True for item in by_scene.values()
                                            for row in item["classes"] if row["protected"]))
        result[control] = dict(authorized_role="val", checks=checks, per_scene=by_scene,
                               passing=all(checks.values()) if complete else None, release_authority=False)
    return result


def publish(root, out, producer):
    cfg = json.loads(PROTOCOL.read_bytes())
    launch = legacy.document(root,old.pin(root,"launch"))
    frozen = read_archive(root,FROZEN,cfg["frozen_manifest_sha256"])
    require(frozen["launch_sha256"] == old.RAW_PINS["launch"][1], "Historical manifest belongs to a different launch")
    splits = {scene:next(sha for name,sha in launch["inputs"].items() if Path(name).name == f"{scene}-split.json")
              for scene in cfg["scenes"]}
    development, exposures, steps, selected, supports = cohort(root,cfg,launch,splits,frozen)
    final = final_archive(root,cfg,splits,selected,frozen)
    final_effects = {precision:summarize_effects(final,cfg,splits,True,
                     lambda records, arm,seed,scene:records[arm,seed,scene,precision,"fused"])
                     for precision in ("fp32","fp64")}
    endpoint_effects = {role:summarize_effects(development,cfg,splits,True,
                        lambda records,arm,seed,scene:devrow(records,selected,arm,seed,scene,role))
                        for role in ("train","val")}
    fp32_focus = relevant_cells(final,cfg,"fp32")
    focused = dict(fp32=fp32_focus,fp64=relevant_cells(final,cfg,"fp64",fp32_focus))
    targets={scene:[row["label"],*row["rivals"]] for scene,row in focused["fp32"].items()}
    cutoffs={seed:min(selected[a,seed] for a in cfg["historical_factorial"]) for seed in cfg["seeds"]}
    signals=history_signals(cfg,steps,cutoffs,development,selected,targets)
    trajectory = [dict(arm=arm,seed=seed,step=step,scene=scene,role=role,head=head,split=splits[scene],
                       n=list(row.support),correct=list(row.correct),oa=row.oa,aa=row.aa)
                  for (arm,seed,step,scene,role,head),row in development.items()]
    summary=dict(schema=cfg["schema"],producer=producer,original_selected_unchanged=True,
                 selection=SELECTOR,protocol_sha256=hash_file(PROTOCOL),evidence_roles=["train","val","archived_final_aggregate"],
                 history_formats=["legacy_three_heads","primary_only"],matched_same_seed_schedule=True,actual_scene_exposures=exposures,
                 archive_pins={k:old.RAW_PINS[k][1] for k in ("launch","result","audit")},
                 frozen_metadata=cfg["frozen_manifest_sha256"],selected_cutoffs=cutoffs,observed_steps=steps,
                 development_denominators={f"{a}/{b}":list(c) for (a,b),c in supports.items()},
                 focal_archived=focused,development_warning=signals,shadow_gate=release_replay(cfg,launch,development,selected),
                 trajectory_rows=len(trajectory),new_query_reads=0,new_real_updates=0,model_loads=0,
                 pixel_transition_identity=None, point_exposure_identity=None,
                 untrained_auxiliary_for_primary_only=None)
    result={"summary.json":summary,"archived-net-confusion.json":final_effects,
            "selected-train-val-net-confusion.json":endpoint_effects,"train-val-trajectory.json":trajectory}
    out.mkdir()
    for name, data in result.items():
        write_json(out/name,data)
    return {name:hash_file(out/name) for name in result}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--class-risk",action="store_true",required=True)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--expected-commit",required=True)
    args=p.parse_args(argv)
    root=args.runs.resolve(strict=True)
    out=external_directory(args.out)
    code=code_snapshot()
    require_frozen_code(code)
    require(sys.platform=="linux" and code["commit"]==args.expected_commit and not out.exists() and root not in out.parents,
            "Expected frozen Linux checkout and a fresh external evidence directory")

    def custody(event, details):
        if event=="open" and isinstance(details[0], (str,bytes)):
            name=details[0].decode() if isinstance(details[0],bytes) else details[0]
            path=Path(name).resolve()
            if (path.is_relative_to(root.parent/"datasets") or path.is_relative_to(root)
                    and (path.suffix != ".json" or any(x in path.name.lower() for x in ("query","raw_gt","labels")))):
                raise ValueError("Non-released payload is outside the historical counts review")
    sys.addaudithook(custody)
    with TemporaryDirectory(dir=out.parent, prefix=".class-risk-") as scratch:
        target=Path(scratch)/"output"
        summary=publish(root,target,code["commit"])
        require_frozen_code(code)
        target.rename(out)
    print(json.dumps(summary,sort_keys=True))
    return summary
