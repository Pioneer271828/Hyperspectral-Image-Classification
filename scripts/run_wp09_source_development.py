"""Evaluate an authenticated source-bank known split without opening target or query labels."""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import combinations, product
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import wp09_source_development as known
from evaluation.wp09_stream_review import HISTORY
from model.research_config import digest
from research_runtime import code_snapshot, external_directory, hash_file, require_frozen_code
from scripts.run_wp06_frozen_donor import PROTOCOL as DONOR_PROTOCOL, checked, outputs, pavia
from transfer.development_block_probe import VIEWS
from transfer.g3_training import state_hash
from transfer.native_released_points import bind
from transfer.native_scale_observation import forward, from_bank


PROTOCOL = ROOT / "docs/references/wp09-known-development-protocol.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned_json(path, pin):
    return json.loads(checked(path, pin))


def historical(project, causal_file, protocol, source_pins):
    cfg = protocol["historical_wp09"]
    root = project / "runs"
    previous = (
        ("stream_review", root / "wp09-stream-review-20261120/combined-final.json"),
        ("registered_workflow", root / "wp09-registered-workflow-20261127/combined-final.json"),
    )
    old = [pinned_json(path, cfg[key]) for key,path in previous]
    first, last = [receipt["historical_closed_set"] for receipt in old]
    require(first == last and first["accuracy"] is None and first["recall_forgetting"] is None
            and first["scope"] == "paviaU_seen_training_regions_label_free",
            "Unrelated historical label-blind custody")
    causal = pinned_json(causal_file, cfg["causal"])
    require(causal["replay_predictions"] == 144 and causal["archived_full_plus_split"]["predictions"] == 288
            and causal["label_reads"] == causal["query_reads"] == 0 and causal["real_scope"] == "single_scene"
            and causal["execution_commit"] == first["execution_commit"],
            "Archive does not bind the verified predecessor-state assay")
    campaign = pinned_json(root / "wp09-online-tta-preparation01/registration/campaign.json", HISTORY["campaign"])
    p = campaign["provenance"]
    provenance = pinned_json(Path(p["path"]),p["sha256"])
    frames = campaign["registrations"]
    require(provenance["kind"] == "e4b_pavia_development" and provenance["selected_step"] == 7
            and len(frames) == 24 and set(provenance["observations"]) == {"A","B"},
            "Old source or cohort differs")
    for row in frames.values():
        record = pinned_json(Path(row["path"]), row["sha256"])
        require(record["class_ids"] == provenance["class_ids"] == protocol["source"]["class_ids"]
                and record["provenance"] == p and record["observations"] == provenance["observations"]
                and record["source"] == provenance["source"] and len(record["frames"]) == 6,
                "Archived stream has a foreign class, model, frame, or exposure identity")
    publication = pinned_json(root/"wp02-paviau-bank-nov18.json",source_pins["publication"])
    roles = {row["tile"]:row["role"] for row in publication["audit"]["blocks"]}
    require(roles[0] == roles[1] == "devtrain" and publication["audit"]["legacy_equal"] == [0,1],
            "Historical observed roles changed")
    return dict(historical_pavia=dict(status="unscorable", reason="no matching scoring-purpose release",
                  model_step=7, known_class_order=first["class_ids"], original_blocks=2,
                  roles=["devtrain","devtrain"], three_orders_and_two_reset_modes=True, arms=4,
                  event_denominator_old_full_and_split=288, causal_references=144,
                  unique_eligible_score_points=0, frame_accuracy=None, worst_class=None, forgetting=None,
                  frozen_anchor_scope="two original label-blind observations, no scoring release",
                  no_new_historical_forward=True, population_sha256=first["population"]),
                xuzhou=dict(status="no_bound_real_stream_or_anchor_receipt",score_points=0),
                honghu=dict(status="no_bound_real_stream_or_anchor_receipt",score_points=0),
                original_archive_pins={key:cfg[key] for key in ("stream_review","registered_workflow","causal")},
                history_custody_pins={key:HISTORY[key] for key in ("campaign","execution","audit")},
                additional_real_target_label_reads=0)


@torch.no_grad()
def representation(model, actual, role, cells, commit, graph_scale, heads):
    scene = actual.dataset
    observed = {}
    with ExitStack() as stack:
        for head, family in zip(heads, (model.heads,model.hgnn_heads,model.cnn_heads),strict=True):
            stack.callback(family[scene].register_forward_hook(
                lambda _,args,out,key=head: observed.__setitem__(key,(args[0],out))).remove)
        result,_ = forward(model, actual, commit, role, graph_scale=graph_scale)
    require(set(observed)==set(heads), "The frozen score head inputs were not observed")
    for i,head in enumerate(heads):
        require(torch.equal(observed[head][1].softmax(-1),result[i]),
                "Expected original raw logits in the frozen semantic order")
    return {head:{"features":observed[head][0][cells].numpy(),
                  "raw_logits":observed[head][1][cells].numpy()} for head in heads}


def released_samples(model, bank, rows, role, selected, commit, settings, heads):
    result = {}
    for row in rows:
        chosen = [(int(i),int(y)) for i,y in row["samples"] if selected is None or i in selected]
        if not chosen:
            continue
        bank.verify_authority(bank.pin)
        actual, verified = from_bank(bank,role,row["id"],VIEWS["full"],settings["factor"],commit)
        points = bind(actual, verified, commit, role)
        lookup = {idx:(int(cell),int(label)) for (idx,label), cell in zip(points.points,points.cells,strict=True)}
        require(all(lookup[i][1]==label for i,label in chosen), "Published source sample class changed")
        cells = [lookup[i][0] for i,_ in chosen]
        arrays = representation(model, actual, role, cells, commit, settings["graph_scale"], heads)
        for offset,(i,label) in enumerate(chosen):
            require(i not in result, "Source geometry has a repeated global sample")
            result[i]=dict(label=label, values={h:{k:arrays[h][k][offset] for k in arrays[h]} for h in heads})
    return result


def select(samples, ids, head, kind):
    return (np.stack([samples[i]["values"][head][kind] for i in ids]),
            np.asarray([samples[i]["label"] for i in ids], dtype=np.int64))


def run(args, protocol, code, output):
    source = protocol["source"]
    plan_rule = protocol["design"]
    donor_pins = json.loads(DONOR_PROTOCOL.read_bytes())["sources"]["paviaU"]
    history = historical(args.project, args.causal, protocol, donor_pins)
    base = pavia(args.project, donor_pins, source["model_seeds"])
    require(base.identity["bank"] == source["bank"], "Unexpected source-development release")
    fit_rows = [row for row in base.bank.role_rows("devtrain") if row["samples"]]
    fit_ids = {int(i) for row in fit_rows for i,_ in row["samples"]}
    shape_by_role = [{int(row["parent_tile"]) for row in rows} for rows in (fit_rows,base.rows)]
    require(len(fit_ids)== source["training_support_count"] and not shape_by_role[0]&shape_by_role[1],
            "Source prototype role overlaps held-out source development")
    classes = source["class_ids"]
    role_plan = known.choose_roles(base.rows, classes, plan_rule)
    calibration_ids = set(role_plan["calibration_pool"])
    eval_ids = role_plan["evaluation"]
    require(not fit_ids & (calibration_ids | set(eval_ids)) and not set(eval_ids)&calibration_ids,
            "Registered fitting/calibration/known evaluation overlap")
    outputs(output/"plan.private.json", role_plan)
    overlap = [dict(seeds=list(pair),points_in_common=len(set(items[0])&set(items[1])))
               for pair,items in ((pair,[role_plan["calibration_sets"][seed] for seed in pair])
                                  for pair in combinations(role_plan["calibration_sets"],2))]
    rows, private, disagreements, frozen_models = [], [], [], {}
    for model_seed,(model, model_receipt) in base.models.items():
        model_state = state_hash(model)
        train = released_samples(model,base.bank,fit_rows,"devtrain",None,code["commit"],source,plan_rule["heads"])
        require(Counter(row["label"] for row in train.values())==dict.fromkeys(classes,5),
                "Prototype role lost a source-training class")
        cal = released_samples(model,base.bank,base.rows,"devval",calibration_ids,code["commit"],source,plan_rule["heads"])
        require(set(train)==fit_ids and set(cal)==calibration_ids,"Authorized sample set changed")
        frozen, live = {}, {}
        for head,method in product(plan_rule["heads"],plan_rule["methods"]):
            fit = {}
            if method == "prototype_squared_distance":
                train_ids = sorted(fit_ids)
                x,y = select(train,train_ids,head,"features")
                fit = dict(fit=x,ids=[str(i) for i in train_ids],labels=y)
            scorer = known.KnownScorer(method,classes,model_state,head,**fit)
            live[head,method]=scorer
            thresholds = {}
            for cal_seed,ids in role_plan["calibration_sets"].items():
                x,y = select(cal,ids,head,scorer.kind)
                thresholds[cal_seed] = known.thresholds(scorer,x,y,ids,plan_rule["known_coverage"],
                                                       digest([role_plan,model_state,cal_seed]))
            frozen[f"{head}/{method}"] = dict(scorer=scorer.sha256, threshold=thresholds, known_class_axis=classes)
        frozen_file = output/f"source-freeze-{model_seed}.json"
        outputs(frozen_file,frozen)
        frozen_models[model_seed] = (model_state, cal, live, frozen, hash_file(frozen_file))
    # No evaluation-lattice forward can start until every candidate threshold is recorded.
    for model_seed,(model, model_receipt) in base.models.items():
        model_state, cal, live, frozen, freeze_sha = frozen_models[model_seed]
        frozen_file = output/f"source-freeze-{model_seed}.json"
        evaluation = released_samples(model,base.bank,base.rows,"devval",set(eval_ids),
                                     code["commit"],source,plan_rule["heads"])
        require(set(evaluation)==set(eval_ids) and hash_file(frozen_file)==freeze_sha,
                "Known evaluation or threshold seal changed")
        rejected_by_case = {}
        for (head,method),scorer in live.items():
            frozen_thresholds = frozen[f"{head}/{method}"]["threshold"]
            x, truth = select(evaluation,eval_ids,head,scorer.kind)
            scores, pred = scorer.score(x,input_kind=scorer.kind)
            for cal_seed, levels in frozen_thresholds.items():
                cx, cy = select(cal,role_plan["calibration_sets"][cal_seed],head,scorer.kind)
                public = dict(model_seed=model_seed, head=head, method=method, calibration_seed=int(cal_seed),
                              model_checkpoint=model_receipt["checkpoint"], frozen_thresholds_sha256=freeze_sha)
                private.append(dict(**public, calibration_scores=scorer.score(cx,input_kind=scorer.kind)[0].tolist(),
                    calibration_values=cx.tolist(), heldout_values=x.tolist(),
                    prototypes=None if scorer.prototypes is None else scorer.prototypes.tolist(),
                    calibration_duplicate_index=0, calibration_labels=cy.tolist(), scores=scores.tolist(),
                    predictions=pred.tolist(),truth=truth.tolist(),levels=levels))
                for goal,level in levels.items():
                    statistic, rejected = known.known_metrics(scores,pred,truth,classes,level["threshold"])
                    wrong_threshold = level["duplicate_threshold_invalid"]
                    changed = int(np.count_nonzero(rejected != (scores > wrong_threshold)))
                    rows.append(dict(**public, goal=float(goal),calibration_samples=len(cx), **level,
                                     invalid_duplicate_changes=changed, metrics=statistic))
                    rejected_by_case[(head,cal_seed,goal,method)] = rejected
        for head,cal_seed,goal in product(plan_rule["heads"],role_plan["calibration_sets"],map(str,plan_rule["known_coverage"])):
            votes = [rejected_by_case[head,cal_seed,goal,method] for method in plan_rule["methods"]]
            disagreements.append(dict(model_seed=model_seed,head=head,calibration_seed=int(cal_seed),goal=float(goal),
                eval_points=len(eval_ids),any_disagreement=int((np.any(votes,0)!=np.all(votes,0)).sum()),
                pairwise_disagreement=[int((a!=b).sum()) for a,b in combinations(votes,2)]))
        require(state_hash(model)==model_state, "Frozen known-source weights mutated")
    n = len(eval_ids)
    result = dict(commit=code["commit"],protocol_sha256=digest(protocol), history=history,
                  role_plan={k:role_plan[k] for k in ("eval_support","calibration_pool_support")},
                  source_fit_points=len(fit_ids), fixed_evaluation_unique=n, source_development_points=45,
                  parent_counts=dict(prototype_fit=len(shape_by_role[0]),calibration=len(role_plan["calibration_parents"]),
                                     heldout=len(role_plan["eval_parents"])),
                  calibration_unique_union=len(set().union(*map(set,role_plan["calibration_sets"].values()))),
                  calibration_overlap=overlap, rows=rows, disagreement=disagreements,
                  duplicate_policy="normal admission rejected each repeated identifier; extra weighted thresholds are invalid",
                  real_updates=0, unknown_labels_or_query_reads=0, official_unknown_e4c_admitted=False)
    outputs(output/"score.private.json",private)
    outputs(output/"summary.json",result)
    return dict(known_threshold_results=len(rows), heldout_known=n, historical_tta_score_points=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expected-commit",required=True)
    for name in ("project","causal","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args = p.parse_args()
    code = code_snapshot()
    require_frozen_code(code)
    require(sys.platform=="linux" and not torch.cuda.is_available() and code["commit"] == args.expected_commit,
            "Use the exact registered CPU checkout")
    out = external_directory(args.out)
    require(out.is_relative_to(Path("/dev/shm")) and not out.exists(), "Fresh LXC tmpfs output required")
    out.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with patch.object(torch.optim.Adam,"step",side_effect=AssertionError("Frozen inference only")):
        record = run(args,json.loads(PROTOCOL.read_bytes()),code,out)
    require_frozen_code(code)
    print(json.dumps(record,sort_keys=True))


if __name__ == "__main__":
    main()
