"""Score the frozen WP04 cases once on a pinned independent development roster."""

import csv
from fractions import Fraction
import json
from statistics import stdev

import torch

from evaluation.classification_metrics import classification_metrics
from evaluation.wp12_graph_aux_freeze import inputs, publish_directory, relative_case, verified_model, verify_freeze
from evaluation.wp12_graph_aux_windows import authorization, owned_file, read_confirmed_labels, require, verify_windows
from joint_baseline import NAMES, forward
from joint_graph_aux_study import ARMS, COUNTS, SEEDS, pinned
from model.bn_calibration import state_digest
from research_runtime import ROOT, external_directory, hash_file, require_frozen_code, write_json


RULES = ROOT / "docs/references/wp12-graph-aux-development.json"
PRIMARY, GRAPH, THREE = ARMS
CONTRASTS = ((GRAPH, PRIMARY), (GRAPH, THREE), (PRIMARY, THREE))


def score_model(model, windows, labels, case, device):
    records, decisions = [], {}
    with torch.inference_mode():
        for scene in NAMES:
            window = windows[scene]
            item = {name: value.to(device) if torch.is_tensor(value) else value
                    for name, value in window["item"].items()}
            active = window["local"].to(device)
            truth = labels[scene]
            outputs = forward(model, scene, item) if len(truth) else ()
            for head in ("fused", "graph", "cnn"):
                trained = head in case["trained_heads"]
                row = dict(seed=case["seed"], arm=case["arm"], scene=scene, head=head, trained=trained,
                           metrics=None, reason="untrained_head" if not trained else "empty_window")
                if trained and len(truth):
                    q = outputs[("fused", "graph", "cnn").index(head)][active].cpu()
                    require(q.shape == (len(truth), COUNTS[scene]) and torch.isfinite(q).all()
                            and torch.all((q >= 0) & (q <= 1))
                            and torch.allclose(q.sum(1), torch.ones(len(truth), dtype=q.dtype), atol=1e-6, rtol=1e-5),
                            "Nonfinite or noncanonical probability axis")
                    predicted = q.argmax(dim=1) + 1
                    metrics = classification_metrics(truth.numpy(), predicted.numpy(), list(range(1, COUNTS[scene] + 1)))
                    true_q = q[torch.arange(len(truth)), truth - 1]
                    row.update(metrics=dict(metrics, nll=float(-true_q.clamp_min(1e-8).log().mean())), reason=None)
                    decisions[scene, head] = predicted
                records.append(row)
    return records, decisions


def paired_table(rows, predictions, labels, windows, rules):
    """Use same-point counts and exact fractions for all predeclared boundaries."""
    fused = {(r["seed"], r["arm"], r["scene"]): r["metrics"] for r in rows if r["head"] == "fused"}
    all_points = [(scene, c) for scene in NAMES for c in range(1, COUNTS[scene] + 1)]
    floor = rules["class_count_floor"]
    supports = {(scene, c): windows[scene]["row"]["class_support"][c - 1] for scene, c in all_points}
    eligible = [cell for cell in all_points if supports[cell] >= floor]
    all_scene_points = all(len(labels[n]) for n in NAMES)
    minimum_defined = all(any(n == scene for n, _ in eligible) for scene in NAMES)
    class_rows, scene_rows, summaries = [], [], []
    for candidate, baseline in CONTRASTS:
        macro_deltas, recalls = [], {arm: {cell: [] for cell in eligible} for arm in (candidate, baseline)}
        for seed in SEEDS:
            scene_deltas = []
            for scene in NAMES:
                a, b = (fused[seed, arm, scene] for arm in (candidate, baseline))
                n = len(labels[scene])
                correct = [(predictions[seed, arm, scene] == labels[scene]) if n
                           else torch.zeros(0, dtype=torch.bool) for arm in (candidate, baseline)]
                a_hit, b_hit = (int(v.sum()) for v in correct)
                if n:
                    scene_deltas.append(Fraction(a_hit - b_hit, n))
                scene_rows.append(dict(candidate=candidate, baseline=baseline, seed=seed, scene=scene, support=n,
                                       candidate_correct=a_hit, baseline_correct=b_hit,
                                       oa_delta_pp=float(100 * scene_deltas[-1]) if n else None))
                for c in range(1, COUNTS[scene] + 1):
                    cell = (scene, c)
                    support = supports[cell]
                    ta, tb = (int(m["confusion_matrix"][c - 1][c - 1]) if n else 0 for m in (a, b))
                    member = labels[scene] == c
                    gain = int((correct[0] & ~correct[1] & member).sum())
                    loss = int((~correct[0] & correct[1] & member).sum())
                    require(int(member.sum()) == support and gain - loss == ta - tb,
                            "Same-point counts differ from the confusion table")
                    qualifies = support >= floor
                    if qualifies:
                        recalls[candidate][cell].append(Fraction(ta, support))
                        recalls[baseline][cell].append(Fraction(tb, support))
                    class_rows.append(dict(candidate=candidate, baseline=baseline, seed=seed, scene=scene,
                                           class_id=c, support=support, candidate_correct=ta, baseline_correct=tb,
                                           gained_correct=gain, lost_correct=loss, eligible=qualifies,
                                           resolution_pp=100 / support if qualifies else None,
                                           recall_delta_pp=100 * (ta - tb) / support if qualifies else None))
            if all_scene_points:
                macro_deltas.append(sum(scene_deltas) / len(NAMES))
        means = {arm: {cell: sum(values) / len(SEEDS) for cell, values in classes.items()}
                 for arm, classes in recalls.items()}
        macro = sum(macro_deltas) / len(SEEDS) if all_scene_points else None
        minima = {arm: min(cells.values()) if minimum_defined else None for arm, cells in means.items()}
        minimum_delta = minima[candidate] - minima[baseline] if minimum_defined else None
        summaries.append(dict(candidate=candidate, baseline=baseline,
                              paired_macro_oa_delta_pp=[float(100 * diff) for diff in macro_deltas],
                              macro_oa_delta_pp=float(100 * macro) if macro is not None else None,
                              paired_macro_oa_sd_pp=stdev([float(100 * diff) for diff in macro_deltas])
                              if macro_deltas else None,
                              minimum_class_mean_recall={arm: float(v) if v is not None else None
                                                         for arm, v in minima.items()},
                              minimum_class_mean_recall_delta_pp=float(100 * minimum_delta)
                              if minimum_delta is not None else None))
        if (candidate, baseline) == (GRAPH, PRIMARY):
            macro_pass = macro >= 0 if macro is not None else None
            minimum_pass = minimum_delta > 0 if minimum_delta is not None else None
            guards = []
            guard = rules["focus_guard"]
            for scene in NAMES:
                for c in guard.get(scene, []):
                    cell = (scene, c)
                    delta = 100 * (means[candidate][cell] - means[baseline][cell]) if cell in eligible else None
                    guards.append(dict(scene=scene, class_id=c, support=supports[cell],
                                       delta_pp=float(delta) if delta is not None else None,
                                       passed=delta >= guard["delta_floor_pp"] if delta is not None else None))
    checks = [macro_pass, minimum_pass]
    combined = [*checks, *(r["passed"] for r in guards)]
    hypothesis = verdict(checks)
    decision = dict(hypothesis=hypothesis, disposition=verdict(combined), macro_oa_passed=macro_pass,
                    minimum_recall_passed=minimum_pass, focus_guards=guards,
                    eligible_classes=len(eligible), declared_classes=len(all_points),
                    full_class_coverage=len(eligible) == len(all_points),
                    unqualified_classes=[{"scene": n, "class_id": c, "support": supports[n, c]}
                                         for n, c in all_points if (n, c) not in eligible],
                    statistical_power=None)
    return scene_rows, class_rows, summaries, decision


def verdict(checks):
    if False in checks:
        return "failed"
    return "passed" if all(checks) else "indeterminate"


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args, source):
    plan, items, provenance, source_hash = inputs(args, source)
    require(plan["profile"] != "engineering" or args.device == "cpu", "Engineering scores require CPU")
    directory = external_directory(args.frozen)
    expected = dict(schema="wp12_graph_aux_freeze_v1", reviewer=source["commit"], producer=plan["producer"],
                    producer_source_sha256=source_hash, batch_sha256=args.batch_sha256,
                    plan_sha256=args.plan_sha256, train_release_sha256=args.train_release_sha256)
    frozen = verify_freeze(directory, args.freeze_sha256, expected, plan)
    release_root, window_sha, declarations = authorization(args.windows, args.approval_sha256, plan,
                                                           args.plan_sha256, external_directory(args.train_release),
                                                           provenance)
    rules = json.loads(RULES.read_bytes())
    receipt = dict(schema="wp12_graph_aux_development_score_v1", reviewer=source["commit"], device=args.device,
                   profile=plan["profile"], freeze_sha256=args.freeze_sha256, window_sha256=window_sha,
                   approval_sha256=args.approval_sha256, rules_sha256=hash_file(RULES),
                   cases=9, score_role=rules["role"], optimizer_updates=0, recalibrations=0,
                   raw_gt_reads=0, historical_formal_query_reads=0)
    out = external_directory(args.out)
    members = {"summary.json", "scores.json", "paired-scenes.csv", "paired-classes.csv"}
    if plan["profile"] == "engineering":
        members.add("synthetic-decisions.json")
    if out.exists():
        path = owned_file(out, "receipt.json")
        previous = json.loads(path.read_bytes())
        require(set(previous) == set(receipt) | {"outputs"}
                and all(previous[k] == v for k, v in receipt.items()) and set(previous["outputs"]) == members,
                "Existing score belongs to a different sealed evaluation")
        require(all(hash_file(owned_file(out, k)) == v for k, v in previous["outputs"].items()),
                "Existing score artifact changed")
        return hash_file(path)
    windows = verify_windows(release_root, declarations, items, plan, rules)
    labels = read_confirmed_labels(release_root, windows)
    with publish_directory(out) as stage:
        scores, fused, synthetic = [], {}, []
        for case, row in zip(plan["cases"], frozen["cases"], strict=True):
            model = verified_model(directory / relative_case(case), row["files"], case, items,
                                   (plan["producer"], source_hash), provenance, row["selected_step"],
                                   device=args.device)
            require(state_digest(model) == row["state_sha256"], "Selected model differs from its frozen state")
            reads, predictions = score_model(model, windows, labels, case, args.device)
            require(state_digest(model) == row["state_sha256"], "Development scoring changed the frozen state")
            for value in reads:
                value["state_sha256"] = row["state_sha256"]
                value["selected_step"] = row["selected_step"]
            scores.extend(reads)
            for (scene, head), prediction in predictions.items():
                if head == "fused":
                    fused[case["seed"], case["arm"], scene] = prediction
                if plan["profile"] == "engineering":
                    synthetic.append(dict(seed=case["seed"], arm=case["arm"], scene=scene, head=head,
                                          prediction=prediction.tolist()))
        by_scene, by_class, paired, decision = paired_table(scores, fused, labels, windows, rules)
        contents = {n: dict(grid_id=w["row"]["grid_id"], class_ids=w["row"]["class_ids"],
                            class_support=w["row"]["class_support"], point_count=len(w["local"]),
                            input_sha256=w["input_sha256"], graph=w["graph"], preprocessing=w["preprocessing"])
                    for n, w in windows.items()}
        write_json(stage / "summary.json", dict(decision=decision, paired=paired, windows=contents,
                                               classification_scope=receipt["score_role"],
                                               interpretation=rules["class_count_floor_interpretation"]))
        write_json(stage / "scores.json", scores)
        write_table(stage / "paired-scenes.csv", by_scene)
        write_table(stage / "paired-classes.csv", by_class)
        if plan["profile"] == "engineering":
            write_json(stage / "synthetic-decisions.json", dict(labels={n: labels[n].tolist() for n in NAMES},
                                                              points={n: windows[n]["row"]["points"] for n in NAMES},
                                                              predictions=synthetic))
        verify_freeze(directory, args.freeze_sha256, expected, plan)
        require_frozen_code(source)
        receipt["outputs"] = {name: hash_file(stage / name) for name in sorted(members)}
        write_json(stage / "receipt.json", receipt)
    return hash_file(out / "receipt.json")
