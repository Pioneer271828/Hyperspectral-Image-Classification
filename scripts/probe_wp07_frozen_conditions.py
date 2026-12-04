"""Read-only WP07 interventions confined to the approved selector input."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from measure_wp07_native_cost import BANDS, PRODUCER, inventory, require, sources, write
from model.research_config import digest
from research_runtime import hash_file, tensor_hash
from transfer import native_released_campaign as campaign
from transfer import native_scale_device as device
from transfer import p4_runtime_device as p4
from transfer.development_blocks import array_hash
from transfer.g3_training import state_hash
from transfer.native_released_capacity import condition_on_bank
from transfer.native_scale_campaign import packet, read
from transfer.native_scale_observation import forward, head_hashes
from transfer.shared_gpu_lease import observed_cuda_device, physical_lease

SENSITIVE = ("metadata", "joint", "constant_joint")
MODES = ("missing", "fixed", "same_descriptor_permuted")
UNAVAILABLE = {
    "verified_physical_match": "real_development_has_no_verified_wavelength_or_gsd",
    "matched_cross_observation_permutation": "real_release_admits_only_the_one_abstract_constant",
    "physical_wavelength_or_gsd_perturbation": "registered_perturbation_catalog_is_synthetic_only",
}


def reorder_descriptor(args):
    bands = args[0]
    require(bands.source_id == "joint_selector_constant_control_v1" and args[1:] == (.5, 1.0),
            "Only the admitted abstract constant descriptor can be reordered")
    renamed = bands.subset(tuple(reversed(range(len(bands.band_ids)))))
    require(renamed != bands and renamed.subset(tuple(reversed(range(len(bands.band_ids))))) == bands,
            "Permutation must preserve the complete condition")
    return (renamed, *args[1:])


def norm(value):
    return float(torch.linalg.vector_norm(value.to(torch.float64)))


def readout(model, context, actual, condition, execution, scale):
    backbone = model.backbone
    first = backbone.CNN_Branch[0]
    filters, supports, regions, encoder = {}, [], [], {}
    original_stage = backbone.graph_stage2

    def graph_stage2(features, adjacency, dataset=None):
        output = original_stage(features, adjacency, dataset)
        supports.append(tensor_hash(adjacency))
        regions.append(output.detach().clone())
        return output

    with ExitStack() as stack:
        stack.enter_context(patch.object(backbone, "graph_stage2", graph_stage2))
        if hasattr(first, "_filter"):
            original_filter = first._filter

            def spatial_filter(features, dilation):
                output = original_filter(features, dilation)
                require(dilation not in filters, "CNN candidate ran more than once")
                filters[dilation] = output.detach().clone()
                return output

            stack.enter_context(patch.object(first, "_filter", spatial_filter))
        for branch, module in (("cnn", getattr(first, "condition_encoder", None)),
                               ("graph", getattr(backbone, "range_encoder", None))):
            if module is None:
                continue
            if context == "same_descriptor_permuted":
                handle = module.register_forward_pre_hook(lambda _, args: reorder_descriptor(args))
                stack.callback(handle.remove)

            def record(_module, args, result, branch=branch):
                require(branch not in encoder, "Condition encoder evaluated more than once")
                bands, coverage, gsd = args
                encoder[branch] = dict(result=tensor_hash(result), encoded_l2=None if result is None else norm(result),
                                       has_physical_bands=(bands is not None and bands.wavelength_unit == "nm"
                                                           and bands.wavelength_quality == "verified"),
                                       has_coverage=coverage is not None, has_gsd=gsd is not None)

            handle = module.register_forward_hook(record)
            stack.callback(handle.remove)
        output, graph = forward(model, actual, PRODUCER, "devval", condition=condition, execution=execution,
                                graph_scale=scale)

    require(len(regions) == len(supports) == 1, "Expected one actual graph stage-2 output")
    features = {}
    for branch, trace in graph["weights"].items():
        scales = trace["scales"]
        weights = np.asarray(trace["weights"], dtype=np.float64).reshape(-1).tolist()
        candidates = ([filters[scale] for scale in scales] if branch == "cnn"
                      else list(regions[0].chunk(len(scales), dim=0)))
        require(len(weights) == len(candidates) and abs(sum(weights) - 1) < 1e-6,
                "Candidate traces do not match the actual branch")
        parts = [value * weight for value, weight in zip(candidates, weights, strict=True)]
        features[branch] = (scales, weights, candidates, parts)
    geometry = {key: value for key, value in graph.items() if key != "weights"}
    return output, graph, geometry, supports[0], features, encoder


def compare_features(reference, changed):
    require(reference.keys() == changed.keys(), "Condition changed the branch inventory")
    panel = {}
    for branch, (scales, weights, candidates, parts) in changed.items():
        old_scales, old_weights, old_candidates, old_parts = reference[branch]
        require(scales == old_scales and all(torch.equal(a, b) for a, b in zip(candidates, old_candidates, strict=True)),
                "Condition affected an unweighted scale candidate")
        panel[branch] = dict(candidates_equal=True, weights_l1=sum(abs(a-b) for a,b in zip(weights, old_weights, strict=True)),
                             delta_l2=norm(sum(parts)-sum(old_parts)), branch_mix_l2=norm(sum(parts)),
                             scale_rows=[dict(scale=scale, weight=weight, weight_delta=weight-old_weight,
                                              unweighted_l2=norm(value), weighted_l2=norm(part),
                                              weighted_delta_l2=norm(part-old_part))
                                         for scale, weight, old_weight, value, part, old_part in
                                         zip(scales, weights, old_weights, candidates, parts, old_parts, strict=True)],
                             endpoint_candidates_equal=all(torch.equal(candidates[0], other) for other in candidates[1:]))
    return panel


def point_panel(guard, output, targets, original_output):
    results = {}
    for index, (head, scored) in enumerate(guard.scores(output, targets, detailed=True).items()):
        confusion = np.asarray(scored["point_confusion"])
        x, y = output[index], original_output[index]
        cells = torch.as_tensor(targets.cells, dtype=torch.long, device=x.device)
        moves = int((x[cells].argmax(dim=1) != y[cells].argmax(dim=1)).sum())
        results[head] = dict(nll_sum=scored["nll_sum"], n=scored["count"],
                             points_sha=scored["point_prediction_sha256"], support=confusion.sum(1).tolist(),
                             correct=confusion.diagonal().tolist(), changed_points=moves,
                             max_output_delta=float((x-y).abs().max()))
    return results


def run_case(args, row, plan_row, code, pins, case, release, execution):
    key = row["case"]
    guard, _ = campaign.authorized_case(args.root, case, release, code, intake=None)
    resume = read(pins[key, "resume"], args.root)
    spec = read(resume["registration"], args.root)
    saved = packet(resume["checkpoint"], args.root)
    audit = read(pins[key, "audit"], args.root)
    scene, seed, factor, arm = (row[k] for k in ("scene", "seed", "factor", "variant"))
    require(saved["registration"] == digest(spec) and saved["selected"]["step"] == row["step"] == saved["cursor"]
            and execution.numeric == spec["numeric"] and spec["registered_graph_scale"] == 100
            and spec["classes"] in (9, 22), "Checkpoint or original physical arithmetic differs")
    require(guard.contract(spec["classes"], seed, arm, factor, PRODUCER, numeric=execution.numeric) == spec,
            "Frozen development contract changed")
    model = guard.model_factory(guard.baseline(seed), arm, spec["module_seed"]).eval()
    require(state_hash(model) == spec["initialization"]["state"], "Original state cannot be reconstructed")
    model.load_state_dict(saved["selected"]["state"], strict=True)
    require(state_hash(model) == row["state"], "Selected weight hash differs")
    model.to(execution.device)
    original_mode = "fixed" if arm == "constant_joint" else "missing"
    originals = {(item["tile"], item["band"]): item for item in audit["validation"]["rows"]}
    summaries = defaultdict(list)
    observed = []
    for event_index, event in enumerate(spec["validation"]):
        identity = (event["tile"], event["band"])
        if list(identity) not in plan_row["events"]:
            continue
        observed.append(list(identity))
        band = event["band"]
        sealed = originals[identity]
        actual, labels, targets = guard.materialize("devval", event, PRODUCER)
        guard.validate_observation(spec, actual, labels, targets, event)
        require(actual.receipt["observation"] == sealed["observation"] and array_hash(labels) == sealed["labels"]
                and targets.summary() == sealed["released"] and
                guard.stage_evidence(actual)["historical_observation"] == sealed["historical_observation"],
                "Fixed observation and released point identities differ")
        original_condition = guard.selection_condition(actual, spec)
        require(digest(None if original_condition is None else original_condition.source_key) ==
                digest(sealed["condition_key"]), "Original condition changed")
        fixed = condition_on_bank(actual, "constant_joint")
        by_mode = {}
        for mode in (original_mode, *(name for name in MODES if name != original_mode)):
            condition = None if mode == "missing" else fixed
            out, graph, geometry, support, features, enc = readout(
                model, mode, actual, condition, execution, spec["registered_graph_scale"])
            if mode == original_mode:
                require(graph == sealed["graph"] and head_hashes(out, actual) == sealed["heads"],
                        "The original frozen forward does not replay exactly")
                base_out, base_geometry, base_support, base_features = out, geometry, support, features
            else:
                require(geometry == base_geometry and support == base_support, "Condition changed graph supports")
            panel = point_panel(guard, out, targets, base_out)
            if mode == original_mode:
                require(all(panel[head]["points_sha"] == score["point_prediction_sha256"]
                            for head, score in sealed["scores"].items()), "Frozen released point logits differ")
            for branch, stats in enc.items():
                require((stats["result"] is None) == (mode == "missing") and
                        all(stats[name] == (mode != "missing") for name in
                            ("has_physical_bands", "has_gsd", "has_coverage")),
                        f"The condition did not reach the admitted {branch} encoder input")
            features = compare_features(base_features, features)
            by_mode[mode] = dict(branches=features, heads=panel, encoder=enc,
                                 output_hash=head_hashes(out, actual))
        require(by_mode["fixed"] == by_mode["same_descriptor_permuted"],
                "Permuting the same descriptor changed an encoder, route, scale, or output")
        if arm not in SENSITIVE:
            require(by_mode["fixed"] == by_mode["missing"], "A condition-independent control changed")
        # Ordinals and aggregates only. Released point coordinates are omitted.
        for mode, summary in by_mode.items():
            summaries[band, mode].append(dict(ordinal=event_index, **summary))
    require(observed == plan_row["events"] and state_hash(model) == row["state"], "Registered coverage or model state changed")
    return {**{k: v for k, v in row.items() if k not in ("tile", "pixels", "device")},
            "status": "verified", "original": original_mode, "coverage": plan_row["coverage"],
            "plan_sha256": hash_file(args.out / "plan.json"),
            "views": [{"band": band, "condition": mode, "blocks": blocks}
                      for (band, mode), blocks in sorted(summaries.items())]}


def plan(args, cases, pins):
    rows = inventory(args, cases, pins)
    panels = {}
    for row in rows:
        audit = read(pins[row["case"], "audit"], args.root)
        seen = audit["validation"]["rows"]
        all_blocks = row["variant"] in SENSITIVE
        events = [[event["tile"], event["band"]] for event in seen if all_blocks or event["tile"] == row["tile"]]
        require(len(events) >= 2 and len(events) % 2 == 0, "Each original case must contain both band views")
        panels[row["case"]] = dict(coverage="all_development_blocks" if all_blocks else "representative_negative",
                                   events=events)
    return dict(schema="wp07_frozen_selector_study_v1", cases=rows, panels=panels, modes=MODES,
                expected_forwards=sum(len(p["events"]) for p in panels.values()) * len(MODES),
                replayed_training_updates=0, query_reads=0, raw_gt_reads=0, unavailable=UNAVAILABLE,
                accuracy_table_sha256=hash_file(args.accuracy), producer=PRODUCER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("accuracy", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    require(args.out.resolve().is_relative_to(Path("/dev/shm")), "Use only temporary memory for real outputs")
    code, pins, matrix, released = sources(args)
    cases = {item["id"]: item for item in matrix["cases"]}
    if args.gpu is None:
        require(not (args.out / "plan.json").exists(), "The original study plan is frozen")
        frozen = plan(args, list(cases.values()), pins)
        write(args.out / "plan.json", frozen)
        print(f"planned cases={len(frozen['cases'])} forwards={frozen['expected_forwards']}", flush=True)
        return
    frozen = json.loads((args.out / "plan.json").read_bytes())
    lane = [row for row in frozen["cases"] if row["device"] == args.gpu]
    require(len(lane) == 57, "Expected 57 original cases per lane")
    folder = args.out / args.gpu
    folder.mkdir(exist_ok=True)
    with (physical_lease(args.gpu), device.arithmetic(p4.CUDA_FP64_WEIGHT, args.gpu,
                                                     enforce_resource_thresholds=False) as execution,
          torch.inference_mode()):
        observed_cuda_device(args.gpu)
        for index, row in enumerate(lane):
            dest = folder / f"{index:03d}.json"
            if dest.exists() and json.loads(dest.read_bytes())["status"] == "verified":
                continue
            started = perf_counter()
            key = row["case"]
            try:
                result = run_case(args, row, frozen["panels"][key], code, pins, cases[key], released[key], execution)
            except (ValueError, RuntimeError, FileNotFoundError, OSError) as error:
                result = dict(case=key, status="failed", reason=str(error))
            result["seconds"] = perf_counter() - started
            write(dest, result)
            print(f"{index+1}/{len(lane)} {key} {result['status']} {result.get('reason', '')}", flush=True)


if __name__ == "__main__":
    main()
