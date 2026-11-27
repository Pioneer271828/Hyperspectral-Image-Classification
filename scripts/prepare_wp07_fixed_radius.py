"""Zero-update scale-16 geometry and exact scoring using the original released bank."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from research_runtime import code_snapshot, require_frozen_code
from transfer import native_scale_device, p4_runtime_device as p4
from transfer.development_block_probe import VIEWS
from transfer.g3_training import state_hash
from transfer.native_released_real import FIXED_RADII, ReleasedBankValidation, registered_case
from transfer.native_scale_observation import forward
from transfer.native_scale_training import evaluate_validation
from transfer.wp07_fixed_radius_registration import draft_from, original_input

FOCAL = {"xuzhou": (5, 6), "whu-honghu": (15, 21)}


def require(check, message):
    if not check:
        raise ValueError(message)


def geometry(q_tuple, near_tuple, wide_tuple, tile_cells):
    """Exact Boolean composition using integer neighbor counts; no thresholds."""
    q_shape, q_index, q_value = q_tuple
    q = np.zeros(q_shape, dtype=bool)
    q[tuple(q_index)] = q_value > 0
    patterns, index, count = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    pattern_i = patterns.astype(np.int64)
    details = []
    for a_index, a_value in (near_tuple, wide_tuple):
        a = np.zeros((q_shape[1], q_shape[1]), dtype=bool)
        a[tuple(a_index)] = a_value > 0
        require(np.diag(a).all() and a.sum() > 0, "Expected positive self loops")
        reach = (a.astype(np.int64) @ a) > 0
        pixel = (pattern_i @ reach @ pattern_i.T) > 0
        details.append((a, reach, pixel))
    require(all(not (a & ~b).any() for a, b in zip(*details, strict=True)), "Wider radius removed structural support")
    one, two, pixels = [b & ~a for a, b in zip(*details, strict=True)]
    by_pattern = pixels.astype(np.int64) @ count
    return dict(regions=int(q_shape[1]), near_edges=int(details[0][0].sum()), wide_edges=int(details[1][0].sum()),
                new_one_hop=int(one.sum()), new_two_hop=int(two.sum()),
                new_pixel_pairs=int(count @ by_pattern), pixel_pairs=int(q_shape[0] ** 2),
                focal_new_source_counts=[int(by_pattern[index[cell]]) for cell in tile_cells])


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


@torch.no_grad()
def inspect(root, parent, scene, out, code):
    start = perf_counter()
    original = original_input(root, parent, scene)
    candidate = draft_from(original, parent) if scene == "xuzhou" else None
    if candidate:
        case = registered_case(candidate, "xuzhou/64/1/radius1", engineering=False)
        provider = ReleasedBankValidation(root, candidate, case)
    else:
        case = registered_case(original, "whu-honghu/64/1/off", engineering=False)
        provider = ReleasedBankValidation(root, original, case)
    models = {arm: provider.model_factory(provider.baseline(64), arm, 7385) for arm in FIXED_RADII}
    hashes = {arm: state_hash(model) for arm, model in models.items()}
    require(len(set(hashes.values())) == 1, "Two radii failed to share exact pretrained state")
    configs = {arm: model.export_config()["backbone_kwargs"] for arm, model in models.items()}
    radius_keys = {"graph_radius", "learned_graph_radius"}
    require({arm: cfg["graph_radius"] for arm, cfg in configs.items()} == FIXED_RADII
            and all(cfg.get("learned_graph_radius", cfg["graph_radius"]) == cfg["graph_radius"]
                    for cfg in configs.values())
            and {k:v for k,v in configs["radius1"].items() if k not in radius_keys} ==
                {k:v for k,v in configs["radius2"].items() if k not in radius_keys},
            "Configuration differs beyond the registered radius")
    val = provider.validation_events(1)
    schedule = [dict(**event, factor=1, profile=None, condition="missing")
                for event in case["schedule"]]
    output_rows, score_rows = [], {}
    coverage = Counter()
    with native_scale_device.arithmetic(p4.CPU) as execution:
        execution.capture_values = True

        def infer(model, actual, role, condition):
            require(condition == "missing", "Only the original no-condition path is eligible")
            output, trace = forward(model, actual, code["commit"], role, execution=execution, graph_scale=16)
            q, a = execution.graphs
            require(trace["grid"][0] * trace["grid"][1] == trace["q_shape"][1], "Native graph grid differs")
            return output, trace, q, a

        def materialize(role, event):
            actual, labels, targets = provider.materialize(role, event, code["commit"])
            provider.validate_observation({}, actual, labels, targets, event)
            return actual, labels, targets

        kept = {}
        for role, events in (("devtrain", schedule), ("devval", val)):
            for ordinal, event in enumerate(events):
                actual, labels, targets = materialize(role, event)
                result = [infer(model, actual, role, event["condition"]) for model in models.values()]
                near, wide = result
                require(near[1]["q"] == wide[1]["q"] and near[1]["q_shape"] == wide[1]["q_shape"]
                        and near[1]["grid"] == wide[1]["grid"], "Changing radius changed assignment")
                selected = [(int(label), int(cell)) for (_, label), cell in zip(targets.points, targets.cells, strict=True)
                            if label in FOCAL[scene]]
                block = geometry((tuple(near[1]["q_shape"]), *near[2]), near[3], wide[3],
                                 [cell for _, cell in selected])
                added = block.pop("focal_new_source_counts")
                coverage[role, event["band"]] += len(targets.points)
                focal = {str(label): dict(n=sum(label == r for r, _ in selected),
                                            reached=sum(label == r and fresh > 0
                                                        for (r, _), fresh in zip(selected, added, strict=True)))
                         for label in FOCAL[scene]}
                output_rows.append(dict(role=role, band=event["band"], ordinal=ordinal, grid=near[1]["grid"],
                                        released_points=len(targets.points), focal=focal, **block))
                if role == "devval":
                    kept[actual.receipt["observation"]] = tuple((data[0], data[1], None) for data in result)
        for index, (arm, model) in enumerate(models.items()):
            score = evaluate_validation(
                model, val, 0, lambda event: materialize("devval", event),
                lambda actual, _role, _condition: kept[actual.receipt["observation"]][index],
                released=provider, detailed=True)
            score_rows[arm] = dict(fused_nll=score["fused_nll"], blocks=len(score["rows"]),
                                    denominator=sum(row["scores"]["fused"]["count"] for row in score["rows"]))
    require(all(state_hash(models[arm]) == proof for arm, proof in hashes.items()), "Read-only candidate state changed")
    expected = 45 if scene == "xuzhou" else 110
    require(set(coverage.values()) == {expected} and len(coverage) == 4, "Released train/dev denominators differ")
    if candidate:
        audits = []
        for seed in (64, 512, 2048):
            cases = [registered_case(candidate, f"xuzhou/{seed}/1/{arm}", engineering=False) for arm in FIXED_RADII]
            pair = [provider.model_factory(provider.baseline(seed), arm, seed+7321) for arm in FIXED_RADII]
            require(state_hash(pair[0]) == state_hash(pair[1]), "Mismatched initial state within the pair")
            audits.append(dict(seed=seed, initial_state=state_hash(pair[0]), schedule_equal=cases[0]["schedule"] == cases[1]["schedule"],
                               updates=62, selection_events=[0,31,62], gpu_label="LXC GPU0"))
        # The full preparation receipt contains private release coordinates/paths, so leave it in memory storage.
        write_new(out / "xuzhou-private-preflight.json", candidate)
    else:
        audits = []
    write_new(out / f"{scene}-geometry.json", dict(scene=scene, scale=16, factor=1, producer=code["commit"],
              original_preflight_sha256=parent["sha256"], real_updates=0, query_reads=0, raw_gt_reads=0,
              paired_draft=audits, initial_scoring=score_rows, blocks=output_rows, wall_seconds=perf_counter()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--parent", required=True, nargs=2)
    parser.add_argument("--scene", required=True, choices=FOCAL)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == args.expected_commit and args.scratch.resolve().is_relative_to(Path("/dev/shm")),
            "Expected candidate checkout and ephemeral output directory")
    root = args.runs.resolve(strict=True)
    parent = dict(zip(("path", "sha256"), args.parent, strict=True))
    torch.set_num_threads(1)
    inspect(root, parent, args.scene, args.scratch, code)


if __name__ == "__main__":
    main()
