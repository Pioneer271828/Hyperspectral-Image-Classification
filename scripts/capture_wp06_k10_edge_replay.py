"""Replay only the authenticated K10 development roles with the historical model."""

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from g4_full_supervision_development import check_files
from g4_matched_target_study import METHODS
from g4_support_sensitivity_development import load_overlay
from joint_baseline import _item_fingerprint
from k10_matched_edges import ARMS, cut_edges, plan_masks, require, sparse_graph
from loadData.dataset_registry import file_hash
from m4_full_target_runtime import TARGET_ARITHMETIC
from m4_ordered_source import OrderedValidation, ordered_mm
from model.checkpoint_io import load_model_checkpoint
from research_runtime import tensor_hash
from target_bn_calibration import CONTEXT, GRAPH_POLICY, verify_target_binding
from target_initialization import state_id
from target_training import features, observation as bound_observation, selected_outputs


SCENES = ("paviaU", "xuzhou", "whu-honghu")
HEADS = ("fused", "graph", "cnn")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def distinct_role_centers(q, shape):
    rows, regions = q.indices()
    require(torch.equal(rows, torch.arange(q.shape[0])) and torch.all(q.values() == 1),
            "Historic hard Q membership differs")
    require(q.shape[0] == shape[0] * shape[1], "Foreign image shape")
    positions = rows.numpy()
    members = regions.numpy()
    count = np.bincount(members, minlength=q.shape[1])
    require((count > 0).all(), "A frozen region is empty")
    return np.column_stack([np.bincount(members, weights=coords) / count
                            for coords in divmod(positions, shape[1])])


def verify_masks(graph, centers, masks, contract):
    """Recount exact integer degree and distance bins independently of enumeration."""
    n = graph.shape[0]
    original = dict(zip(zip(*graph.indices().tolist()), graph.values().tolist(), strict=True))
    mask_stats, expected = {}, None
    for arm, mask in masks.items():
        removed = [divmod(edge, n) for edge in mask]
        require(len(removed) == len(set(removed)) and all(r != c and (r, c) in original for r, c in removed),
                "Foreign intervention edges")
        candidates = set(removed)
        degrees = (Counter(r for r, _ in removed), Counter(c for _, c in removed))
        hist = Counter(sum(float(np.sum((centers[r] - centers[c]) ** 2)) >= b*b
                           for b in contract["distance_bins_pixels"]) for r, c in removed)
        if removed:
            if expected is None:
                expected = (*degrees, hist)
            require((*degrees, hist) == expected and max(degrees[0].values()) == max(degrees[1].values()) == 1,
                    "The directed degree or distance distribution is unmatched")
        cut = cut_edges(graph, mask)
        observed = dict(zip(zip(*cut.indices().tolist()), cut.values().tolist(), strict=True))
        require(observed == {edge: weight for edge, weight in original.items() if edge not in candidates},
                "An edge outside the mask changed")
        mask_stats[arm] = dict(edge_count=cut._nnz(), removed=len(mask), distance_bins=dict(sorted(hist.items())),
                               removed_weight=sum(original[edge] for edge in removed),
                               affected_receivers=len(degrees[0]), affected_senders=len(degrees[1]),
                               reciprocal_removed=sum((c, r) in candidates for r, c in removed))
    if len(masks) == len(ARMS):
        require(len({tuple(m) for m in masks.values()}) == len(ARMS) and
                mask_stats["important"]["removed_weight"] > mask_stats["matched_random"]["removed_weight"] >
                mask_stats["low_weight"]["removed_weight"], "Importance and control ordering differs")
    return mask_stats


def capture_native(model, scene, item, roles):
    observed = {}
    def watch(name, method):
        def wrapped(*args, **kwargs):
            require(name not in observed, f"Repeated native call {name}")
            result = method(*args, **kwargs)
            observed[name] = (args, result)
            return result
        return wrapped
    with patch.object(model.backbone, "graph_stage2", watch("graph", model.backbone.graph_stage2)), \
         patch.object(model.backbone, "forward_stages", watch("stages", model.backbone.forward_stages)):
        returned = features(model, scene, item)
    graph_input, a2 = observed["graph"][0][:2]
    q = observed["stages"][0][2].coalesce()
    c = {role: returned[2][indices].contiguous() for role, indices in roles.items()}
    selected = tuple(value[roles["val"]] for value in returned)
    outputs = selected_outputs(model, scene, item, "val", selected)
    return q, graph_input, sparse_graph(a2), c, outputs


class SparseAudit(TorchFunctionMode):
    def __init__(self, ordered):
        self.ordered = ordered
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.sparse.mm:
            require(not kwargs and len(args) == 2, "The native graph operator call changed")
            output = ordered_mm(*args) if self.ordered else func(*args)
            self.calls.append((*args, output))
            return output
        return func(*args, **(kwargs or {}))


def render(model, scene, graph_inputs, graph, q, cnn, roles, ordered, *, logits=False):
    audit = SparseAudit(ordered)
    started = perf_counter()
    with audit:
        graph_features = model.backbone.graph_stage2(graph_inputs, graph, scene)
    stage_seconds = perf_counter() - started
    require(len(audit.calls) == 1, "Stage 2 did not execute the expected single graph multiply")
    consumed, messages, actual = audit.calls[0]
    require(tensor_hash(consumed) == tensor_hash(graph) and torch.equal(actual, graph_features),
            "Native stage 2 did not use the selected graph")
    # Independent sparse edge accumulation, using the actual projected messages.
    dst, src = consumed.indices().numpy()
    projected = messages.numpy().astype(np.float64)
    expected = np.zeros_like(projected)
    np.add.at(expected, dst, projected[src] * consumed.values().numpy()[:, None])
    np.testing.assert_allclose(graph_features.numpy(), expected, rtol=2e-5, atol=4e-6)
    residual = float(np.max(np.abs(graph_features.numpy() - expected)))
    regions = q.indices()[1]
    inputs = {}
    for role, ids in roles.items():
        graph_view = graph_features[regions[ids]]
        fused = model.backbone.fuse_features(cnn[role], graph_view)
        inputs[role] = (fused, graph_view, cnn[role])
    outputs = model.predict_features(scene, *inputs["val"], return_logits=logits)
    return inputs, outputs, graph_features, messages, stage_seconds, residual


def complete_case(root, key, identity, artifact="selected-roles.pt"):
    case = root / key
    if not case.exists():
        return False
    receipt = read(case / "receipt.json")
    require(receipt["identity"] == identity and
            file_hash(case / artifact) == receipt["feature_sha256"], "Completed capture does not verify")
    return True


def historical_probability_diagnostic(current, historical, labels):
    report = {}
    for name, new, old in zip(HEADS, current, historical, strict=True):
        require(new.shape == old.shape and torch.isfinite(new).all() and torch.isfinite(old).all(),
                "Malformed historical comparison probabilities")
        actual, previous = new.argmax(1), old.argmax(1)
        report[name] = dict(max_abs_probability_difference=float((new - old).abs().max()),
                            prior_tolerance_pass=bool(torch.allclose(new, old, rtol=1e-4, atol=1e-5)),
                            class_changes=int((actual != previous).sum()),
                            cpu_correct=int((actual == labels).sum()),
                            historical_gpu_correct=int((previous == labels).sum()))
    return report


@torch.no_grad()
def replay(args, *, consumer=None, extra_sources=()):
    contract = read(args.protocol)
    producer = subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip()
    require(producer == contract["source_commit"] and not subprocess.check_output(("git", "status", "--porcelain")),
            "Use the pinned clean historical producer")
    plan_path, capture_path = args.source / "plan.json", args.prior / "capture.json"
    check_files({plan_path: contract["source_plan_sha256"], capture_path: contract["source_capture_sha256"]})
    plan, capture = read(plan_path), read(capture_path)
    require(not plan["query_access"] and not plan["raw_gt_access"] and not capture["query_access"],
            "Only sealed development roles are allowed")
    metadata = {r["role"]: r for r in capture["rows"]}
    code = Path(__file__).read_bytes()
    selector = Path(plan_masks.__code__.co_filename).read_bytes()
    additional = b"".join(Path(path).read_bytes() for path in extra_sources)
    run_sha = sha256(args.protocol.read_bytes() + code + selector + additional).hexdigest()
    require(not args.out.resolve().is_relative_to(args.source.resolve()) and
            not args.out.resolve().is_relative_to(args.prior.resolve()), "Use scratch outside the source archives")
    args.out.mkdir(parents=True, exist_ok=True)
    for scene, split, seed in product(SCENES, contract["support_splits"], contract["model_seeds"]):
        key = f"{scene}-{seed}-{split}"
        if args.only and key not in args.only:
            continue
        started = perf_counter()
        desc = plan["scenes"][scene]
        role_spec = desc["overlays"][str(split)]
        graph_spec = desc["observation"]
        case = args.source / f"{scene}-{seed}" / f"support{split}"
        result_path = case / "result.json"
        check_files({result_path: capture["pins"][str(result_path)]})
        result = read(result_path)
        require(result["selected_step"] == contract["model_step"] and not result["test_scoring"] and
                result["settings"]["support_seed"] == split and result["settings"]["method"] == METHODS[1],
                "Foreign selected development checkpoint")
        files = {str(case / n): result["artifacts"][n] for n in
                 ("primary.pt", "primary.pt.json", "raw-validation-000121.pt", "selected-probabilities.pt")}
        files.update({graph_spec[n]: graph_spec[n + "_sha256"] for n in ("observation", "record")})
        files[role_spec["path"]] = role_spec["sha256"]
        require(all(capture["pins"].get(f) == h for f, h in files.items()), "Archive or approved role differs")
        check_files(files)
        identity = dict(run_sha256=run_sha, role=key, frozen=metadata[key]["frozen"])
        artifact = "coverage.json" if consumer is not None else "selected-roles.pt"
        if complete_case(args.out, key, identity, artifact):
            print(key, "verified completed", flush=True)
            continue
        observation = torch.load(graph_spec["observation"], map_location="cpu", weights_only=True)
        require(_item_fingerprint(observation) == read(graph_spec["record"])["prepared_fields"],
                "Pinned observation fingerprint differs")
        overlay = load_overlay(role_spec)
        roles = {role: overlay[f"{role}_indices"] for role in ("train", "val")}
        labels = {role: overlay[f"{role}_labels"] for role in roles}
        item = dict(observation, **overlay)
        model = load_model_checkpoint(case / "primary.pt", device="cpu")
        model.requires_grad_(False)
        require(state_id(model) == identity["frozen"] and not any(m.training for m in model.modules()),
                "Frozen producer parameters or evaluation mode differ")
        binding = model.training_config["target_bn_calibration"]
        require(binding["raw_source_file_sha256"] == files[str(case / "raw-validation-000121.pt")],
                "Calibrated checkpoint does not bind the original raw state")
        verify_target_binding(model, bound_observation(model, item), context=CONTEXT, graph_policy=GRAPH_POLICY,
                              source_state_sha256=binding["source_state_sha256"])
        arithmetic = model.training_config.get("target_validation_arithmetic")
        require(arithmetic in (None, TARGET_ARITHMETIC), "Unregistered historical validation arithmetic")
        ordered = arithmetic is not None
        with OrderedValidation() if ordered else nullcontext():
            q, graph_input, graph, cnn, current = capture_native(model, scene, item, roles)
        ref = torch.load(case / "selected-probabilities.pt", map_location="cpu", weights_only=True)[scene]["val"]
        historical = historical_probability_diagnostic(current, tuple(ref[name] for name in HEADS), labels["val"])
        centers = distinct_role_centers(q, role_spec["shape"])
        if consumer is not None:
            value = consumer(contract, model, scene, q, graph_input, graph, cnn, roles, labels["val"],
                             current, centers, ordered)
            require(state_id(model) == identity["frozen"] and all(p.grad is None for p in model.parameters()),
                    "Frozen backbone or buffers changed")
            with tempfile.TemporaryDirectory(dir=args.out, prefix=".staging-") as temp:
                staged = Path(temp) / key
                staged.mkdir()
                result_file = staged / artifact
                result_file.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")
                receipt = dict(identity=identity, scene=scene, support_split=split, model_seed=seed,
                               feature_sha256=file_hash(result_file), historical_gpu_comparison=historical,
                               seconds=perf_counter() - started, graph_sha256=tensor_hash(graph))
                (staged / "receipt.json").write_text(json.dumps(receipt) + "\n", encoding="utf-8")
                staged.rename(args.out / key)
            print(key, value["eligibility"], f"{receipt['seconds']:.2f}s", flush=True)
            continue
        mask_started = perf_counter()
        masks, eligibility = plan_masks(graph, centers, contract)
        require(masks == plan_masks(graph, centers, contract)[0], "Mask replay was nondeterministic")
        mask_seconds = perf_counter() - mask_started
        arm_stats = verify_masks(graph, centers, masks, contract)
        views, predictions = {}, {}
        baseline, projection = None, None
        for arm, mask in masks.items():
            pruned = cut_edges(graph, mask)
            inputs, outputs, regions, messages, seconds, residual = render(
                model, scene, graph_input, pruned, q, cnn, roles, ordered)
            if arm == "original":
                baseline, projection = regions, messages
                for actual, expected in zip(outputs, current, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
                require(cut_edges(graph, []) is graph, "Empty intervention is not an exact identity")
            else:
                require(torch.equal(messages, projection), "Frozen projected messages changed")
                require(torch.equal(outputs[2].argmax(1), predictions["original"][2]),
                        "Frozen CNN decisions changed")
            change = (regions - baseline).abs().amax(1)
            affected = sorted({edge // graph.shape[0] for edge in mask})
            unaffected = torch.ones(len(regions), dtype=torch.bool)
            unaffected[affected] = False
            require(not torch.any(change[unaffected]), "Message changed outside deleted receiving nodes")
            old_ids = graph.indices()[0] * graph.shape[0] + graph.indices()[1]
            removed = torch.isin(old_ids, torch.tensor(mask, dtype=old_ids.dtype))
            row, col = graph.indices()[:, removed]
            expected_delta = torch.zeros_like(regions).index_add_(0, row, graph.values()[removed, None] * projection[col])
            torch.testing.assert_close(baseline - regions, expected_delta, rtol=2e-5, atol=4e-6)
            arm_stats[arm].update(stage_seconds=seconds, independent_operator_max_error=residual,
                                  changed_receivers=int((change > 0).sum()), max_message_delta=float(change.max()),
                                  mask_sha256=sha256(json.dumps(mask).encode()).hexdigest(),
                                  graph_sha256=tensor_hash(pruned))
            for name, index in (("fused", 0), ("graph", 1)):
                views[f"{arm}:{name}"] = {role: inputs[role][index].contiguous() for role in roles}
            predictions[arm] = torch.stack([output.argmax(1) for output in outputs])
        views["cnn"] = cnn
        require(state_id(model) == identity["frozen"] and all(p.grad is None for p in model.parameters()),
                "Frozen backbone or buffers changed")
        with tempfile.TemporaryDirectory(dir=args.out, prefix=".staging-") as temp:
            staged = Path(temp) / key
            staged.mkdir()
            feature_path = staged / "selected-roles.pt"
            torch.save(dict(features=views, labels=labels, row_ids=roles, predictions=predictions), feature_path)
            receipt = dict(identity=identity, scene=scene, support_split=split, model_seed=seed,
                           edge_match=eligibility, arms=arm_stats, stage=2, ordered_arithmetic=ordered, nodes=q.shape[1],
                           pixels=q.shape[0], graph_sha256=tensor_hash(graph), q_sha256=tensor_hash(q),
                           feature_sha256=file_hash(feature_path), historical_gpu_comparison=historical,
                           mask_seconds=mask_seconds, total_seconds=perf_counter() - started)
            (staged / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            staged.rename(args.out / key)
        print(key, eligibility["status"], eligibility["distinct_weight_motifs"],
              f"{receipt['total_seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "prior", "protocol", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--only", action="append")
    torch.set_num_threads(1)
    replay(parser.parse_args())


if __name__ == "__main__":
    main()
