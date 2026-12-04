"""Bind real geometry and historical budget read-only; never launch a trainer."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.k10_matched_edges import require, sparse_graph
from evaluation.wp06_coverage import coverage_design
from joint_baseline import _item_fingerprint
from loadData.dataset_registry import file_hash
from research_runtime import tensor_hash
from transfer.wp06_fixed_stage2 import register


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run(args):
    contract = read(args.protocol)
    source = args.source / "plan.json"
    require(file_hash(source) == contract["source_plan_sha256"], "Foreign historical budget")
    old = read(source)
    require(not old["query_access"] and not old["raw_gt_access"], "Unapproved real data roles")
    registration = dict(source_sha256=file_hash(source), protocol_sha256=file_hash(args.protocol),
                        historical_steps=old["steps"], real_authorization=False, optimizer_launched=False,
                        scenes={}, role_bindings=[])
    for name, scene in old["scenes"].items():
        desc = scene["observation"]
        for key in ("observation", "record"):
            require(file_hash(desc[key]) == desc[key + "_sha256"], "Pinned observation changed")
        item = torch.load(desc["observation"], map_location="cpu", weights_only=True)
        require(_item_fingerprint(item) == read(desc["record"])["prepared_fields"], "Observation identity differs")
        Q = item["Q"].coalesce()
        qrow, region = Q.indices().numpy()
        require(np.array_equal(qrow, np.arange(Q.shape[0])) and bool((Q.values() == 1).all()),
                "Archived static Q is foreign")
        width = scene["overlays"][str(contract["support_splits"][0])]["shape"][1]
        total = np.bincount(region, minlength=Q.shape[1])
        require((total > 0).all(), "A region is empty")
        centers = np.column_stack([np.bincount(region, weights=axis) / total for axis in divmod(qrow, width)])
        graph = sparse_graph(item["A"])
        graph_hash = tensor_hash(graph)
        options, _, feasibility = coverage_design(graph, centers, contract)
        profiles = {}
        for level, masks in options.items():
            for normalization in contract["normalizations"]:
                _, profiles[f"{level}:{normalization}"] = register(graph, graph, dict(original=[], **masks),
                                                                    dict(normalization=normalization))
        registration["scenes"][name] = dict(original_A2=graph_hash, assignment=tensor_hash(Q),
                                            feasibility=feasibility, registered_graphs=profiles)
        expected_arms = {(level, arm, norm) for level, masks in options.items()
                         for arm in masks for norm in contract["normalizations"]}
        for split, seed in product(contract["support_splits"], contract["model_seeds"]):
            role = f"{name}-{seed}-{split}"
            frozen_path = args.captures / role
            audit = read(frozen_path / "receipt.json")
            require(audit["identity"]["role"] == role and audit["graph_sha256"] == graph_hash and
                    file_hash(frozen_path / "coverage.json") == audit["feature_sha256"],
                    "Actual A2 did not match the offered static graph")
            real_coverage = read(frozen_path / "coverage.json")
            observed = {(a["level"], a["arm"], a["normalization"]) for a in real_coverage["arms"]}
            require(observed == expected_arms and len(real_coverage["arms"]) == len(expected_arms),
                    "Missing or duplicate control registration")
            for arm in real_coverage["arms"]:
                expected = options[arm["level"]][arm["arm"]]
                require(arm["mask_sha256"] == sha256(json.dumps(expected).encode()).hexdigest(),
                        "Fixed registry differs from actual frozen intervention")
            original, = [r for r in old["roster"] if (r["scene"], r["split"], r["seed"]) == (name, split, seed)]
            registration["role_bindings"].append(dict(role=role, historical_initial=original["initial"],
                                                      historical_frozen=audit["identity"]["frozen"]))
    require(not args.out.exists(), "Use a fresh registration path")
    args.out.write_text(json.dumps(registration, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "captures", "protocol", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
