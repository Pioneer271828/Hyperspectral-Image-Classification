"""Equal-budget native training on a closed, reopened or uninformative remote path."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.linear_probe import fingerprint
from evaluation.wp08_remote_slots import MODES, replay, seal, verify_support
from research_runtime import tensor_hash
from scripts.run_wp06_controlled_distance import EDGE, NODES, SOURCE, TARGET, assignment, graph_arms, require, synthetic_base
from scripts.run_wp06_controlled_matched_retraining import heldout
from transfer.wp06_fixed_stage2 import FixedStage2Run


def fixture(contract):
    first, local = graph_arms()[0]["four_hop_local"]
    coordinates = np.asarray([divmod(i, 4) for i in range(NODES)]) * EDGE + (EDGE-1)/2
    # Deliberately informative unlabeled descriptor fixture. The classifier
    # receives only synthetic images, never these descriptors or the oracle.
    descriptors = np.eye(NODES)
    descriptors[9] = descriptors[TARGET]
    groups = [0] * NODES
    plan = seal(local, coordinates, descriptors, descriptors, groups, contract, receivers=[TARGET])
    require(len(plan["rows"]) == 1, "No matched remote slot on the controlled target")
    require(seal(local, coordinates, descriptors, descriptors, groups, contract, receivers=[TARGET]) == plan,
            "Controlled slot discovery is not deterministic")
    graphs, routes = {}, {}
    first_support = first.to_dense().gt(0).int().numpy()
    for arm in MODES:
        graph = replay(local, plan, arm)
        verify_support(local, graph, coordinates, groups, plan, arm)
        second = graph.to_dense().gt(0).int().numpy()
        diagram = int((second @ first_support)[TARGET, SOURCE])
        reference = sum((TARGET, relay) in set(zip(*np.nonzero(second))) and
                        (relay, SOURCE) in set(zip(*np.nonzero(first_support))) for relay in range(NODES))
        require(diagram == reference, "Independent path oracle disagrees")
        routes[arm] = diagram
        graphs[arm] = graph
    require(routes == {"local": 0, "random_remote": 0, "spectral_remote": 1, "joint_remote": 1},
            "Controlled reachable and uninformative comparison changed")
    identity = dict(first=tensor_hash(first), masks=plan["plan_hash"],
                    graphs={key: tensor_hash(graph) for key, graph in graphs.items()})
    return first, graphs, identity, routes, plan


def run(args):
    started = perf_counter()
    protocol = json.loads(args.protocol.read_text())
    contract = protocol["synthetic"]
    first, graphs, identity, routes, plan = fixture(protocol)
    q, regions = assignment()
    cue = torch.zeros_like(synthetic_base(contract["train_stream"], 64, 1)[0])
    cue[..., :8][regions == SOURCE] = 0.65
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    for seed in protocol["models"]:
        train = synthetic_base(contract["train_stream"], seed, contract["steps"])
        test = synthetic_base(contract["confirmation_stream"], seed, contract["confirmation_pairs"])
        require(tensor_hash(train[:len(test)]) != tensor_hash(test), "Holdout is part of the fitting stream")
        initial = set()
        for arm, graph in graphs.items():
            start = perf_counter()
            def new():
                return FixedStage2Run(seed, train, cue, q, first, graph, identity, arm, contract)
            continuous = new()
            initial.add(continuous.initial)
            fit = continuous.advance(contract["steps"])
            short = new()
            steps = short.advance(contract["split"])
            path = args.out / f"{seed}-{arm}.pt"
            sha = short.save(path)
            restored = new()
            restored.restore(path, sha)
            resumed = steps + restored.advance(contract["steps"])
            require(restored.advance(contract["steps"]) == 0 and
                    fingerprint(restored.snapshot()) == fingerprint(continuous.snapshot()), "Continuation differs")
            result = heldout(continuous.model, test, cue, q, first, graph)
            require(result == heldout(restored.model, test, cue, q, first, graph), "Restored decisions differ")
            uninformative = heldout(continuous.model, test, cue, q, first, graphs["random_remote"])
            closed = heldout(continuous.model, test, cue, q, first, graphs["local"])
            records.append(dict(seed=seed, arm=arm, reach=routes[arm], result=result,
                                random_replacement=uninformative, closed=closed,
                                continuous_updates=fit, resumed_updates=resumed,
                                checkpoint_sha256=sha, seconds=perf_counter()-start))
            print(seed, arm, routes[arm], result["graph"]["correct"],
                  uninformative["graph"]["correct"], closed["graph"]["correct"], flush=True)
        require(len(initial) == 1, "Matched arms did not share initial weights")
    evidence = dict(cases=records, plan=plan, identity=identity, routes=routes, seconds=perf_counter()-started,
                    real_updates=0, raw_gt_reads=0, query_reads=0)
    (args.out / "result.json").write_text(json.dumps(evidence, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(1)
    run(p.parse_args())


if __name__ == "__main__":
    main()
