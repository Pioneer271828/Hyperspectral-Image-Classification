"""Train controlled long-range graphs with the same matched static deletion registry."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.k10_matched_edges import cut_edges
from evaluation.linear_probe import fingerprint
from evaluation.wp06_coverage import discover_motifs, masks_at_depth
from research_runtime import tensor_hash
from scripts.run_wp06_controlled_distance import (
    EDGE, HEADS, NODES, SOURCE, TARGET, assignment, at_target, graph_arms, require, synthetic_base,
)
from transfer.wp06_fixed_stage2 import FixedStage2Run, register


def weighted_graph(base):
    ix = base.indices()
    values = torch.empty(len(base.values()))
    for row in range(NODES):
        indices = torch.where(ix[0] == row)[0]
        diag = indices[ix[1, indices] == row]
        candidates = indices[ix[1, indices] != row]
        values[diag] = .25
        values[candidates] = torch.tensor([.65, .10] if row % 2 == 0 else [.10, .65])
    return torch.sparse_coo_tensor(ix, values, base.shape, is_coalesced=True)


def controlled_registration(contract):
    (first, raw), = [g for name, g in graph_arms()[0].items() if name == "two_hop"]
    target_sources = torch.where(raw.to_dense()[TARGET] > 0)[0].tolist()
    relays = sorted(set(target_sources) - {TARGET})
    require(len(relays) == 2 and all(first.to_dense()[r, SOURCE] > 0 for r in relays),
            "Historical two-hop control changed")
    first = cut_edges(first, [relays[1]*NODES + SOURCE])
    # Only one relay now carries the distant cue. Every training arm shares this first stage.
    original = weighted_graph(raw)
    centers = np.asarray([divmod(i, 4) for i in range(NODES)]) * EDGE + (EDGE - 1) / 2
    motifs, _ = discover_motifs(original, centers, dict(distance_bins_pixels=contract["distance_bins_pixels"],
        motif_cap=contract["motifs"], delete_fraction_cap=.5))
    require(len(motifs) == contract["motifs"], "Controlled graph lacks its declared matched motifs")
    masks = dict(original=[], **masks_at_depth(motifs, NODES, contract["random_seeds"]))
    graphs, registration = register(first, original, masks, contract)
    source_senders = {int(i) for i in torch.where(first.to_dense()[:, SOURCE] > 0)[0]}
    routes = {}
    for a, graph in graphs.items():
        dest = {int(i) for i in torch.where(graph.to_dense()[TARGET] > 0)[0]}
        routes[a] = len(source_senders & dest)
        expected = first.to_dense().gt(0).int().numpy()
        held = graph.to_dense().gt(0).int().numpy()
        require((held @ expected)[TARGET, SOURCE] == routes[a], "Independent two-hop structural oracle")
    require(routes["original"] == routes["low_weight"] == 1 and routes["important"] == 0,
            "Expected cue-closed important arm and open low-weight comparison")
    return first, graphs, registration, routes


@torch.no_grad()
def heldout(model, base, cue, q, first, second):
    logits = torch.stack([at_target(model, background + sign*cue, q, (first, second))
                          for background in base for sign in (-1, 1)])
    y = torch.arange(len(logits)) % 2
    predicted = logits.argmax(-1)
    array = logits.numpy()
    expected = np.argmax(array, axis=-1)
    np.testing.assert_array_equal(expected, predicted.numpy())
    signed = (logits[..., 1] - logits[..., 0]) * (2*y - 1).unsqueeze(1)
    confusion = []
    for head, decisions in enumerate(expected.T):
        rows = np.bincount(y.numpy()*2 + decisions, minlength=4).reshape(2, 2)
        require(int(rows.trace()) == int((predicted[:, head] == y).sum()), "Independent holdout count differs")
        confusion.append(rows.tolist())
    exchange = (logits - logits[torch.arange(len(y)) ^ 1]).abs().amax((0, 2))
    return {head: dict(correct=int((predicted[:, i] == y).sum()), total=len(y), confusion=confusion[i],
                       signed_margin_mean=float(signed[:, i].mean()), source_exchange_max=float(exchange[i]),
                       logits_sha256=tensor_hash(logits[:, i])) for i, head in enumerate(HEADS)}


def run(args):
    started = perf_counter()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    contract = protocol["synthetic"]
    first, graphs, registration, routes = controlled_registration(contract)
    q, assignment_map = assignment()
    cue = torch.zeros_like(synthetic_base(contract["train_stream"], 64, 1)[0])
    cue[..., :8][assignment_map == SOURCE] = 0.65
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in protocol["model_seeds"]:
        train = synthetic_base(contract["train_stream"], seed, contract["steps"])
        confirm = synthetic_base(contract["heldout_stream"], seed, contract["heldout_pairs"])
        require(tensor_hash(train[:len(confirm)]) != tensor_hash(confirm), "Held-out stream equals training")
        states = {}
        for arm, second in graphs.items():
            start = perf_counter()
            launch = lambda: FixedStage2Run(seed, train, cue, q, first, second, registration, arm, contract)
            continuous = launch()
            primary_steps = continuous.advance(contract["steps"])
            partial = launch()
            resumed_steps = partial.advance(contract["split"])
            save = args.out / f"{seed}-{arm}.pt"
            digest = partial.save(save)
            restored = launch()
            restored.restore(save, digest)
            resumed_steps += restored.advance(contract["steps"])
            require(fingerprint(continuous.snapshot()) == fingerprint(restored.snapshot()) and
                    restored.advance(contract["steps"]) == 0, "Split continuation or completed reentry differs")
            states[arm] = continuous
            before = heldout(states["original"].model, confirm, cue, q, first, second)
            trained = heldout(continuous.model, confirm, cue, q, first, second)
            require(trained == heldout(restored.model, confirm, cue, q, first, second),
                    "Restored hold-out result differs")
            results.append(dict(seed=seed, arm=arm, routes=routes[arm], source_state=continuous.initial,
                                before=before, after=trained, primary=primary_steps, resumed=resumed_steps,
                                checkpoint_sha256=digest, seconds=perf_counter()-start))
            print(seed, arm, routes[arm], before["graph"]["correct"], trained["graph"]["correct"], flush=True)
        require(len({x.initial for x in states.values()}) == 1, "Initial model is unmatched")
    evidence = dict(registration=registration, route_oracle=routes, rows=results, real_updates=0, query_reads=0,
                    seconds=perf_counter()-started)
    (args.out / "synthetic.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
