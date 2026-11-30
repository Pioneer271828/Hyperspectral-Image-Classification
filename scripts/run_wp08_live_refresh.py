"""Switch the observed remote signal source and replay all optimizer and refresh state."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.linear_probe import fingerprint
from scripts.run_wp06_controlled_distance import EDGE, NODES, TARGET, assignment, graph_arms, require, synthetic_base
from transfer.regional_support_evolution import Schedule
from transfer.wp08_live_refresh import BASE_MODES, LiveRefresh


def fixture(slot, spec):
    first, base = graph_arms()[0]["four_hop_local"]
    entries = dict(zip(zip(*first.indices().tolist()), first.values().tolist(), strict=True))
    # Preserve number and weight of incoming edges while separating source B
    # from the other eligible sender in its distance bin.
    entries[6, spec["source_b"]] = entries.pop((6, 4))
    entries[8, 4] = entries.pop((8, spec["source_b"]))
    edges = sorted(entries)
    first = torch.sparse_coo_tensor(torch.tensor(edges).T, torch.tensor([entries[k] for k in edges]),
                                   (NODES, NODES), is_coalesced=True)
    q, geometry = assignment()
    xy = np.asarray([divmod(i, 4) for i in range(NODES)]) * EDGE + (EDGE-1)/2
    matrix = base.to_dense().gt(0).int().numpy() @ first.to_dense().gt(0).int().numpy()
    require(not any(matrix[TARGET, j] for j in (spec["source_a"], spec["source_b"])),
            "The original fixture is not closed at the target")
    return first, base, q, geometry, xy, slot


def check_reach(run, index, spec):
    first = run.first.to_dense().gt(0).numpy()
    last = run.current.to_dense().gt(0).numpy()
    source = spec[("source_a","source_b")[index]]
    expected = set(np.flatnonzero(first[:, source])) & set(np.flatnonzero(last[TARGET]))
    count = int(last.astype(int)[TARGET] @ first.astype(int)[:, source])
    require(len(expected) == count, "Independent live reachability recurrence differs")
    return count


def run(args):
    started = perf_counter()
    protocol = json.loads(args.protocol.read_text())
    spec = protocol["task"]
    schedule = Schedule(**protocol["schedule"])
    slot = json.loads(Path(protocol["slot_contract"]).read_text())
    design = fixture(slot, spec)
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    seeds = spec["seeds"] if args.seed is None else [args.seed]
    require(set(seeds).issubset(spec["seeds"]), "Unknown model seed")
    for seed in seeds:
        train = synthetic_base(spec["train_stream"], seed, schedule.updates)
        validation = synthetic_base(spec["heldout_stream"], seed, spec["heldout_pairs"])
        cues = []
        for physical in (spec["source_a"], spec["source_b"]):
            signal = torch.zeros_like(train[0])
            signal[..., :8][design[3] == physical] = .65
            cues.append(signal)
        for changing in (False, True):
            initial = set()
            for mode in BASE_MODES:
                begin = perf_counter()
                def fresh():
                    return LiveRefresh(design, train, validation, cues, schedule, spec, mode, seed, changing)
                def evaluate(run, step):
                    index = int(changing and step >= spec["switch_after"])
                    return dict(step=step, cue=index, possible_paths=check_reach(run, index, spec),
                                scores=run.validate(index))
                main = fresh()
                initial.add((main.initial, main.initial_graph))
                metrics = []
                for step in spec["validation_cursors"]:
                    main.advance(step)
                    metrics.append(evaluate(main, step))
                split = fresh()
                checkpoints, recovered = [], 0
                for cursor in spec["restore_cursors"]:
                    recovered += split.advance(cursor)
                    path = args.out / f"{seed}-{int(changing)}-{mode}-{cursor}.pt"
                    sha = split.save(path)
                    checkpoints.append(dict(step=cursor, sha256=sha, file=path.name))
                    split = fresh()
                    split.restore(path, sha)
                    require(evaluate(split, cursor) == next(r for r in metrics if r["step"] == cursor),
                            "Pre/post refresh validation differs after restore")
                recovered += split.advance(schedule.updates)
                require(recovered == schedule.updates and split.advance(schedule.updates) == 0 and
                        fingerprint(split.snapshot()) == fingerprint(main.snapshot()) and
                        evaluate(split, schedule.updates) == metrics[-1], "Full live recovery differs")
                history = main.history
                for row in history:
                    require(row["last_training_step"] == row["step"]-1 and len(row["added"]) == len(row["withdrawn"]),
                            "Unbalanced or unregistered graph regeneration")
                records.append(dict(seed=seed, changing=changing, mode=mode, metrics=metrics, history=history,
                    refresh_cost=main.cost, checkpoints=checkpoints, main_updates=schedule.updates,
                    restored_updates=recovered, model_fingerprint=fingerprint(main.snapshot()), seconds=perf_counter()-begin))
                print(seed, changing, mode, [(r["step"], r["possible_paths"], r["scores"]["graph"]["correct"])
                     for r in metrics], flush=True)
            require(len(initial) == 1, "Static and refreshed arms must share the first graph and model")
    (args.out / "result.json").write_text(json.dumps(dict(records=records, seconds=perf_counter()-started,
        real_updates=0, query_reads=0, raw_gt_reads=0), indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int)
    torch.set_num_threads(1)
    run(p.parse_args())


if __name__ == "__main__":
    main()
