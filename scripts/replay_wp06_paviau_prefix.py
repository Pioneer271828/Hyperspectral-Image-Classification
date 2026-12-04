"""Replay a signed WP06 production prefix and its validation with zero optimizer updates."""
import argparse
import json
from pathlib import Path
import sys

# The external audit tool runs against the producer checkout that created the packets.
sys.path.insert(0, str(Path.cwd()))

import torch

from evaluation.frozen_training_stages import file_pin, json_pin, require
from model.research_config import digest
from research_runtime import code_snapshot, require_frozen_code
from scripts.run_native_released_points import arithmetic
from transfer import native_scale_training as training
from transfer import wp06_released_fixed_masks as masks
from transfer import wp08_compact_journal as journal


@torch.no_grad()
def replay(root, seed, approval_sha, audit_sha):
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == "84faa03ab413324b337d3fd1f525fbda451afde4", "Foreign producer")
    group = f"paviaU/{seed}"
    destination = root / "wp06-paviau-compact-20261204" / f"paviaU-{seed}"
    approved = dict(path=str(destination.parent / f"approval-seed{seed}.json"), sha256=approval_sha)
    plan = json_pin(root, approved)["plan"]
    audit = json_pin(root, dict(path=str(destination / "independent.json"), sha256=audit_sha))
    case, token = masks.approve(root, plan, approved, code, group, destination, compact=True)
    require(audit["group"] == group and audit["producer"] == code["commit"] and audit["query"] is False
            and audit["engineering"] is False and token["schema"] == masks.COMPACT_RELEASE, "Foreign audit")
    results = []
    with arithmetic(root, token["physical_uuid"], telemetry_only=True) as execution:
        for norm in masks.NORMS:
            for arm in masks.ARMS:
                place = destination / norm / arm
                provider = masks.FixedMaskProvider(root, plan, group, code, arm, norm, approved,
                                                   destination, compact=True)
                spec = provider.contract(case["scope"]["classes"], seed, arm, 1, code["commit"],
                                         numeric=execution.numeric)
                step = spec["prefix"]
                require(step == 30 and json_pin(root, file_pin(place / "registration.json")) == spec,
                        "Unexpected prefix registration")
                rows = journal.checkpoints(root, place, digest(spec), steps=spec["steps"], stop=step, read_all=True)
                previous = audit["results"][norm][arm]["lineage"]
                require([r["pin"] for r in rows] == previous[:len(rows)], "Unexpected prefix lineage")
                packet = rows[-1]["item"]["training"]
                run = training.Run(spec, code["commit"], execution=execution, released=provider)
                run.restore(packet, step)
                require(training._exact(packet, run.pack()), "Non-exact prefix restore")
                saved = packet["validation"][-1]
                repeated = run.evaluate(step)
                require(repeated["fused_nll"] == saved["fused_nll"]
                        and [r["heads"] for r in repeated["rows"]] == [r["heads"] for r in saved["rows"]],
                        "Prefix three-head replay differs")
                require(training._exact(packet, run.pack()), "Replay changed the training packet")
                results.append(dict(normalization=norm, arm=arm, cursor=step, prefix_sha256=rows[-1]["pin"]["sha256"],
                                    head_probability_sha256=digest([r["heads"] for r in repeated["rows"]]),
                                    validation_tiles=len(repeated["rows"]), restored_packet_exact=True))
    return dict(group=group, audit_sha256=audit_sha, producer=code["commit"], optimizer_updates=0, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("seed", type=int, choices=(64, 512, 2048))
    parser.add_argument("approval_sha")
    parser.add_argument("audit_sha")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(replay(args.runs.resolve(strict=True), args.seed, args.approval_sha, args.audit_sha)))
