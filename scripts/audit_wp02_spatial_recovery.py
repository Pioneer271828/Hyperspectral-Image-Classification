"""Read-only inspection of archived sparse spatial checkpoints."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import torch

from model.research_config import digest
from research_runtime import code_snapshot, require_frozen_code, tensor_hash
from scripts.audit_wp02_real_role_isolation import bounded_io, require
from transfer import native_released_real as real, native_scale_device, p4_runtime_device as p4
from transfer.development_bank_training import _initial
from transfer.g3_training import state_hash
from transfer.native_scale_campaign import packet, read
from transfer.native_scale_observation import forward, head_hashes
from transfer.native_scale_supervision import loss
from transfer.native_scale_training import validate_adam
from transfer.xuzhou_multiscale_audit import _exact


def first_step(model, guard, event, producer, execution):
    actual, labels, targets = guard.materialize("devtrain", event, producer)
    guard.validate_observation(None, actual, labels, targets, event)
    weights, mask = targets.weights(real.MODE)
    before = state_hash(model)
    model.train()
    output, graph = forward(model, actual, producer, "devtrain",
                            execution=execution, graph_scale=guard.graph_scale)
    terms = loss(output, weights, mask)
    parameters = tuple(model.named_parameters())
    gradients = torch.autograd.grad(terms["total"], [tensor for _, tensor in parameters], allow_unused=True)
    require(state_hash(model) == before, "First-step readout changed checkpoint weights")
    return dict(observation=actual.receipt["observation"], graph=graph, heads=head_hashes(output, actual),
                loss=tensor_hash(terms["total"]), gradients={
                    name: None if value is None else tensor_hash(value)
                    for (name, _), value in zip(parameters, gradients, strict=True)})


def inspect(root, preflight, case_id, producer, execution, registration=None, predecessor=None):
    receipt = read(preflight, root)
    case = real.registered_case(receipt, case_id, engineering=False)
    guard = real.ReleasedBankValidation(root, receipt, case)
    seed, factor = case["model_seed"], case["factor"]
    baseline = guard.baseline(seed)
    model = guard.model_factory(baseline, case["arm"], seed + 7321)
    fresh = guard.model_factory(baseline, "joint", seed + 7321)
    witness = _initial(fresh, baseline)
    require(bool(witness["fresh"]), "Expected fresh branch selectors")
    repeated = guard.model_factory(baseline, "joint", seed + 7321)
    require(_initial(repeated, baseline) == witness, "New graph initialization changed with the same seed")
    original = guard._intake.baseline.state_dict()
    common = baseline.state_dict()
    reset = [key for key in common if not torch.equal(original[key], common[key])]
    require(len(reset) == 6 and all(guard._bank.release.scene in key for key in reset),
            "Spatial transfer changed tensors outside its three target heads")
    report = dict(scene=receipt["scene"], shared_tensors=len(common)-len(reset), reset_head_tensors=sorted(reset),
                  shared_at_graph_change=len(common), fresh_names=sorted(witness["fresh"]),
                  optimizer_updates=0, raw_gt_reads=0, query_reads=0)
    reads = []
    with bounded_io(guard._bank, reads):
        event = dict(case["schedule"][0], factor=factor, condition="missing")
        base_step = first_step(guard.model_factory(deepcopy(baseline), "off", seed + 7321),
                               guard, event, producer, execution)
        variant_step = first_step(fresh, guard, event, producer, execution)
        report["fresh_graph"] = dict(q=variant_step["graph"]["q"], a0=variant_step["graph"]["a0"],
                                     weights=variant_step["graph"]["weights"],
                                     baseline_q_equal=base_step["graph"]["q"] == variant_step["graph"]["q"])
        if registration is not None:
            spec = read(registration, root)
            phase = read(predecessor, root)
            approval = read(spec["release"], root)
            require(spec["preflight"] == preflight and phase["registration"] == registration
                    and approval["preflight"] == preflight and approval["case_sha256"] == digest(case)
                    and approval["source_commit"] == spec["producer"] and approval["decision"] == "approved"
                    and approval["destination"] == spec["destination"]
                    and spec["initialization"] == _initial(model, baseline)
                    and spec["bank"] == receipt["bank"] and spec["point_set"] == receipt["point_set"]
                    and (spec["seed"], spec["arm"], spec["factor"]) == (seed, case["arm"], factor)
                    and spec["source_state"] == state_hash(baseline),
                    "Archived training registration differs from its published spatial case")
            saved = packet(phase["checkpoint"], root)
            cursor = saved["cursor"]
            require(phase["phase"] == "prefix" and phase["updates"] == cursor == spec["prefix"]
                    and 0 < cursor < spec["steps"] and saved["registration"] == digest(spec)
                    and saved["format"] == spec["format"], "Expected the authentic nonterminal Adam checkpoint")
            require(all(all(row[k] == value for k, value in planned.items())
                        for row, planned in zip(saved["history"], spec["training"][:cursor], strict=True)),
                    "Historical training exposure was altered")
            guard.validate_history(spec, saved)
            model.load_state_dict(saved["model"], strict=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"], foreach=False, fused=False)
            validate_adam(optimizer, saved["optimizer"], cursor)
            optimizer.load_state_dict(saved["optimizer"])
            require(_exact(optimizer.state_dict(), saved["optimizer"]), "Restored Adam slots differ")
            replay = guard.model_factory(baseline, case["arm"], seed + 7321)
            replay.load_state_dict(packet(phase["checkpoint"], root)["model"], strict=True)
            event = spec["training"][cursor]
            observed = first_step(model, guard, event, producer, execution)
            require(observed == first_step(replay, guard, event, producer, execution),
                    "Independent strict reload changed the next spatial forward or gradients")
            report.update(historical_prefix=cursor, historical_device=spec["numeric"]["device"],
                          historical_phase_sha256=predecessor["sha256"],
                          adam_slots=len(saved["optimizer"]["state"]), next_step=cursor+1,
                          next_graph=dict(q=observed["graph"]["q"], a0=observed["graph"]["a0"]),
                          next_gradients=sum(value is not None for value in observed["gradients"].values()))
    report["authorized_train_reads"] = len(reads)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--preflight", nargs=2, metavar=("PATH", "SHA256"), required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--registration", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--predecessor", nargs=2, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    if bool(args.registration) != bool(args.predecessor):
        parser.error("Archived inspection needs both registration and predecessor pins")
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == args.expected_commit, "Unexpected source commit")
    root = args.runs.resolve(strict=True)
    raw = root.parent / "datasets"

    def prohibit_raw(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            require(not Path(os.fsdecode(args[0])).resolve().is_relative_to(raw), "Raw data open refused")

    sys.addaudithook(prohibit_raw)
    pins = [None if value is None else dict(zip(("path", "sha256"), value, strict=True))
            for value in (args.preflight, args.registration, args.predecessor)]
    with native_scale_device.arithmetic(p4.CPU) as execution:
        result = inspect(root, pins[0], args.case, code["commit"], execution, *pins[1:])
    print(json.dumps({"commit": code["commit"], **result}, sort_keys=True))


if __name__ == "__main__":
    main()
