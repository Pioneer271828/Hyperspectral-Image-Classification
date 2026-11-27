"""Exercise the real, read-only native training input path under an external held-block swap."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from model.research_config import digest
from research_runtime import code_snapshot, hash_file, require_frozen_code, tensor_hash
from transfer import development_bank, development_bank_custody
from transfer import native_production_provider as production, native_scale_device, p4_runtime_device as p4
from transfer.development_blocks import array_hash
from transfer.g3_training import state_hash
from transfer.native_production_model import Switches, export_production, open_production
from transfer.native_released_points import MODE
from transfer.native_released_preflight import open_bank
from transfer.native_scale_observation import head_hashes
from transfer.native_scale_supervision import loss

PAVIA = "paviaU"
EXPECTED = {"xuzhou": (73,5,31,100), PAVIA:(127,41,30,50)}
SEED = 64


def require(value, message):
    if not value:
        raise ValueError(message)


def rejection(action):
    try:
        action()
    except ValueError:
        return True
    raise AssertionError("The out-of-contract action was accepted")


@contextmanager
def bounded_io(bank, counters):
    original = development_bank._decode

    def wrap(root, member, content, row, bands):
        require(root == bank.root and row["role"] == "devtrain", "Fitting attempted an unapproved block read")
        counters.append((row["role"], row["id"]))
        return original(root, member, content, row, bands)

    with patch.object(development_bank, "_decode", wrap):
        yield


def preview(bank, root, scene, code):
    train, val = (bank.role_rows(role) for role in ("devtrain","devval"))
    fitting = [row["id"] for row in train if row["samples"]]
    roles = dict(support=fitting, calibration=[row["id"] for row in val], evaluation=[])
    authority = bank.release
    source = dict(weights=authority.source["weight"], metadata=authority.source["sidecar"], state=authority.source["state"])
    return production.ProductionProvider(root,bank,roles,axis=authority.bands.band_ids,
        config=Switches(graph_scale=EXPECTED[scene][3]),source=source,seed=SEED,budget=2*len(fitting),
        producer=code,delivered_axis=True,read_only=True)


def no_optimizer_preview(provider):
    require(rejection(lambda: provider.contract(provider.classes,SEED,provider.config.arm,1,provider.producer)),
            "A preview unexpectedly provided optimizer authority")


def initialization(provider):
    capture = []
    original = production.model_from_source

    def check(*args, **kwargs):
        witness = original(*args, **kwargs)
        capture.append(witness)
        return witness

    with patch.object(production, "model_from_source", check):
        base = provider.baseline(SEED)
    model = provider.model_factory(base,provider.config.arm,SEED+7321)
    require(len(capture) == 1 and len(capture[0]["copied"]) == 29 and len(capture[0]["graph"]) == 6,
            "Pretrained shared or new graph tensor inventory differs")
    return model, capture[0]


def step(provider, event, model, execution):
    before = state_hash(model)
    actual, labels, targets = provider.materialize("devtrain", event, provider.producer)
    model.train()
    output, graph, _ = provider.registered_forward(model, actual, "devtrain", execution)
    values, weights = targets.weights(MODE)
    terms = loss(output, values, weights)
    named = dict(model.named_parameters())
    gradients = torch.autograd.grad(terms["total"], tuple(named.values()), allow_unused=True)
    gradient_hashes = {name:tensor_hash(gradient) for name,gradient in zip(named,gradients,strict=True)}
    nonzero = sum(gradient is not None and bool(gradient.count_nonzero()) for gradient in gradients)
    require(nonzero > 0 and state_hash(model) == before and all(value.grad is None for value in named.values()),
            "Read-only first-step gradient changed model state or populated optimizer gradients")
    evidence = provider.evidence(actual,labels,targets)
    return dict(model=before, input=digest(evidence), retained_stats=evidence["retained_stats"],
                output=head_hashes(output,actual), assignment=graph["q"], adjacency=graph["a0"],
                loss=float(terms["total"].detach()), gradients=gradient_hashes,
                nonzero_gradients=nonzero, training_points=targets.summary()["points"])


def train_image_extent(bank):
    """Normalize only published train rectangles. Never reopen source cubes."""
    fitting = bank.role_rows("devtrain")
    lower, upper = None, None
    for row in fitting:
        _, _, view, context = bank.materialize(row, {"mode":"none"})
        values = view.observation.spectral
        low, high = values.min(axis=(0,1)), values.max(axis=(0,1))
        lower = low if lower is None else np.minimum(lower,low)
        upper = high if upper is None else np.maximum(upper,high)
        require(context["statistics"]["parent_statistics_hash"] == bank.release.statistics["statistics_hash"],
                "Training rectangle uses unrelated original extrema")
    return digest([array_hash(lower),array_hash(upper)])


def study(root, publication, scene, scratch, code):
    started = perf_counter()
    bank, _, intake = open_bank(root, scene, publication=publication)
    train, val = (bank.role_rows(role) for role in ("devtrain","devval"))
    require((len(train),len(val),sum(bool(r["samples"]) for r in train)) == EXPECTED[scene][:3],
            "Existing development authorization differs")
    verified_published_sources = None
    if scene == PAVIA:
        verified_published_sources = development_bank_custody.protect(intake)
        require(verified_published_sources > 0 and rejection(lambda: intake.read(train[0])),
                "The completed-bank consumer still owns a raw image reader")
    sup, calibration = ({i for row in rows for i,_ in row["samples"]} for rows in (train,val))
    by_parent = ({row["parent_tile"] for row in rows} for rows in (train,val))
    parent_fit, parent_cal = by_parent
    require(len(sup)==len(calibration)==45 and not sup & calibration and not parent_fit & parent_cal,
            "Real development point or parent populations intersect")
    first = preview(bank, root, scene, code)
    no_optimizer_preview(first)
    schedule, validation = first.exposure(SEED)
    require(len({event["tile"] for event in schedule}) == EXPECTED[scene][2],
            "Production exposure does not cover all published support-bearing blocks")
    event = schedule[0]
    other = next(item for item in schedule if item["tile"] != event["tile"])
    key = first.key("devtrain",event)
    # Exactly one authorized calibration rectangle is used only to construct
    # the wrong-role negative. It is never forwarded or used to fit.
    stale_role = first.make_observation("devval",validation[0])
    reads = []
    sentinel = scratch / "unauthorized.npz"
    sentinel.write_bytes(b"fake excluded block version A")
    with bounded_io(bank, reads), native_scale_device.arithmetic(p4.CPU) as execution:
        before = hash_file(sentinel)
        before_extent = train_image_extent(bank)
        first_model, first_copy = initialization(first)
        ref = step(first,event,first_model,execution)
        cold_reads = len(reads)
        hot = step(first,event,first_model,execution)
        require(len(reads) == cold_reads and hot == ref, "Warm materialization changed the first step")
        # The injected excluded file is deliberately malformed. It has never
        # been part of a bank authority and is changed only in scratch.
        sentinel.write_bytes(b"fake replacement outside released roles")
        subsequent = preview(bank,root,scene,code)
        no_optimizer_preview(subsequent)
        second_model, second_copy = initialization(subsequent)
        after_extent = train_image_extent(bank)
        require((schedule,validation) == subsequent.exposure(SEED) and first_copy == second_copy
                and ref == step(subsequent,event,second_model,execution) and before_extent == after_extent,
                "Cold replay after an excluded file mutation differs")
        cross = {"wrong_role":stale_role,
                 "another_training_block":subsequent.make_observation("devtrain",other),
                 "wrong_factor":subsequent.make_observation("devtrain",dict(event,factor=3-event["factor"])),
                 "wrong_band":subsequent.make_observation("devtrain",dict(event,band=(
                     "central_gap" if event["band"]=="full" else "full")))}
        for reason, value in cross.items():
            subsequent._cache[key] = value
            require(rejection(lambda: subsequent.materialize("devtrain",event,subsequent.producer)),
                    f"Foreign cached {reason} survived the normal input boundary")
            require(subsequent.key("devtrain",event) == key, "Corruption changed the requested identity")
        correct = first._cache[key]
        corrupt = replace(correct[0], view=replace(correct[0].view, observation=replace(
            correct[0].view.observation, spectral=np.full_like(correct[0].view.observation.spectral, np.nan))))
        subsequent._cache[key] = (corrupt,*correct[1:])
        rejection(lambda: subsequent.materialize("devtrain",event,subsequent.producer))
        subsequent._cache.pop(key)
        rejection(lambda: subsequent.materialize("query",event,subsequent.producer))
        rejection(lambda: subsequent.materialize("devtrain",validation[0],subsequent.producer))
        # A zero-update, serialized initialization plus production observation
        # reconstruction. There is no approved new real Adam packet to replay.
        checkpoint = scratch / "step-zero.pt"
        export_production(second_model, checkpoint, subsequent.config, subsequent.axis)
        resumed, config, axis = open_production(checkpoint, "cpu")
        require(config == subsequent.config and axis == subsequent.axis, "Resumed graph or delivered bands changed")
        receiver = preview(bank,root,scene,code)
        require(receiver.exposure(SEED) == (schedule,validation) and step(receiver,event,resumed,execution) == ref,
                "Step-zero model reload or data reconstruction changed first-step identity")
        count_after_reload = len(reads)
        hot_changed = step(receiver,event,resumed,execution)
        require(hot_changed == ref and len(reads) == count_after_reload and before != hash_file(sentinel),
                "Post-mutation warm cache or marker does not reproduce")
    require(all(role == "devtrain" for role, _ in reads), "Actual read witness included a held role")
    return dict(scene=scene, bank_sha256=bank.pin["sha256"], released_blocks=[len(train),len(val)],
            training_with_points=EXPECTED[scene][2], released_points=[len(sup),len(calibration)],
            role_overlap=0, parent_overlap=0, calibrated_blocks_for_negative=1,
            verified_published_sources=verified_published_sources,
            training_reads=len(reads), fitting_unique_blocks=len({tile for _,tile in reads}),
            train_schedule_sha256=digest(schedule), validation_schedule_sha256=digest(validation),
            original_statistics_sha256=bank.release.statistics["statistics_hash"],
            normalized_training_extent_sha256=before_extent, common_copy=first_copy,
            first_step=ref, negative_controls=list(cross)+["corrupt_payload","query_role","foreign_tile"],
            equality=["cold_then_warm","outside_marker_replaced_then_new_provider","serialized_step_zero_then_cold_and_warm"],
            real_adam_resume_exercised=False, optimizer_updates=0, query_reads=0, raw_gt_reads=0,
            elapsed_seconds=perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--pavia-publication", required=True, nargs=2)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == args.expected_commit and args.scratch.resolve().is_relative_to(Path("/dev/shm")),
            "Use expected checkout and ephemeral scratch")
    torch.set_num_threads(1)
    root = args.runs.resolve(strict=True)
    publication = dict(zip(("path","sha256"),args.pavia_publication,strict=True))
    # Guard full-scene datasets regardless of which provider is in scope.
    datasets = (root.parent / "datasets").resolve()
    def guard(event, values):
        if event == "open" and isinstance(values[0], (str,bytes)):
            path = Path(values[0].decode() if isinstance(values[0],bytes) else values[0]).absolute()
            if path.is_relative_to(datasets):
                raise RuntimeError("Raw dataset open denied during bounded-bank audit")
    sys.addaudithook(guard)
    for scene in ("xuzhou",PAVIA):
        with TemporaryDirectory(dir=args.scratch) as name:
            outcome = study(root, publication if scene == PAVIA else None, scene, Path(name), code["commit"])
        path = args.scratch/f"{scene}-role-isolation.json"
        with path.open("x",encoding="utf-8") as stream:
            json.dump(outcome,stream,sort_keys=True,indent=2,allow_nan=False)
            stream.write("\n")
        print(f"{scene}: complete ({outcome['elapsed_seconds']:.2f} s)",flush=True)


if __name__ == "__main__":
    main()
