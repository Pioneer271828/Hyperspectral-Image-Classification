"""Read-only comparison of expert normalization through the released WP08 graph path."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

import numpy as np
import torch

from loadData.spatial_tiles import observe_tile
from model.research_config import digest
from research_runtime import external_directory, require_frozen_code, tensor_hash
from transfer import matched_route_admission as admission, registered_development as dev
from transfer.curriculum_cli import _code
from transfer.g3_training import state_hash
from transfer.multiscale_run import _measure_graph_build
from transfer.oss_a_mita_expert_reduction import audit_copy, audit_identity
from transfer.region_message_attention import profile_region_messages
from transfer.region_message_run import RegionMessageRun, initialize
from transfer.xuzhou_multiscale import SEED, _accepted_inputs, read_stage
from transfer.xuzhou_multiscale_audit import _packet
from transfer.xuzhou_region_message import ARMS, STAGES


MITA = "0dfca9e0f6affdefc663b185da1a7330cd6bb892"
SOURCE_PINS = {
    "LICENSE": "8acb4bb4c2f896a5c7143383cac44939d37b9ab08a374652edd7c71cdfe0e05a",
    "mita/mita_attention.py": "dc9f59818c8f4c73651a0c7e4e6a7f2a84421036ddb637d8f802c36b8d921ad1",
    "mita/mixed_attention.py": "facc677be1c9dfe54f7c154a157668287456f0c75f325d18900e67790e13e48a",
}
REGISTERED = {
    "registration.json": "c19dfa3fe958b07935a17ad9ce45644a003cb396fbce927fa767c00c1b5cfd37",
    "batch-complete.json": "5fb1eff61844f8f8c2b2688b261e797d49caf30dea4735ad3413ab4c0781ae08",
    "audit.json": "8df3b5c1d9c2e95a7ca04a713185a9af67187b3998e559b51762e242e3354f2e",
}
SOURCE_CHECKPOINT = "e6f79b5cc43a0fa55a27afe7377fcd704da1a549cab7593c6172179c48f0bdf0"
SOURCE_PRODUCER = "4f86ff180b666fa494cd9732840fcf5ef7714b4e"


def source_evidence(root):
    root = Path(root).resolve(strict=True)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"])
    if head != MITA or dirty:
        raise ValueError("Expected clean author MiTA checkout")
    for path, sha in SOURCE_PINS.items():
        dev._read(dict(path=str(root/path), sha256=sha))
    return dict(commit=MITA, files=SOURCE_PINS, license="MIT", author_code_executed=False,
                borrowed_moba_revision_resolved=False, flash_attention_private_kernel_used=False)


def layout_negative(counts):
    """Apply the published layout cardinality test without importing the author package."""
    failures = []
    for count in sorted(set(counts)):
        extent = math.isqrt(count)
        after_slice = max(0, count-1)
        if count == 0 or after_slice != extent**2:
            failures.append(count)
    # Five tokens fit the original square geometry, but all are real regions here.
    q = torch.tensor([1., 2., 3., 4., 20.])
    from_public_rule = q[:-1].reshape(2, 2).mean()
    correct_all_regions = q.mean()
    try:
        q.topk(25)
    except RuntimeError:
        top_k_rejected = True
    else:
        top_k_rejected = False
    return dict(square_layout_rejected_counts=failures, five_regions_omitted_an_active_query=True,
                five_region_pooling_delta=float(correct_all_regions-from_public_rule),
                default_author_k25_rejected_for_five_regions=top_k_rejected)


def released_validation_tiles(scene, record):
    rows = [row for row in record["roles"] if row["role"] == "devval"]
    ids = [row["id"] for row in rows]
    if len(ids) != 5 or len(set(ids)) != 5:
        raise ValueError("Only the released five development validation blocks are permitted")
    members = []
    for row in rows:
        tile = scene.plan["tiles"][row["id"]]
        # WP02 publishes devval inside the original training partition.
        if (tile["id"] != row["id"] or tile["box"] != row["box"]
                or row["partition"] != "train" or tile["partition"] != row["partition"]):
            raise ValueError("Published WP02 development validation membership differs")
        members.append(tile)
    return members


def load_frozen(root):
    root = Path(root).resolve(strict=True)
    pins = {name: dict(path=str(root/name), sha256=sha) for name, sha in REGISTERED.items()}
    reg, complete, audit = [admission.read(pins[key]) for key in REGISTERED]
    if (reg["commit"] != SOURCE_PRODUCER or complete["registration"] != pins["registration.json"]
            or audit["registration"] != pins["registration.json"] or audit["complete"] != pins["batch-complete.json"]
            or audit["status"] != "passed" or audit["raw_gt"] or audit["query"]):
        raise ValueError("Unrelated producer, authorization or frozen endpoint evidence")
    scene, record, plan, _, protected = _accepted_inputs(reg["prior"], reg["donor_audit"])
    if (protected != reg["protected"] or plan.plan_hash != reg["exposure_hash"]
            or scene.dataset != "xuzhou" or len(scene.bands.band_ids) != 436 or scene.bands.fwhm is not None):
        raise ValueError("Wrong released development scene or support")
    admission.check_pins([*protected.values(), reg["source"], reg["sidecar"]])
    base = dev._load_source(reg["source"], reg["sidecar"])
    if state_hash(base) != reg["source_state"]:
        raise ValueError("Registered GroupNorm source changed")
    status, stage = read_stage(root, pins["registration.json"], "combined", "full", None, arms=ARMS, stages=STAGES)
    if (stage != complete["attempts"]["combined"]["full"] or status["checkpoint"]["sha256"] != SOURCE_CHECKPOINT):
        raise ValueError("Wrong frozen combined checkpoint")
    packet = _packet(status, reg["contracts"]["combined"], plan.updates, packet_format=RegionMessageRun.FORMAT)
    endpoint = audit["results"]["combined"]["endpoints"]["selected"]
    if packet["selected_step"] != endpoint["step"] or endpoint["step"] != 244:
        raise ValueError("Wrong frozen selected cursor")
    native = initialize(base, "combined", SEED)
    native.load_state_dict(packet["selected_state"], strict=True)
    native.eval()
    if state_hash(native) != packet["history"][endpoint["step"]-1]["state_hash"]:
        raise ValueError("Stored selected state or history differs")
    return native, scene, released_validation_tiles(scene, record), endpoint


def graph_pin(graph):
    return dict(q=tensor_hash(graph.Q), a=tensor_hash(graph.A0), positions=tensor_hash(graph.region_positions),
                regions=graph.region_count, q_nnz=graph.Q._nnz(), a_nnz=graph.A0._nnz())


def run(model, scene, value, waves, state):
    return model(scene.dataset, value, wavelengths=waves, superpixel_scale=100,
                 graph_state=state, return_graph_info=True)


def inspect_block(native, candidate, scene, value, waves, expected):
    reference_graphs, altered_graphs = [], []
    with _measure_graph_build(native, [], reference_graphs.append):
        original = run(native, scene, value, waves, None)
    with _measure_graph_build(candidate, [], altered_graphs.append):
        live_candidate = run(candidate, scene, value, waves, None)
    if len(reference_graphs) != 1 or len(altered_graphs) != 1:
        raise ValueError("Expected one original graph construction")
    graph = reference_graphs[0]
    pin = graph_pin(graph)
    if pin != graph_pin(altered_graphs[0]):
        raise ValueError("The same input and weights changed the published Q/A interface")
    if [tensor_hash(head) for head in original[:3]] != expected:
        raise ValueError("Current project path differs from the frozen original probability fingerprints")

    fixed_base = run(native, scene, value, waves, graph)
    fixed_candidate = run(candidate, scene, value, waves, graph)
    for a, b, c, d in zip(original[:3], fixed_base[:3], live_candidate[:3], fixed_candidate[:3], strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(c, d, atol=0, rtol=0)
        torch.testing.assert_close(b, d, atol=2e-6, rtol=1e-5)
        if not torch.equal(b.argmax(1), d.argmax(1)):
            raise ValueError("An expert reduction changed a frozen pixel decision")
    orig = fixed_base[3]["interaction"]["region_message"]
    modified = fixed_candidate[3]["interaction"]["region_message"]
    if orig != modified or pin != graph_pin(graph):
        raise ValueError("Message budgets, graph state or direction coverage changed")
    by_head = [float((b-d).abs().max()) for b, d in zip(fixed_base[:3], fixed_candidate[:3], strict=True)]
    return graph, dict(
        graph=pin, pixels=len(fixed_base[0]), heads=3, max_abs_by_head=by_head, decisions_changed=0,
        archived_native_fingerprints_exact=True, graph_replay_exact=True, direction_counts=orig,
    )


def timing(model, scene, value, waves, graph):
    samples = {}
    start = perf_counter()
    with profile_region_messages(samples):
        run(model, scene, value, waves, graph)
    return (perf_counter()-start)*1000, sum(samples["mix"])*1000


def measure(native, candidate, scene, items, waves, repeats):
    if not repeats:
        return None
    stats = {}
    for context in ("fixed_graph", "rebuilt_graph"):
        totals = {"native": [], "expert": []}
        mixes = {"native": [], "expert": []}
        models = {"native": native, "expert": candidate}
        for value, graph in items:
            graph_arg = graph if context == "fixed_graph" else None
            for _ in range(2):
                for model in models.values():
                    run(model, scene, value, waves, graph_arg)
            for index in range(repeats):
                order = ("native", "expert") if index % 2 == 0 else ("expert", "native")
                for key in order:
                    all_ms, mix_ms = timing(models[key], scene, value, waves, graph_arg)
                    totals[key].append(all_ms)
                    mixes[key].append(mix_ms)
        stats[context] = {key: dict(forwards=len(totals[key]), e2e_median_ms=median(totals[key]),
                                   message_mix_median_ms=median(mixes[key])) for key in models}
    return stats


def replay(root, upstream, repeats):
    upstream = source_evidence(upstream)
    native, scene, blocks, archived = load_frozen(root)
    identity = audit_identity(native, SOURCE_CHECKPOINT)
    seal = digest(identity)
    candidate = audit_copy(native, SOURCE_CHECKPOINT, identity, expected_sha256=seal)
    inspected, items = [], []
    waves = torch.as_tensor(np.asarray(scene.bands.wavelengths, dtype=np.float32))
    with torch.no_grad():
        for slot, (tile, expected) in enumerate(zip(blocks, archived["scores"], strict=True), 1):
            observation = observe_tile(scene.cube, scene.plan, scene.stats, tile)
            value = torch.tensor(np.concatenate((observation.spectral, observation.coordinates), axis=-1))
            graph, receipt = inspect_block(native, candidate, scene, value, waves, expected)
            items.append((value, graph))
            inspected.append(dict(slot=slot, **receipt))
        measurements = measure(native, candidate, scene, items, waves, repeats)
    if state_hash(native) != identity["state_sha256"] or state_hash(candidate) != identity["state_sha256"]:
        raise ValueError("Frozen source or candidate mutated")
    blocked = layout_negative([1, 7, *[row["graph"]["regions"] for row in inspected]])
    return dict(
        source=upstream, scope="released_xuzhou_five_development_blocks", published_receipts=REGISTERED,
        architecture_identity=identity, architecture_identity_sha256=seal, selected_step=archived["step"],
        result=inspected, author_layout_counterexample=blocked, latency=measurements, warmups_per_block=2 if repeats else 0,
        labels_used_for_replay=0, real_optimizer_updates=0, query_reads=0, production_replacement=False,
        torch=torch.__version__, threads=torch.get_num_threads(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--wp08-root", required=True)
    parser.add_argument("--mita", required=True)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    code = _code(args.expected_commit)
    if args.repeats < 0 or torch.get_num_threads() != 1:
        raise ValueError("Use the frozen single-thread CPU replay and nonnegative repeats")
    out = external_directory(args.out)
    if out.exists():
        raise ValueError("Use a fresh external receipt")
    value = replay(args.wp08_root, args.mita, args.repeats)
    require_frozen_code(code)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(dict(status="passed", commit=code["commit"], **value), handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
