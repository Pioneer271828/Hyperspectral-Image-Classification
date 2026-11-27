"""Measure the originally selected WP07 development endpoints on their original GPUs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from model.research_config import digest
from research_runtime import code_snapshot, hash_file, require_frozen_code
from transfer import native_released_campaign as campaign
from transfer import native_scale_device as device
from transfer import p4_runtime_device as p4
from transfer.development_blocks import array_hash
from transfer.g3_training import state_hash
from transfer.native_scale_campaign import packet, read
from transfer.native_scale_observation import forward, head_hashes
from transfer.shared_gpu_lease import observed_cuda_device, physical_lease

PRODUCER = "a5f8d5d0ff070b09251f74c6ac4e447c745c958c"
JOURNAL = "a0ffda3c740b53e6b98a8d9c313e20a235fbe5f0688ba6ba051b2023c6e56c76"
PUBLICATION = "fdffb97c106de62a9b6512690adb887c03b634354a5c3ea8cd0d56fd11b28c34"
BANDS = ("full", "even_retained_positions")
WARMUPS, REPEATS = 2, 5
BOUNDARY = "synchronized_native_forward_graph_and_trace_from_fixed_host_view"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, expected):
    require(hash_file(path) == expected, f"Source mismatch: {path.name}")
    return json.loads(path.read_bytes())


def write(path, result):
    temporary = path.with_suffix(".new")
    temporary.write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def sources(args):
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == PRODUCER, "Neither worker nor arithmetic may change")
    summary = pinned(args.archive / "journal/summary-0000.json", JOURNAL)
    pins = {(row["case"], row["phase"]): row["result"]
            for lane in summary["slots"].values() for row in lane["stages"]}
    publication = pinned(args.archive / "release/publication.json", PUBLICATION)
    migration = read(publication["plan"], args.root)
    matrix, released = campaign.load(args.root, migration["matrix"], code, publication["release"], engineering=False)
    return code, pins, matrix, released


def inventory(args, cases, pins):
    with args.accuracy.open(newline="") as source:
        accuracy = {(row["scene"], int(row["model_seed"]), int(row["factor"]), row["arm"]): row
                    for row in csv.DictReader(source)}
    require(len(accuracy) == len(cases) == 114, "Require the original 114 endpoints")
    registrations = []
    common = defaultdict(set)
    for case in sorted(cases, key=lambda row: row["id"]):
        key = case["id"]
        resume = read(pins[key, "resume"], args.root)
        spec = read(resume["registration"], args.root)
        audit = read(pins[key, "audit"], args.root)
        scene, seed, factor, arm = key.split("/")
        seed, factor = int(seed), int(factor)
        expected = accuracy[scene, seed, factor, arm]
        step, weights, checkpoint = resume["selected"], resume["state"], resume["checkpoint"]["sha256"]
        require(str(step) == expected["selected_step"] and weights == expected["selected_weights_sha256"]
                and checkpoint == expected["checkpoint_sha256"], "Historical checkpoint binding failed")
        sealed = {(row["tile"], row["band"]): row for row in audit["validation"]["rows"]}
        tiles = {tile for tile, band in sealed if band == BANDS[0]}
        require(tiles and set(sealed) == {(tile, band) for tile in tiles for band in BANDS},
                "Representative selection requires two band views for every candidate tile")
        def size(tile):
            return int(sealed[tile, BANDS[0]]["graph"]["q_shape"][0])
        tile = min(tiles, key=lambda candidate: (-size(candidate), candidate))
        pixels = size(tile)
        require(all(sealed[tile, band]["graph"]["q_shape"][0] == pixels for band in BANDS),
                "Native pixel count changed across bands")
        common[scene, factor].add((tile, pixels))
        registrations.append(dict(case=key, scene=scene, seed=seed, factor=factor, variant=arm,
                                  step=step, state=weights, checkpoint=checkpoint, tile=tile, pixels=pixels,
                                  device=spec["numeric"]["physical_uuid"]))
    require(all(len(tiles) == 1 for tiles in common.values()), "Representative must match every arm and seed")
    # Adjacent arms rotate within a fixed scene, factor and seed. Band order
    # alternates inside each round, with opposing starts on adjacent cases.
    return sorted(registrations, key=lambda row: (row["scene"], row["factor"], row["seed"], row["variant"]))


def measure(args, key, row, code, pins, cases, released, execution, index):
    case = cases[key]
    guard, _ = campaign.authorized_case(args.root, case, released[key], code, intake=None)
    resume = read(pins[key, "resume"], args.root)
    spec = read(resume["registration"], args.root)
    saved = packet(resume["checkpoint"], args.root)
    audit = read(pins[key, "audit"], args.root)
    require(saved["registration"] == digest(spec) and saved["cursor"] == saved["selected"]["step"] == row["step"],
            "Checkpoint registration or cursor changed")
    require(execution.numeric == spec["numeric"], "Original physical device or arithmetic differs")
    require(guard.contract(spec["classes"], row["seed"], row["variant"], row["factor"],
                           PRODUCER, numeric=execution.numeric) == spec, "Released case changed")
    model = guard.model_factory(guard.baseline(row["seed"]), row["variant"], spec["module_seed"]).eval()
    require(state_hash(model) == spec["initialization"]["state"], "Initialization hash mismatch")
    model.load_state_dict(saved["selected"]["state"], strict=True)
    require(state_hash(model) == row["state"], "Selected-state hash mismatch")
    model.to(execution.device)
    sealed = {(item["tile"], item["band"]): item for item in audit["validation"]["rows"]}
    views, metadata = {}, {}
    for event in spec["validation"]:
        if event["tile"] != row["tile"]:
            continue
        band = event["band"]
        original = sealed[row["tile"], band]
        actual, labels, targets = guard.materialize("devval", event, PRODUCER)
        guard.validate_observation(spec, actual, labels, targets, event)
        condition = guard.selection_condition(actual, spec)
        require(actual.receipt["observation"] == original["observation"]
                and array_hash(labels) == original["labels"] and targets.summary() == original["released"]
                and guard.stage_evidence(actual)["historical_observation"] == original["historical_observation"]
                and digest(None if condition is None else condition.source_key) == digest(original["condition_key"]),
                "Frozen development input differs")
        views[band] = actual, condition
        metadata[band] = dict(observation=original["observation"], graph=digest(original["graph"]),
                              heads=digest(original["heads"]))
    require(set(views) == set(BANDS), "Missing original representative view")
    torch.cuda.empty_cache()

    def run(band, *, timing=False, verify=False):
        actual, condition = views[band]
        execution.sync()
        if timing:
            torch.cuda.reset_peak_memory_stats(execution.device)
            before = [torch.cuda.memory_allocated(execution.device), torch.cuda.memory_reserved(execution.device)]
            started = perf_counter()
        output, graph = forward(model, actual, PRODUCER, "devval", condition=condition,
                                execution=execution, graph_scale=spec["registered_graph_scale"])
        execution.sync()
        if timing:
            elapsed = (perf_counter() - started) * 1000
            after = [torch.cuda.max_memory_allocated(execution.device), torch.cuda.max_memory_reserved(execution.device)]
        if verify or timing:
            original = sealed[row["tile"], band]
            require(graph == original["graph"] and head_hashes(output, actual) == original["heads"],
                    f"Frozen graph or outputs differ on {band}")
        if timing:
            return dict(ms=elapsed, resident_allocated_bytes=before[0], resident_reserved_bytes=before[1],
                        peak_allocated_bytes=after[0], peak_reserved_bytes=after[1])
        return None

    def order(round_index):
        return BANDS if (index + round_index) % 2 == 0 else BANDS[::-1]

    for band in order(0):
        run(band, verify=True)
    for warmup in range(WARMUPS):
        for band in order(warmup + 1):
            run(band)
    before = p4.snapshot(row["device"])
    samples = {band: [] for band in BANDS}
    for repeat in range(REPEATS):
        for band in order(repeat + 1 + WARMUPS):
            samples[band].append(run(band, timing=True))
    after = p4.snapshot(row["device"])
    require(state_hash(model) == row["state"], "Timing modified frozen state")
    result = []
    for band, raw in samples.items():
        values = [item["ms"] for item in raw]
        p50 = median(values)
        result.append(dict(**{k: v for k, v in row.items() if k != "tile"}, band=band, boundary=BOUNDARY,
                           blocks=1, warmups=WARMUPS, repeat_count=REPEATS, samples=raw, p50_ms=p50,
                           p95_ms=float(np.percentile(values, 95)), blocks_per_second=1000 / p50,
                           **metadata[band], before=before, after=after))
    return {"case": key, "status": "verified", "results": result,
            "plan_sha256": hash_file(args.out / "plan.json"), "graph_scale": spec["registered_graph_scale"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("accuracy", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    require(args.out.resolve().is_relative_to(Path("/dev/shm")), "Use only temporary memory for timing outputs")
    code, pins, matrix, released = sources(args)
    cases = {item["id"]: item for item in matrix["cases"]}
    if args.gpu is None:
        require(not (args.out / "plan.json").exists(), "The original timing plan is frozen")
        write(args.out / "plan.json", dict(cases=inventory(args, list(cases.values()), pins), bands=BANDS,
              boundary=BOUNDARY, warmups=WARMUPS, repeats=REPEATS, forward_budget=1824,
              rule="largest native development block, tie by smallest original tile id",
              journal=JOURNAL, publication=PUBLICATION, checkpoint_table=hash_file(args.accuracy),
              producer=PRODUCER, optimizer_updates=0, query_reads=0, raw_gt_reads=0))
        return
    plan = json.loads((args.out / "plan.json").read_bytes())
    lane = [row for row in plan["cases"] if row["device"] == args.gpu]
    require(len(lane) == 57, "Expected one original 57-case lane per physical GPU")
    folder = args.out / args.gpu
    folder.mkdir(exist_ok=True)
    with (physical_lease(args.gpu), device.arithmetic(p4.CUDA_FP64_WEIGHT, args.gpu,
                                                     enforce_resource_thresholds=False) as execution,
          torch.inference_mode()):
        observed_cuda_device(args.gpu)
        for index, row in enumerate(lane):
            dest = folder / f"{index:03d}.json"
            if dest.exists() and json.loads(dest.read_bytes())["status"] == "verified":
                continue
            began = perf_counter()
            key = row["case"]
            try:
                result = measure(args, key, row, code, pins, cases, released, execution, index)
            except (ValueError, RuntimeError, FileNotFoundError) as error:
                result = dict(case=key, status="failed", reason=str(error))
            result["seconds"] = perf_counter() - began
            write(dest, result)
            print(f"{index + 1}/{len(lane)} {key} {result['status']} {result.get('reason', '')}", flush=True)


if __name__ == "__main__":
    main()
