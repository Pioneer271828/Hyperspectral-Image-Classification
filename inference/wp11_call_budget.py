"""Frozen Paper C input and prediction replay for WP11 call-budget comparison."""

from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from inference.light_cnn import LightCNN, save_light
from inference.native_deployment import Request
from inference.tile_cascade import gate_score
from inference.wp11_frozen_deployment import open_runtime, read_inputs, sha
from model.research_config import digest
from research_runtime import tensor_hash
from transfer.g3_training import state_hash
from transfer.registered_development import _load_source

LAZY_PIN = "89dafef3a7b8b46e9a0f8346355b600286044da037cb6e036fdf40e3d0d56efd"
PINS = {
    "contract": "1b7bbe848d15b041825edc43788172164d5b77cde02754ae04c594b01eaf917e",
    "setup": "0185258545fcb10ab9ea4cc9614813870ec86482cc1f1a531be96dc91a6b610b",
    "round-0-content": "b40e3876238cceb00cbf6825ec9b5c77752742ab6b1ce198db61a268d8c7c1a8",
    "round-0-content_coverage": "8354653ca25712421fc37c6cc3a6196ee4bc1d689287245473f28c4b067f8489",
    "round-0-light": "d9b6b27788a1478da0e7784fcb18c07567134206e8996e84d28b055cdbde22cc",
    "round-0-full": "9e47fa24b143b5e8989157b83afea17331f1976d5e22fdd21fe16bcc45457a16",
}
ARMS = ("full", "light", "content", "random_probe", "random_direct", "direct_fault")
SEED = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def authenticated(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"Pin mismatch for {path.name}")
    return data


def legacy_digest(value):
    # Paper C used the standard JSON separators for its outer protocol hashes.
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def pin_named(mapping, name):
    matches = [(Path(path), pin) for path, pin in mapping.items() if Path(path).name == name]
    require(len(matches) == 1, f"Missing or ambiguous archived member {name}")
    return matches[0]


def published_axes(lazy):
    """Only coordinates, declared wavelengths and graph scale cross publication."""
    return {row.key: (row.x[:, :, -2:].clone(), row.waves, row.scale) for row in lazy}


def original_statistics(setup):
    stat_file, stat_pin = pin_named(setup["protected"], "g3-target-statistics.json")
    stats = json.loads(authenticated(stat_file, stat_pin))
    require(stats["statistics_hash"] == setup["applied_statistics_hash"], "Wrong frozen normalization")
    return tuple(np.asarray(stats[key], dtype=np.float32) for key in ("minimum", "maximum"))


def normalized_parent(setup, parent, axes, statistics):
    coordinates, waves, _ = axes
    raw_path, pin = pin_named(setup["protected"], f"tile-{parent}.npy")
    data = np.load(io.BytesIO(authenticated(raw_path, pin)), allow_pickle=False)
    require(data.dtype == np.float32 and data.shape == (*coordinates.shape[:2], len(waves)),
            "Wrong approved raw tile shape")
    low, high = statistics
    return torch.from_numpy((data - low) / np.where(high > low, high - low, 1))


def original_view(item, axes, values):
    coordinates, wavelengths, scale = axes
    parent, band = item["parent"], item["band"]
    if band in ("stride1", "stride2", "stride4"):
        positions = torch.arange(0, len(wavelengths), int(band[-1]))
    elif band == "range_le1000nm":
        positions = torch.where(wavelengths <= 1000)[0]
    else:
        raise ValueError("Unrecognized historical wavelength view")
    waves = wavelengths[positions]
    coverage = float((waves[-1] - waves[0]) / (wavelengths[-1] - wavelengths[0]))
    x = torch.cat((values[:, :, positions], coordinates), dim=-1)
    require(item["bands"] == len(waves) and item["coverage"] == coverage, "Reconstructed view differs")
    return Request(item["key"], "xuzhou", tensor_hash(x), parent, band, x, waves,
                   None, None, scale, coverage, True)


def reconstructed_requests(setup, lazy):
    axes, statistics = published_axes(lazy), original_statistics(setup)
    values = {}
    requests = []
    for item in setup["requests"]:
        parent = item["parent"]
        if parent not in values:
            values[parent] = normalized_parent(setup, parent, axes[parent], statistics)
        requests.append(original_view(item, axes[parent], values[parent]))
    require(legacy_digest([r.identity for r in requests]) == setup["input_hash"], "Historical request identity differs")
    return requests


def workload(r):
    return (r.scene, r.band, tuple(r.x.shape), str(r.x.dtype), len(r.waves), r.scale, r.coverage, r.known)


def matched_plan(requests, heavy_quota, seed):
    """Rank admitted request IDs by the registered seed using only cohort counts."""
    groups = defaultdict(list)
    for r in requests:
        groups[workload(r)].append(r.key)
    require(set(heavy_quota) <= groups.keys(), "Quota contains an absent workload")
    selected_heavy = set()
    for cohort, keys in groups.items():
        quota = heavy_quota.get(cohort, 0)
        require(0 <= quota <= len(keys), "Illegal heavy call quota")
        selected_heavy.update(sorted(keys, key=lambda key: (digest([seed, cohort, key]), key))[:quota])
    return frozenset(r.key for r in requests if r.key not in selected_heavy)


def raw_prediction_hashes(case, archive, arm, count):
    member = case / f"round-0-{arm}.npz"
    with np.load(io.BytesIO(authenticated(member, archive["probabilities_sha256"])), allow_pickle=False) as predictions:
        require(set(predictions.files) == {f"p{i}" for i in range(count)}, "Foreign prediction archive")
        return [tensor_hash(torch.from_numpy(predictions[f"p{i}"])) for i in range(count)]


def publish_models(contract, setup, stage):
    model_files = {}
    for name, member in (("full.pt", "model.pt"), ("full.json", "model.pt.json")):
        source, pin = pin_named(contract["model_pins"], member)
        model_files[name] = authenticated(source, pin)
    stage.mkdir()
    for name, data in model_files.items():
        (stage / name).write_bytes(data)
    files = {name: hashlib.sha256(data).hexdigest() for name, data in model_files.items()}
    full = _load_source({"path": str(stage / "full.pt"), "sha256": files["full.pt"]},
                        {"path": str(stage / "full.json"), "sha256": files["full.json"]})
    light = LightCNN(full)
    states = {"full": state_hash(full), "light": state_hash(light)}
    require(states == setup["models"], "Restored endpoint model differs")
    files["light.pt"] = save_light(light, stage / "light.pt")
    return files, states


def prepare(case, lazy_capsule, stage):
    archives = {name: json.loads(authenticated(case / (name + ".json"), pin)) for name, pin in PINS.items()}
    setup, contract = archives["setup"], archives["contract"]
    require(contract["full_fraction"] == .5 and contract["seed"] == SEED
            and not contract["confirmation"] and contract["normalization"] == "checkpoint_original",
            "Unsupported prior contract")
    _, lazy = read_inputs(lazy_capsule, LAZY_PIN)
    requests = reconstructed_requests(setup, lazy)
    keys = [r.key for r in requests]
    original_full = set(archives["round-0-content"]["full_plan"])
    require(original_full <= set(keys) and len(original_full) * 2 == len(keys), "Frozen content quotas differ")
    quota = Counter(workload(r) for r in requests if r.key in original_full)
    random_light = matched_plan(requests, quota, SEED)
    require(set(keys) - random_light != original_full, "The control cannot vary allocation at this quota")
    archived = {arm: raw_prediction_hashes(case, archives[f"round-0-{arm}"], arm, len(requests))
                for arm in ("light", "full", "content")}
    for key, endpoint in zip(keys, archived["content"], strict=True):
        index = keys.index(key)
        require(endpoint == archived["full" if key in original_full else "light"][index],
                "Historical content predictions use a foreign endpoint")

    files, states = publish_models(contract, setup, stage)
    torch.save([vars(r) for r in requests], stage / "requests.pt")
    files["requests.pt"] = sha(stage / "requests.pt")
    cohorts = []
    for cohort in sorted({workload(r) for r in requests}):
        members = [r.key for r in requests if workload(r) == cohort]
        cohorts.append({"band": cohort[1], "shape": list(cohort[2]), "wavelength_count": cohort[4],
                        "scale": cohort[5], "requests": len(members), "heavy_calls": quota[cohort]})
    plan = dict(schema=1, input_hash=setup["input_hash"], keys=keys, states=states, files=files,
                content_full=sorted(original_full), random_light=sorted(random_light),
                failure_key=next(key for key in keys if key in random_light), seed=SEED, cohort_counts=cohorts,
                archived_first_heads=archived, historical_coverage_counts=archives["round-0-content_coverage"]["counts"],
                observed_requests=len(requests), observed_pixels=sum(r.x.shape[0] * r.x.shape[1] for r in requests),
                source_sha256=PINS, labels_read=0, query_reads=0, optimizer_updates=0)
    (stage / "plan.json").write_text(json.dumps(plan, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return plan


def load_stage(stage, pin):
    plan = json.loads(authenticated(stage / "plan.json", pin))
    data = authenticated(stage / "requests.pt", plan["files"]["requests.pt"])
    requests = [Request(**row) for row in torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)]
    require(plan["keys"] == [r.key for r in requests]
            and plan["input_hash"] == legacy_digest([r.identity for r in requests]),
            "Staged request identity differs")
    return plan, requests


def ms(start):
    return (perf_counter_ns() - start) / 1e6


def content_lane(runtime, requests, plan):
    """Reproduce the already recorded two-sweep, closed-batch content policy."""
    light = runtime.run(requests, "light")
    start = perf_counter_ns()
    margins = {r.key: gate_score(row[0], "margin") for r, row in zip(requests, light["predictions"], strict=True)}
    count = len(plan["content_full"])
    heavy_keys = set(sorted(margins, key=lambda key: (-(1 - margins[key]), key))[:count])
    require(heavy_keys == set(plan["content_full"]), "Archived content allocation drift")
    rank_ms = ms(start)
    heavy = runtime.run([r for r in requests if r.key in heavy_keys], "full")
    replacements = dict(zip((row["key"] for row in heavy["routes"]), heavy["predictions"], strict=True))
    counts = {k: light["counts"][k] + heavy["counts"][k] for k in light["counts"]}
    counts["gate_calls"] = len(requests)
    return dict(counts=counts, graph_ms=heavy["graph_ms"], rank_ms=rank_ms,
                routes=[dict(key=r.key, route="full" if r.key in heavy_keys else "light",
                             reason="closed_batch_content") for r in requests],
                predictions=[replacements.get(r.key, p) for r, p in zip(requests, light["predictions"], strict=True)])


def run_lane(runtime, requests, plan, arm):
    start = perf_counter_ns()
    if arm == "content":
        result = content_lane(runtime, requests, plan)
    elif arm == "random_probe":
        result = runtime.run(requests, "random", random_fast=plan["random_light"])
    elif arm in ("random_direct", "direct_fault"):
        faults = {plan["failure_key"]: "light"} if arm == "direct_fault" else None
        result = runtime.run(requests, "direct", direct_light=plan["random_light"], faults=faults)
    else:
        result = runtime.run(requests, arm)
    outputs = [tuple(head.detach().cpu() for head in row) for row in result["predictions"]]
    measured = ms(start)
    expected = ([plan["archived_first_heads"][arm][i] for i in range(len(requests))]
                if arm in ("light", "full", "content") else
                [plan["archived_first_heads"][route["route"]][i] for i, route in enumerate(result["routes"])])
    endpoints = [[tensor_hash(head) for head in row] for row in outputs]
    require([row[0] for row in endpoints] == expected, f"{arm}: prior first-head fingerprint differs")
    require(all(len(heads) == (1 if route["route"] == "light" else 3)
                for route, heads in zip(result["routes"], endpoints, strict=True)),
            f"{arm}: endpoint head count differs")
    counts = result["counts"]
    size, target = len(requests), len(plan["content_full"])
    work = {
        "full": (0, size, 0), "light": (size, 0, 0), "content": (size, target, size),
        "random_probe": (size, target, 0), "random_direct": (size - target, target, 0),
        "direct_fault": (size - target, target + 1, 0),
    }
    require((counts["light_calls"], counts["full_calls"], counts["gate_calls"]) == work[arm]
            and counts["graph_builds"] == counts["full_calls"] and counts["graph_reuses"] == 0
            and counts["light_failures"] == int(arm == "direct_fault"),
            f"{arm}: actual work differs from allocated calls")
    if arm == "direct_fault":
        failed = next(route for route in result["routes"] if route["key"] == plan["failure_key"])
        require(failed["route"] == "full" and failed["reason"] == "light_failure", "Uncharged fallback")
    fingerprints = digest(endpoints)
    # No request IDs, coordinates, per-pixel predictions or labels enter the receipt.
    return dict(arm=arm, forward_to_cpu_ms=measured, graph_ms=result["graph_ms"], rank_ms=result.get("rank_ms"),
                counts=counts, output_hash=fingerprints, endpoints=endpoints,
                route_types=[route["route"] for route in result["routes"]])


def stage_runtime(stage, plan, arm, loads):
    return open_runtime(stage, plan, arm, full_loads=loads)
