"""Serve admitted Paper C development views one arrival at a time."""

import io
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import torch

from inference.wp11_call_budget import (
    LAZY_PIN, PINS, authenticated, normalized_parent, original_statistics, original_view, pin_named,
    publish_models, published_axes, require,
)
from inference.wp11_frozen_deployment import deployment_arithmetic, open_runtime, read_inputs, sha
from inference.wp11_online import SPECTRAL_SUPPORT_DIRECT, open_stream
from model.research_config import digest
from research_runtime import ROOT, require_frozen_code, tensor_hash
from transfer.container_runtime import training_container_kind

SCOPE = "paper_c_s2036_original_development_image_only"
AXES = "164dbcc35c4b83be4fbfa4d7a2f91f4fb291d0d3e231f1524110da028aefe005"
MATCHED_MODELS = ROOT / "docs/references/wp11-matched-real-cost.json"
ORIGINAL_AXES_RELEASE = "7bf59dd5b32228d3c5192458ef74cfc1440a0a08c9b8007d826fae5cb14ce68d"


def comparison_roster():
    return json.loads(MATCHED_MODELS.read_bytes())


def publication(case):
    entry = comparison_roster()["cases"].get(case.name)
    if entry is None:
        return dict(scope=SCOPE, model_seed=2036, method="source_pretrained_full_finetune",
                    setup_sha256=PINS["setup"], contract_sha256=PINS["contract"])
    scope = SCOPE if entry["setup_sha256"] == PINS["setup"] else f"paper_c_{case.name}_development_image_only"
    return dict(entry, scope=scope)


def archives(case):
    binding = publication(case)
    setup, contract = (json.loads(authenticated(case / (name + ".json"), binding[name + "_sha256"]))
                       for name in ("setup", "contract"))
    require(contract["normalization"] == "checkpoint_original" and not contract["confirmation"]
            and contract["frozen_model_seed"] == binding["model_seed"]
            and contract["original_method"] == binding["method"]
            and setup["input_hash"] == comparison_roster()["input_sha256"],
            "Release requires the original admitted development case")
    return setup, contract


def axes_identity(axes):
    return digest({key: [tensor_hash(coordinates), tensor_hash(waves), scale]
                   for key, (coordinates, waves, scale) in axes.items()})


def released_axes(stage, pin):
    require(pin == ORIGINAL_AXES_RELEASE, "Use the previously approved Paper C geometry release")
    release = json.loads(authenticated(stage / "release.json", pin))
    require(release["purpose"] == SCOPE and release["setup_pin"] == PINS["setup"]
            and release["contract_pin"] == PINS["contract"] and release["geometry_pin"] == AXES,
            "Reused axes have a foreign publication")
    data = authenticated(stage / "axes.pt", release["files"]["axes.pt"])
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def prepare_release(case, lazy_root, out, *, reuse_axes=None):
    """Stage model bytes and small input descriptors outside the arrival window."""
    setup, contract = archives(case)
    if reuse_axes is None:
        _, lazy = read_inputs(lazy_root, LAZY_PIN)
        axes = published_axes(lazy)
    else:
        axes = released_axes(Path(reuse_axes[0]), reuse_axes[1])
    require(axes_identity(axes) == AXES, "Unexpected admitted geometry")
    files, states = publish_models(contract, setup, out)
    torch.save(axes, out / "axes.pt")
    files["axes.pt"] = sha(out / "axes.pt")
    binding = publication(case)
    release = dict(schema=1, purpose=binding["scope"], setup_pin=binding["setup_sha256"],
                   contract_pin=binding["contract_sha256"],
                   geometry_pin=AXES, files=files, states=states)
    path = out / "release.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(release, file, sort_keys=True, allow_nan=False)
        file.write("\n")
    return sha(path)


class ReleasedObservations:
    def __init__(self, case, stage, expected):
        binding = publication(case)
        self.scope = binding["scope"]
        self.setup, contract = archives(case)
        self.release = json.loads(authenticated(stage / "release.json", expected))
        release = self.release
        require(set(release) == {"schema", "purpose", "setup_pin", "contract_pin", "geometry_pin", "files", "states"}
                and release["schema"] == 1 and release["purpose"] == self.scope
                and release["setup_pin"] == binding["setup_sha256"] and release["contract_pin"] == binding["contract_sha256"]
                and release["states"] == self.setup["models"] and release["geometry_pin"] == AXES
                and set(release["files"]) == {"axes.pt", "full.pt", "full.json", "light.pt"},
                "Unapproved deployment release")
        for member, source in (("full.pt", "model.pt"), ("full.json", "model.pt.json")):
            require(release["files"][member] == pin_named(contract["model_pins"], source)[1],
                    "Release changed the authorized full model")
        data = authenticated(stage / "axes.pt", release["files"]["axes.pt"])
        self.axes = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        require(axes_identity(self.axes) == AXES, "Deployment descriptors differ")
        self.statistics = original_statistics(self.setup)
        self.permitted = {row["key"]: row for row in self.setup["requests"]}

    def request(self, key):
        if not isinstance(key, str) or key not in self.permitted:
            raise ValueError("Request is outside the admitted development observation release")
        item = self.permitted[key]
        parent = item["parent"]
        axes = self.axes[parent]
        values = normalized_parent(self.setup, parent, axes, self.statistics)
        return original_view(item, axes, values)


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def emit(row):
    print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)


def main(args, code, out):
    gpu = getattr(args, "gpu", None)
    if (training_container_kind() != "lxc" or (gpu is None and torch.cuda.is_available())
            or not out.is_relative_to(Path("/dev/shm"))):
        raise ValueError("The released replay requires an explicit device in the authorized LXC memory filesystem")
    if args.command == "publish-released-stream":
        pin = prepare_release(args.paper_case, args.original_capsule, out,
                              reuse_axes=getattr(args, "reuse_released_axes", None))
        require_frozen_code(code)
        emit(dict(event="published", scope=publication(args.paper_case)["scope"], release_sha256=pin))
        return

    if args.policy == SPECTRAL_SUPPORT_DIRECT:
        roster = comparison_roster()
        require(args.paper_case.name in roster["cases"] and args.heavy_budget == roster["routing"]["heavy_budget"],
                "The spectral support policy serves the pinned release roster and ten-call budget")

    graph_checks = getattr(args, "fp32_graph_checks", "reference")
    if graph_checks == "grouped" and (gpu is None or args.policy == "fixed_light"):
        raise ValueError("Grouped checks require a CUDA policy with a full route")
    context = deployment_arithmetic(gpu) if gpu is not None else nullcontext({"device": "cpu"})
    with context as numeric:
        execution = (dict(physical_uuid=gpu, protocol=numeric["protocol"], graph_checks=graph_checks)
                     if gpu is not None else None)
        if execution is not None:
            torch.cuda.reset_peak_memory_stats()
        serve(args, code, out, numeric["device"], execution, graph_checks)


def serve(args, code, out, device, execution, graph_checks):
    stage = args.release.resolve()
    require(stage.is_relative_to(Path("/dev/shm")) and not out.is_relative_to(stage),
            "Select an external memory journal, outside the admitted release")
    init = perf_counter_ns()
    source = ReleasedObservations(args.paper_case, stage, args.release_sha256)
    measure_cost = getattr(args, "record_request_cost", False)
    full_loads = []
    runtime = open_runtime(stage, source.release, "full" if args.policy == "fixed_full" else "direct",
                           full_loads=full_loads, device=device, graph_checks=graph_checks)
    with open_stream(out, runtime, commit=code["commit"], fixture=source.scope, threshold=None, min_coverage=0.,
                     heavy_budget=args.heavy_budget, decision=args.policy, seed=args.seed,
                     release=args.release_sha256, execution=execution) as stream:
        emit(dict(event="ready", scope=source.scope, policy=stream.policy, setup_ms=elapsed(init)))
        invocation = perf_counter_ns()
        for line in sys.stdin:
            arrival = perf_counter_ns()
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"seq", "request_id"}:
                raise ValueError("A released arrival accepts only seq and request_id")
            request = source.request(row["request_id"])
            materialized_ms = elapsed(arrival)
            before = len(full_loads)
            nominal = source.axes[request.parent][1] if args.policy == SPECTRAL_SUPPORT_DIRECT else None
            result = stream.consume(row["seq"], request, retry_pending=args.retry_interrupted,
                                    measure_cost=measure_cost, nominal_waves=nominal)
            if measure_cost:
                result["heavy_artifact_reads_ms"] = full_loads[before:]
            emit(dict(event="response", **result, input_sha256=request.identity,
                      materialized_ms=materialized_ms, arrival_to_ready_ms=elapsed(arrival),
                      new_heavy_weight_reads=len(full_loads) - before))
        require_frozen_code(code)
        telemetry = (dict(graph_check_counts=dict(runtime.graph_check_counts),
                          cuda_peak_bytes=dict(allocated=torch.cuda.max_memory_allocated(),
                                               reserved=torch.cuda.max_memory_reserved()))
                     if execution is not None else {})
        emit(dict(event="eof", **stream.summary(), invocation_heavy_weight_reads=len(full_loads),
                  **telemetry,
                  stream_open_to_eof_ms=elapsed(invocation), labels_read=0, query_reads=0, optimizer_updates=0))
