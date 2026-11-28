"""Deploy archived WP10 precision choices with their original release guards."""

from collections import Counter
from copy import deepcopy
import io
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch

from compression.int8_torchao_onednn import OneDNNExecutionError, OneDNNUnavailable, load_backend
from compression.int8_cuda_pointwise import (CudaInt8PointConv, CudaInt8PointConvOptimized, CudaPointwiseExecutionError,
                                            CudaPointwiseUnavailable, require_cuda_pointwise)
from compression.int8_model import _replace
from compression.int8_torchao_reference import TorchAOAffine
from compression.low_rank_recovery_audit import HEADS, load_package as load_rank_package
from compression.precision_cost import ResidentPrecisionTile, _tile_identity
from compression.precision_fallback import LAYER_ORDER
from compression.precision_recovery_audit import load_package
from inference.native_deployment import Request, RouteFailure, Runtime, clock_ms
from inference.wp11_frozen_deployment import deployment_arithmetic, place_requests, sha
from research_runtime import external_directory, tensor_hash, write_json
from transfer.p4_runtime_device import snapshot
from transfer.registered_development import _read


SOURCE_COMMIT = "e6a652e9466ca7ca1cb5455e7e19a258b80b5fc3"
QAT_PLAN = "de7e38acc032e82902bd008ca7d48aea7257e787c7d90c9a9361fb6d09c3167e"
RANK_PLAN = "1b8913423805192d801098abfa46eaec9045b128baf10d4fb3290fd4a08174a5"
QAT_ARMS = ("fp32", "qat-first", "qat-both", "ternary")
SEEDS = (64, 512, 2048)
RANK_ARMS = tuple(f"s{seed}-{arm}" for seed in SEEDS for arm in ("dense", "svd-r16"))
CUDA_POINTWISE_PROOF = "wp10_cuda_int8_pointwise_v1"
CUDA_POINTWISE_VARIANTS = {"reference": CudaInt8PointConv, "optimized": CudaInt8PointConvOptimized}


def _passes(guards):
    if set(guards) != set(HEADS):
        raise ValueError("Original fused, graph and CNN guards required")
    return all(row["passes_metric_guards"] is True for row in guards.values())


def read_source(path, expected):
    if expected not in (QAT_PLAN, RANK_PLAN):
        raise ValueError("Approved frozen WP10 release digest required")
    raw = _read({"path":str(path), "sha256":expected})
    plan = json.loads(raw)
    if (plan["commit"] != SOURCE_COMMIT or plan["dataset"] != "xuzhou"
            or plan["class_ids"] != list(range(1, 10)) or len(plan["tiles"]) != 5
            or sum(row["pixels"] for row in plan["tiles"]) != 3920):
        raise ValueError("Frozen producer, role, observation or class axis differs")
    if expected == QAT_PLAN:
        if (plan["kind"] != "wp10_frozen_onednn_pair_v1"
                or not _passes(plan["guards"]) or _passes(plan["rejected"])):
            raise ValueError("Original WP10 single/double layer protection differs")
    elif (plan["policy"] != "wp10_label_free_warm_plan_v1" or plan["seeds"] != list(SEEDS)
          or plan["observation_role"] != "devval_image_only" or set(plan["cases"]) != set(RANK_ARMS)
          or any(_passes(plan["proofs"][f"s{s}-svd-r16"]["guards"]) for s in SEEDS)):
        raise ValueError("Original rank safeguards and dense controls required")
    return raw, plan


def _approved_packages(plan):
    if plan["kind"] == "wp10_frozen_onednn_pair_v1":
        return plan["packages"]
    return {f"s{s}-dense": plan["cases"][f"s{s}-dense"]["package"] for s in SEEDS}


def _assets(plan):
    pins = {"observations.pt":plan["resident_inputs"]}
    if plan["kind"] == "wp10_frozen_onednn_pair_v1":
        pins["backend.json"] = plan["backend"]
    for name, package in _approved_packages(plan).items():
        pins[name+".pt"] = package["weights"]
        if package["sidecar"] is not None:
            pins[name+".pt.json"] = package["sidecar"]
    return pins


def _new_output(out):
    out = external_directory(out)
    if out.exists():
        raise FileExistsError(out)
    return out


def export_capsule(path, expected, out):
    """Preserve the original plan bytes and only the eligible inference assets."""
    out = _new_output(out)
    raw, plan = read_source(path, expected)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staging = Path(temporary)/"capsule"
        staging.mkdir()
        (staging/"source-plan.json").write_bytes(raw)
        for name, pin in _assets(plan).items():
            (staging/name).write_bytes(_read(pin))
        if out.exists():
            raise FileExistsError(out)
        staging.rename(out)


def _local(root, name, pin):
    path = root/name
    if path.is_symlink():
        raise ValueError("Use a regular file inside the authenticated WP10 capsule")
    return {"path":str(path), "sha256":pin["sha256"]}


def read_requests(root, plan):
    pins = _assets(plan)
    raw = _read(_local(root, "observations.pt", pins["observations.pt"]))
    rows = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if any(set(row) != {"tile_id", "image", "wavelengths"} for row in rows):
        raise ValueError("Original image-only observations required")
    tiles = [ResidentPrecisionTile(**row) for row in rows]
    if _tile_identity(tiles) != plan["tiles"]:
        raise ValueError("Frozen WP10 observations or order changed")
    return [Request(str(tile.tile_id), "xuzhou", obs["image_sha256"], pins["observations.pt"]["sha256"],
                    "original_full", tile.image, tile.wavelengths, None, None, 100, 1., True)
            for tile, obs in zip(tiles, plan["tiles"], strict=True)]


def _choice(plan, requested, partition, gpu, provider):
    if plan["kind"] != "wp10_frozen_onednn_pair_v1":
        if requested not in RANK_ARMS:
            raise ValueError("Specify an archived rank case and its recovery seed")
        if requested.endswith("-dense"):
            return requested, requested, "requested_fp32"
        return requested, requested.split("-")[0]+"-dense", "original_rank_three_head_guard"
    requested = requested or "fp32"
    if requested not in QAT_ARMS:
        raise ValueError("Use an original QAT or ternary precision request")
    if requested == "fp32":
        return requested, requested, "requested_fp32"
    if requested in ("qat-both", "ternary"):
        return requested, "fp32", "original_precision_three_head_guard"
    if gpu is not None:
        return requested, "fp32", "cpu_integer_backend_only"
    if partition != "native":
        return requested, "fp32", "integer_partition_not_qualified"
    if provider is None:
        return requested, "fp32", "backend_source_unconfigured"
    if not (torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled
            and hasattr(torch.ops.onednn, "qconv_prepack") and hasattr(torch.ops.onednn, "qconv2d_pointwise")):
        return requested, "fp32", "onednn_unavailable"
    return requested, requested, "original_three_head_qualified"


def _load_archived(root, plan, arm):
    package = deepcopy(_approved_packages(plan)[arm])
    package["weights"] = _local(root, arm+".pt", package["weights"])
    if package["sidecar"] is not None:
        package["sidecar"] = _local(root, arm+".pt.json", package["sidecar"])
    if plan["kind"] == "wp10_frozen_onednn_pair_v1":
        model = load_package(package)
    else:
        model = load_rank_package(package)
    model.backbone.adapter.cache_attention = False
    return model.requires_grad_(False).eval(), package


def _load(root, plan, arm, provider, *, cuda_pointwise=False, cuda_variant="reference"):
    model, package = _load_archived(root, plan, arm)
    if arm == "qat-first" and cuda_pointwise:
        _read(_local(root, "backend.json", plan["backend"]))
        operator = CUDA_POINTWISE_VARIANTS[cuda_variant]
        _replace(model, LAYER_ORDER[0], operator(model.get_submodule(LAYER_ORDER[0])))
    elif arm == "qat-first":
        model = load_backend(_local(root, "backend.json", plan["backend"]), TorchAOAffine(provider),
                             enabled=True, native=model)
    return model.requires_grad_(False).eval(), package


def _expected(plan, arm):
    if plan["kind"] == "wp10_frozen_onednn_pair_v1":
        return plan["hashes"][arm]
    return plan["proofs"][arm]["output_hashes"]


def read_cuda_pointwise_proof(pin, plan, numeric, code, *, cuda_variant="reference"):
    proof = json.loads(_read(dict(zip(("path", "sha256"), pin, strict=True))))
    expected = (CUDA_POINTWISE_PROOF, "passed", QAT_PLAN, code["source_hash"],
                numeric["physical_uuid"], numeric["torch"], numeric["cuda"], numeric["driver"],
                plan["resident_inputs"]["sha256"], plan["packages"]["qat-first"]["weights"]["sha256"],
                plan["packages"]["fp32"]["weights"]["sha256"])
    observed = tuple(proof[key] for key in ("schema", "status", "plan_sha256", "source_hash", "uuid",
                     "torch", "cuda", "driver", "observations_sha256", "qat_weight_sha256", "fp32_weight_sha256"))
    if (observed != expected or proof.get("variant", "reference") != cuda_variant
            or proof["cpu_qat_archived_exact"] is not True
            or proof["cpu_fp32_archived_exact"] is not True or proof["boundary_exact"] is not True
            or proof["guards_inherited_by_all_pixel_decision_identity"] is not True
            or proof["native_cuda_int_mm_calls"] != 5 or proof["integer_cuda_kernel_calls"] != 5
            or set(proof["qat_cpu_gpu"]) != set(HEADS) or set(proof["fp32_cpu_gpu"]) != set(HEADS)
            or not all(row["tolerance_violations"] == row["argmax_changed"] == 0
                       and row["pixels"] == 3920 and row["probabilities"] == 35280
                       for name in ("qat_cpu_gpu", "fp32_cpu_gpu") for row in proof[name].values())):
        raise ValueError("CUDA pointwise proof does not qualify this executable, device and frozen capsule")
    return pin[1]


def run_precision_scan(runtime, requests, optimized_layer=None):
    if optimized_layer is None:
        return runtime.run(requests, "full")
    started = perf_counter_ns()
    with optimized_layer.pending_inputs() as checks:
        try:
            result = runtime.run(requests, "full")
        except ValueError:
            if optimized_layer.inputs_finite(checks):
                raise
            # A nonfinite activation can also propagate to another branch.
            result = None
        if result is not None and len(checks) == 2*len(requests) and optimized_layer.inputs_finite(checks):
            return result
        stats = result["counts"] if result is not None else {"full_calls":len(checks)//2}
        error = CudaPointwiseExecutionError("Invalid or incomplete deferred CUDA pointwise input check")
        raise RouteFailure(requests[-1].key, dict(stats, failed_elapsed_ms=clock_ms(started))) from error


def execute(root, expected, out, code, *, requested=None, partition="native", gpu=None, provider=None,
            cuda_pointwise_proof=None, cuda_pointwise_variant="reference", graph_checks="reference"):
    root = root.resolve(strict=True)
    out = _new_output(out)
    if out.is_relative_to(root):
        raise ValueError("Outputs must be outside the original capsule")
    if (root/"source-plan.json").is_symlink():
        raise ValueError("Source plan must be a regular capsule file")
    started = perf_counter_ns()
    _, plan = read_source(root/"source-plan.json", expected)
    requests = read_requests(root, plan)
    requested, arm, reason = _choice(plan, requested, partition, gpu, provider)
    if graph_checks != "reference" and (requested != "fp32" or gpu is None or partition != "native"
                                        or cuda_pointwise_proof is not None):
        raise ValueError("Grouped graph checks require an explicit native CUDA FP32 route")
    if (cuda_pointwise_variant not in CUDA_POINTWISE_VARIANTS
            or (cuda_pointwise_variant != "reference" and cuda_pointwise_proof is None)):
        raise ValueError("A qualified explicit proof is required for the optimized CUDA pointwise variant")
    if cuda_pointwise_proof is not None:
        if expected != QAT_PLAN or requested != "qat-first" or gpu is None:
            raise ValueError("CUDA pointwise opt-in requires a physical GPU and archived qat-first request")
        if partition == "native":
            arm, reason = "qat-first", "cuda_pointwise_qualified"
        else:
            reason = "integer_partition_not_qualified"
    prep_ms = clock_ms(started)
    before = snapshot(gpu) if gpu is not None else None
    kernels = Counter()
    recovered = None
    qualification = None
    load_ms = []
    with deployment_arithmetic(gpu, kernel_calls=kernels) as numeric:
        device = numeric["device"]
        if gpu is not None:
            torch.cuda.reset_peak_memory_stats()
            requests = place_requests(requests, device)

        def run(which, cuda_integer=False):
            load_start = perf_counter_ns()
            model, package = (_load(root, plan, which, provider, cuda_pointwise=True,
                                    cuda_variant=cuda_pointwise_variant) if cuda_integer
                              else _load(root, plan, which, provider))
            runtime = Runtime(device=device, full=model, partition=partition, graph_checks=graph_checks)
            checked = model.get_submodule(LAYER_ORDER[0]) if cuda_integer and cuda_pointwise_variant == "optimized" else None
            load_ms.append(clock_ms(load_start))
            result = run_precision_scan(runtime, requests, checked)
            if graph_checks != "reference":
                result.update(graph_checks=graph_checks, graph_check_counts=dict(runtime.graph_check_counts))
            return result, package

        cuda_integer = cuda_pointwise_proof is not None and arm == "qat-first"
        try:
            if cuda_integer:
                require_cuda_pointwise(device)
                qualification = read_cuda_pointwise_proof(cuda_pointwise_proof, plan, numeric, code,
                                                          cuda_variant=cuda_pointwise_variant)
            result, package = run(arm, cuda_integer)
        except (OneDNNUnavailable, CudaPointwiseUnavailable, RouteFailure) as error:
            operator_failure = isinstance(error, RouteFailure) and isinstance(
                error.__cause__, CudaPointwiseExecutionError if cuda_integer else OneDNNExecutionError)
            if arm != "qat-first" or (not isinstance(error, (OneDNNUnavailable, CudaPointwiseUnavailable))
                                      and not operator_failure):
                raise
            recovered = error.stats if operator_failure else {"graph_builds":0, "full_calls":0}
            arm = "fp32"
            if cuda_integer:
                reason = "cuda_pointwise_execution_failed" if operator_failure else "cuda_pointwise_unavailable"
                cuda_integer = False
            else:
                reason = "onednn_execution_failed" if operator_failure else "onednn_prepack_unavailable"
            result, package = run(arm)
        predictions = [tuple(value.detach().cpu() for value in row) for row in result.pop("predictions")]
        peaks = (dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
                 if gpu is not None else None)
    hashes = [dict(zip(HEADS, map(tensor_hash, row), strict=True)) for row in predictions]
    archived_exact = hashes == _expected(plan, arm) if gpu is None and partition == "native" else None
    if archived_exact is False:
        raise ValueError("Native CPU output differs from the archived selected package")
    after = snapshot(gpu) if gpu is not None else None
    out.mkdir()
    path = out/"predictions.pt"
    with path.open("xb") as stream:
        torch.save(predictions, stream)
    write_json(out/"receipt.json", dict(result, tested_commit=code["commit"], source_plan_sha256=expected,
               requested=requested, executed=arm, reason=reason, partition=partition,
               selected_weight_sha256=package["weights"]["sha256"], selected_state=package["state"],
               bytes=package["bytes"], quantized_paths=[LAYER_ORDER[0]] if arm=="qat-first" else [],
               precision=("cuda_s8s8_s32" if cuda_integer else "onednn_u8s8") if arm=="qat-first" else "fp32",
               **({"cuda_pointwise_proof_sha256":qualification,
                   "cuda_pointwise_variant":cuda_pointwise_variant if cuda_integer else None}
                  if cuda_pointwise_proof is not None else {}),
               calibration_updates=0,
               optimizer_updates=0, query_reads=0, label_reads=0, recovered_attempt=recovered,
               arithmetic=numeric, graph_kernels=dict(kernels), device_before=before, device_after=after,
               cpu_archived_exact=archived_exact, predictions_sha256=sha(path), wall_ms=clock_ms(started),
               prep_ms=prep_ms, load_ms=load_ms, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               cuda_peak_bytes=peaks))
