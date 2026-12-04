"""Process-local residency for the original qualified five-tile CUDA campaign.

The pinned producer still owns input decoding, package binding, the precision
operator, graph construction, arithmetic, and full-scan inference.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import resource
from threading import Lock
from time import perf_counter_ns

if __package__:
    from .wp10_frozen_graph_cache import GRAPH_POLICIES, run_with_frozen_graphs
else:
    from wp10_frozen_graph_cache import GRAPH_POLICIES, run_with_frozen_graphs


FP32 = "fp32"
INT8 = "qat-first"
VARIANTS = ("reference", "optimized")
UNQUALIFIED = ("qat-both", "ternary")
DOWNGRADES = (
    "original_precision_three_head_guard",
    "cuda_pointwise_unavailable",
    "cuda_pointwise_proof_invalid",
    "cuda_pointwise_proof_invalidated",
)
FAULT = "cuda_pointwise_execution_failed"


def graph_contract(runtime):
    """Bind the live graph builder settings in addition to its tensor state."""
    model = runtime.full
    backbone = model.backbone
    builder = backbone.learnable_graph
    return {
        "partition": runtime.partition, "policy": runtime.graph_policy,
        "builder": type(builder).__module__ + "." + type(builder).__qualname__,
        "graph_mode": backbone.graph_mode, "assignment": backbone.graph_assignment_mode,
        "adjacency": backbone.graph_adjacency_mode,
        "assignment_dim": builder.assignment_dim, "feature_dim": builder.feature_dim,
        "temperature": builder.assignment_temperature,
        "assignment_sigma": builder.assignment_spatial_sigma, "graph_sigma": builder.graph_spatial_sigma,
    }


@dataclass(frozen=True)
class ResidentModel:
    runtime: object
    package: dict
    pointwise: object
    signature: str
    graph: str


class ResidentPrecision:
    """Exactly one fixed precision configuration with private resident models."""

    def __init__(self, producer, arm, *, graph_cache="rebuild"):
        if arm not in ("budget-fp32", *VARIANTS, *UNQUALIFIED):
            raise ValueError("Unknown fixed precision arm")
        if graph_cache not in GRAPH_POLICIES or (graph_cache != "rebuild" and arm in UNQUALIFIED):
            raise ValueError("Frozen graph replay requires an explicit qualified resident arm")
        self.producer = producer
        self.d = producer.deployment
        self.torch = producer.torch
        self.arm = arm
        self.request = INT8 if arm in VARIANTS else (arm if arm in UNQUALIFIED else FP32)
        self.proof = producer.proofs.get(arm)
        self.gpu = producer.rule["gpu"]
        self.graph_cache = graph_cache
        self._loaded = {}
        self._lock = Lock()

    @staticmethod
    def _digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def _identity(self, runtime, pointwise):
        model = runtime.full
        graph = graph_contract(runtime)
        modules = tuple(model.named_modules())
        tensors = (*model.named_parameters(), *model.named_buffers())
        if (any(m.training or m._forward_hooks or m._forward_pre_hooks for _, m in modules)
                or model.backbone.adapter.cache_attention
                or "build_graph" in vars(model.backbone.learnable_graph)
                or any(t.requires_grad or t.device != runtime.device for _, t in tensors)):
            raise ValueError("Resident model left its frozen execution configuration")
        # Value digests cover both nonpersistent graph buffers and writes through .data.
        values = [(name, self.producer.tensor_hash(tensor)) for name, tensor in tensors]
        modules_config = [(name, type(module).__module__, type(module).__qualname__, module.extra_repr())
                          for name, module in modules]
        qparams = None if pointwise is None else [pointwise.input_scale, pointwise.input_zero,
                                                 pointwise.output_scale, pointwise.output_zero]
        identity = self._digest([model.export_config(), values, modules_config, graph, qparams, model.backbone.alph])
        return identity, self._digest(graph)

    def _authenticate_model(self, frozen, times):
        d = self.d
        start = perf_counter_ns()
        if (frozen.runtime.version() != frozen.runtime.versions
                or self._identity(frozen.runtime, frozen.pointwise) != (frozen.signature, frozen.graph)):
            raise ValueError("Resident model or graph identity changed")
        times["model_guard_ms"] += d.clock_ms(start)

    def _verify_assets(self, plan):
        d = self.d
        root = self.producer.capsule
        pins = d._assets(plan)
        names = {"fp32.pt", "fp32.pt.json"}
        if self.arm in VARIANTS:
            names.update(("qat-first.pt", "qat-first.pt.json", "backend.json"))
        for name in sorted(names & pins.keys()):
            d._read(d._local(root, name, pins[name]))

    def _fresh_requests(self):
        root = self.producer.capsule
        d = self.d
        rule = self.producer.rule
        _, plan = d.read_source(root/"source-plan.json", rule["plan_sha256"])
        requests = d.read_requests(root, plan)
        self._verify_assets(plan)
        return plan, requests

    def _check_final_pins(self, plan):
        root = self.producer.capsule
        d = self.d
        pins = d._assets(plan)
        d._read(d._local(root, "observations.pt", pins["observations.pt"]))
        d._read(d._local(root, "source-plan.json", {"sha256": self.producer.rule["plan_sha256"]}))
        self._verify_assets(plan)

    def _qualification(self, plan, numeric):
        d = self.d
        if self.arm == "budget-fp32":
            return FP32, "requested_fp32", None
        if self.arm in UNQUALIFIED:
            _, selected, reason = d._choice(plan, self.request, "native", self.gpu, None)
            if (selected, reason) != (FP32, DOWNGRADES[0]):
                raise ValueError("Historical whole-scan precision guard differs")
            return selected, reason, None
        try:
            proof = self._read_proof(plan, numeric)
        except (ValueError, OSError, KeyError, TypeError):
            return FP32, "cuda_pointwise_proof_invalid", None
        try:
            d.require_cuda_pointwise(numeric["device"])
        except d.CudaPointwiseUnavailable:
            return FP32, "cuda_pointwise_unavailable", None
        return INT8, "cuda_pointwise_qualified", proof

    def _read_proof(self, plan, numeric):
        path, pin = self.proof
        self.producer.check_proof(self.arm, Path(path), pin, self.producer.code["commit"])
        return self.d.read_cuda_pointwise_proof(self.proof, plan, numeric, self.producer.code, cuda_variant=self.arm)

    def _model(self, plan, arm, device, times, loads, hits):
        if arm in self._loaded:
            result = self._loaded[arm]
            self._authenticate_model(result, times)
            hits.append(arm)
            return result
        d = self.d
        started = perf_counter_ns()
        model, package = d._load(self.producer.capsule, plan, arm, None, cuda_pointwise=arm == INT8,
                                 cuda_variant=self.arm if arm == INT8 else "reference")
        construction = d.clock_ms(started)
        placement = perf_counter_ns()
        graph_policy = "reuse_frozen" if self.graph_cache == "bounded-frozen" and arm == self.request else "rebuild"
        runtime = d.Runtime(device=device, full=model, partition="native", graph_policy=graph_policy)
        runtime.sync()
        loads.append(dict(arm=arm, construction_ms=construction, device_bind_ms=d.clock_ms(placement),
                          total_ms=d.clock_ms(started)))
        layer = model.get_submodule(d.LAYER_ORDER[0]) if arm == INT8 else None
        started = perf_counter_ns()
        signature, graph = self._identity(runtime, layer)
        times["model_guard_ms"] += d.clock_ms(started)
        result = ResidentModel(runtime, package, layer, signature, graph)
        self._loaded[arm] = result
        return result

    def _attempt(self, plan, arm, requests, numeric, times, loads, hits, *, request_scope=None):
        model = self._model(plan, arm, numeric["device"], times, loads, hits)
        layer = model.pointwise if arm == INT8 and self.arm == "optimized" else None
        cache = None
        if model.runtime.graph_policy == "reuse_frozen":
            cuda = self.torch.backends.cuda.matmul
            cudnn = self.torch.backends.cudnn
            scope = self._digest([request_scope, model.signature, model.graph, dict(model.runtime.identity), arm,
                                  model.package["weights"]["sha256"], numeric, str(model.runtime.device),
                                  cuda.allow_tf32, cudnn.allow_tf32, cudnn.benchmark, cudnn.deterministic])
            result, cache = run_with_frozen_graphs(
                model.runtime, scope, requests, lambda: self.d.run_precision_scan(model.runtime, requests, layer),
                self.producer.tensor_hash, self._digest, self.d.clock_ms, times)
        else:
            result = self.d.run_precision_scan(model.runtime, requests, layer)
        self._authenticate_model(model, times)
        return model, result, cache

    def invalidate(self):
        with self._lock:
            self._loaded.clear()

    def run(self, destination, arm):
        """Stage a complete response for the existing atomic directory publisher."""
        with self._lock:
            try:
                return self._run(destination, arm)
            except Exception:
                # A hard failure invalidates all live state in this service instance.
                self._loaded.clear()
                raise

    def _run(self, destination, arm):
        if arm != self.arm:
            raise ValueError("Changing session configuration requires a new worker")
        d, torch = self.d, self.torch
        start = perf_counter_ns()
        root = self.producer.capsule
        if (root/"source-plan.json").is_symlink():
            raise ValueError("Source plan must be a regular capsule file")
        plan, host_requests = self._fresh_requests()
        identities = [r.identity for r in host_requests]
        times = dict(request_auth_ms=d.clock_ms(start), model_guard_ms=0., graph_cache_validate_ms=0.)
        loads, hits = [], []
        kernels = Counter()
        failed, abandoned = None, None
        stage = perf_counter_ns()
        before = d.snapshot(self.gpu)
        with d.deployment_arithmetic(self.gpu, kernel_calls=kernels) as numeric:
            times["device_entry_ms"] = d.clock_ms(stage)
            torch.cuda.reset_peak_memory_stats()
            stage = perf_counter_ns()
            requests = d.place_requests(host_requests, numeric["device"])
            torch.cuda.synchronize()
            times["input_transfer_ms"] = d.clock_ms(stage)
            stage = perf_counter_ns()
            selected, reason, qualification = self._qualification(plan, numeric)
            times["qualification_ms"] = d.clock_ms(stage)
            fallback_kind = "qualification" if reason in DOWNGRADES else None
            request_scope = [self.producer.rule["plan_sha256"], plan["resident_inputs"]["sha256"],
                             plan["kind"], "frozen_xuzhou_image_only", identities, qualification]

            if selected == INT8:
                attempt_started = perf_counter_ns()
                try:
                    frozen, result, graph_cache = self._attempt(
                        plan, selected, requests, numeric, times, loads, hits, request_scope=request_scope)
                except d.RouteFailure as error:
                    if not isinstance(error.__cause__, d.CudaPointwiseExecutionError):
                        raise
                    failed = dict(error.stats, transaction_attempt_ms=d.clock_ms(attempt_started))
                    selected, reason, fallback_kind = FP32, FAULT, "runtime_fault"
                else:
                    stage = perf_counter_ns()
                    try:
                        self._read_proof(plan, numeric)
                    except (ValueError, OSError, KeyError, TypeError):
                        abandoned = dict(result["counts"], transaction_attempt_ms=d.clock_ms(attempt_started))
                        del result, frozen
                        selected, reason, fallback_kind = FP32, "cuda_pointwise_proof_invalidated", "qualification"
                    times["qualification_ms"] += d.clock_ms(stage)
            if selected == FP32:
                if fallback_kind is not None:
                    self._loaded.pop(INT8, None)
                frozen, result, graph_cache = self._attempt(
                    plan, FP32, requests, numeric, times, loads, hits, request_scope=request_scope)
            stage = perf_counter_ns()
            predictions = [tuple(value.detach().cpu() for value in row) for row in result.pop("predictions")]
            times["output_transfer_ms"] = d.clock_ms(stage)
            peaks = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        stage = perf_counter_ns()
        self._check_final_pins(plan)
        times["final_pin_auth_ms"] = d.clock_ms(stage)
        stage = perf_counter_ns()
        after = d.snapshot(self.gpu)
        times["device_exit_ms"] = d.clock_ms(stage)

        stage = perf_counter_ns()
        destination.mkdir()
        output = destination/"predictions.pt"
        with output.open("xb") as stream:
            torch.save(predictions, stream)
        encoded = d.sha(output)
        times["encode_and_digest_ms"] = d.clock_ms(stage)
        package = frozen.package
        integer = selected == INT8
        receipt = dict(result, tested_commit=self.producer.code["commit"],
                       source_plan_sha256=self.producer.rule["plan_sha256"],
                       requested=self.request, executed=selected, reason=reason, partition="native",
                       selected_weight_sha256=package["weights"]["sha256"], selected_state=package["state"],
                       bytes=package["bytes"], quantized_paths=[d.LAYER_ORDER[0]] if integer else [],
                       precision="cuda_s8s8_s32" if integer else FP32,
                       cuda_pointwise_proof_sha256=qualification if integer else None,
                       cuda_pointwise_variant=self.arm if integer else None,
                       fallback_kind=fallback_kind, recovered_attempt=failed, abandoned_attempt=abandoned,
                       calibration_updates=0, optimizer_updates=0, query_reads=0, label_reads=0,
                       arithmetic=numeric, graph_kernels=dict(kernels), device_before=before, device_after=after,
                       cpu_archived_exact=None, predictions_sha256=encoded, wall_ms=d.clock_ms(start),
                       prep_ms=times["request_auth_ms"], load_ms=[row["total_ms"] for row in loads],
                       rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, cuda_peak_bytes=peaks)
        receipt["resident"] = dict(model_loads=loads, cache_hits=hits, stages_ms=times,
                                   request_identity_sha256=self._digest(identities),
                                   resident_state_sha256=frozen.signature, graph_recipe_sha256=frozen.graph,
                                   graph_identity_sha256=self._digest([frozen.signature, frozen.graph, identities]),
                                   graph_cache=graph_cache)
        d.write_json(destination/"receipt.json", receipt)
        return self.producer.check_scan(destination, self.arm, self.request, self.proof, (*DOWNGRADES, FAULT))
