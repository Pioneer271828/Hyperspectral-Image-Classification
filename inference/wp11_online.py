"""Durable one-request WP11 execution with fixed or budgeted routes."""

from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import torch

from inference.native_deployment import COUNTS, FullBudgetExhausted, RouteFailure
from model.research_config import digest
from research_runtime import tensor_hash

_RESULT = re.compile(r"(\d{12})\.result\.pt")
_ATTEMPT = re.compile(r"(\d{12})\.(\d{6})\.intent\.json")
SPECTRAL_SUPPORT_DIRECT = "spectral_support_direct"
HARD_DIRECT = ("hash_direct", SPECTRAL_SUPPORT_DIRECT)
RELEASED_DECISIONS = ("fixed_light", "fixed_full", *HARD_DIRECT)
_REQUIRED = {
    "metadata_or_coverage": "metadata_or_coverage",
    "confidence_or_control": "below_frozen_margin",
    "light_failure": "light_failure",
}


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _read_json(path):
    return json.loads(path.read_bytes())


def spectral_support(request, nominal_waves):
    """Use the current retained and nominal wavelength axes on the host."""
    waves = request.waves
    if not request.known or waves is None or waves.numel() == 0:
        return dict(nominal_intervals=None, retained_intervals=None,
                    prefer_full=True, reason="unknown_support")
    if (nominal_waves is None or waves.device.type != "cpu" or nominal_waves.device.type != "cpu"
            or waves.ndim != 1 or nominal_waves.ndim != 1 or nominal_waves.numel() < waves.numel()):
        raise ValueError("Use the admitted nominal wavelength axis for this arrival")
    edges = waves[[0, -1]]
    left, right = torch.searchsorted(nominal_waves, edges).tolist()
    if (not 0 <= left <= right < nominal_waves.numel()
            or not torch.equal(nominal_waves[[left, right]], edges)
            or waves.numel() - 1 > right - left):
        raise ValueError("Retained wavelength endpoints do not belong to the nominal axis")
    nominal = right - left
    retained = waves.numel() - 1
    # Use the full path if at least half the nominal in-span intervals were lost.
    return dict(nominal_intervals=nominal, retained_intervals=retained,
                prefer_full=2 * retained <= nominal, reason="in_span_support")


def _publish(path, write):
    """Publish a complete record with no overwrite, including after a crash."""
    with NamedTemporaryFile(dir=path.parent, prefix=".unpublished-") as temporary:
        write(temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextmanager
def open_stream(root, runtime, *, commit, fixture, threshold, min_coverage, heavy_budget,
                decision="adaptive", seed=None, release=None, execution=None):
    if type(min_coverage) not in (int, float) or not 0 <= min_coverage <= 1:
        raise ValueError("Invalid frozen coverage boundary")
    if decision == "adaptive" or decision in HARD_DIRECT:
        if type(heavy_budget) is not int or heavy_budget < 0:
            raise ValueError("Use a nonnegative integer heavy-call budget")
    elif decision not in ("fixed_light", "fixed_full") or heavy_budget is not None:
        raise ValueError("Fixed paths have no synthetic or discretionary heavy budget")
    if decision == "adaptive":
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1 or seed is not None or release is not None:
            raise ValueError("Use the frozen engineering margin rule")
    elif threshold is not None or not isinstance(release, str) or (
            decision == "hash_direct" and (type(seed) is not int or not 0 <= seed < 2**32)) or (
            decision != "hash_direct" and seed is not None):
        raise ValueError("Released routing takes a pinned release and a seed only for hash-direct")
    budget_kind = "unlimited_fixed"
    if decision == "adaptive":
        budget_kind = "soft_limit_required_full_is_charged"
    elif decision in HARD_DIRECT:
        budget_kind = "hard_limit_including_uncertain_full_attempts"
    if runtime.graph_policy != "rebuild":
        raise ValueError("Journaled streaming requires reconstructed graphs on each full call")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    policy = {
        "version": 1, "commit": commit, "fixture": fixture, "models": runtime.identity,
        "partition": runtime.partition, "graph_policy": runtime.graph_policy,
        "threshold": threshold, "min_coverage": min_coverage, "heavy_budget": heavy_budget,
        "budget_kind": budget_kind, "decision": decision, "seed": seed, "release": release,
    }
    if execution is not None:
        if (set(execution) != {"physical_uuid", "protocol", "graph_checks"}
                or runtime.device.type != "cuda" or execution["graph_checks"] != runtime.graph_checks):
            raise ValueError("Invalid CUDA stream execution identity")
        policy["execution"] = dict(execution)
    with (root / ".lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("The online stream already has an active writer") from error
        manifest = root / "contract.json"
        if not manifest.exists():
            _publish(manifest, lambda file: file.write(_json_bytes(policy)))
        if _read_json(manifest) != policy:
            raise ValueError("Resume requires the exact stream execution contract")
        yield Stream(root, runtime, policy)


class Stream:
    def __init__(self, root, runtime, policy):
        self.root, self.runtime, self.policy = root, runtime, policy
        self.contract_hash = digest(policy)
        self.records = []
        self.attempts = {}
        self.counts = Counter(dict.fromkeys(COUNTS, 0))
        self.overage_causes = Counter()
        self.uncertain_attempts = 0
        self.uncertain_full_upper = 0

        results = []
        for path in root.iterdir():
            result = _RESULT.fullmatch(path.name)
            attempt = _ATTEMPT.fullmatch(path.name)
            if result:
                results.append((int(result[1]), path))
            elif attempt:
                self.attempts.setdefault(int(attempt[1]), []).append((int(attempt[2]), path))
        for seq, paths in self.attempts.items():
            paths.sort()
            if [index for index, _ in paths] != list(range(len(paths))):
                raise ValueError("Journal has a missing attempt")
            self.attempts[seq] = [_read_json(path) for _, path in paths]
            for index, row in enumerate(self.attempts[seq]):
                if (set(row) != {"seq", "attempt", "request", "contract", "allow_full"} or row["seq"] != seq
                        or row["attempt"] != index or row["contract"] != self.contract_hash
                        or type(row["allow_full"]) is not bool
                        or row["request"] != self.attempts[seq][0]["request"]):
                    raise ValueError("Journal attempt identity changed")

        for seq, path in sorted(results):
            packet = torch.load(path, map_location="cpu", weights_only=True)
            row = packet["record"]
            if (seq != len(self.records) or row["seq"] != seq or row["contract"] != self.contract_hash
                    or digest(row) != packet["record_hash"] or row["before"] != self.previous_hash
                    or row["heads"] != [tensor_hash(head) for head in packet["predictions"]]
                    or len(self.attempts.get(seq, [])) != row["attempts"]
                    or self.attempts[seq][0]["request"] != row["request"]
                    or row["uncertain_full_upper"] != sum(a["allow_full"] for a in self.attempts[seq][:-1])):
                raise ValueError("Committed stream record or prediction changed")
            self._accept(row, packet["record_hash"])
        if any(seq > len(self.records) for seq in self.attempts):
            raise ValueError("Journal contains a future attempt")

    @property
    def previous_hash(self):
        return self.records[-1][1] if self.records else self.contract_hash

    def _accept(self, row, pin):
        self.records.append((row, pin))
        self.counts.update(row["counts"])
        self.uncertain_attempts += row["attempts"] - 1
        self.uncertain_full_upper += row["uncertain_full_upper"]
        if row["overage"]:
            self.overage_causes[row["route_reason"]] += row["overage"]

    def consume(self, seq, request, *, fault=None, retry_pending=False, measure_cost=False, nominal_waves=None):
        if type(seq) is not int or not 0 <= seq < 10**12 or fault not in (None, "light", "full"):
            raise ValueError("Invalid stream sequence or fixture fault")
        started = perf_counter_ns()
        key = digest([request.identity, fault])
        if seq < len(self.records):
            row, _ = self.records[seq]
            if row["request"] != key:
                raise ValueError("Completed request identity changed")
            return {**row, "replayed": True, "response_ms": (perf_counter_ns() - started) / 1e6}

        if seq != len(self.records):
            raise ValueError("Expected the next arrival without a sequence gap")
        intents = self.attempts.setdefault(seq, [])
        if intents and (not retry_pending or key != intents[0]["request"]):
            raise ValueError("Uncertain attempt; explicitly retry the exact pending request")
        attempt = len(intents)
        if attempt >= 10**6:
            raise ValueError("Attempt sequence exhausted")
        before, cap = self.counts["full_calls"], self.policy["heavy_budget"]
        uncertain_here = sum(row["allow_full"] for row in intents)
        choice = self.policy["decision"]
        allow_full = choice not in HARD_DIRECT or before + self.uncertain_full_upper + uncertain_here < cap
        quality = None
        timing = {}
        if choice == SPECTRAL_SUPPORT_DIRECT:
            selector_started = perf_counter_ns()
            quality = spectral_support(request, nominal_waves)
            if measure_cost:
                timing["selector_ms"] = (perf_counter_ns() - selector_started) / 1e6
        intent = dict(seq=seq, attempt=attempt, request=key, contract=self.contract_hash, allow_full=allow_full)
        _publish(self.root / f"{seq:012}.{attempt:06}.intent.json", lambda file: file.write(_json_bytes(intent)))
        intents.append(intent)
        try:
            execute_started = perf_counter_ns() if measure_cost else None
            result = self._execute(request, choice, allow_full, fault,
                                   prefer_full=quality["prefer_full"] if quality is not None else False)
            if measure_cost:
                timing["operation_cost"] = {
                    "placement_and_runtime_ms": (perf_counter_ns() - execute_started) / 1e6,
                    "synchronized_model_and_graph_ms": result["elapsed_ms"],
                    "cuda_event_ms": result["gpu_event_ms"],
                    "graph_ms": result["graph_ms"],
                }
            route = result["routes"][0]
            route_kind, route_reason = route["route"], route["reason"]
            counts = result["counts"]
            heads = tuple(tensor.detach().cpu() for tensor in result["predictions"][0])
            status = "published"
        except RouteFailure as failure:
            counts = {k: failure.stats[k] for k in COUNTS}
            route_kind, route_reason = "full", failure.route_reason
            heads = ()
            status = ("required_full_budget_blocked" if isinstance(failure.__cause__, FullBudgetExhausted)
                      else "required_full_failed")
        route_reason = _REQUIRED.get(route_reason, route_reason)
        overage = 0 if cap is None else max(0, before + counts["full_calls"] - cap) - max(0, before - cap)
        if not allow_full and counts["full_calls"]:
            raise RuntimeError("A full call ran after the hard allowance was exhausted")
        row = dict(seq=seq, request=key, contract=self.contract_hash, before=self.previous_hash,
                   status=status, route=route_kind, route_reason=route_reason,
                   counts=counts, attempts=attempt + 1, uncertain_full_upper=uncertain_here,
                   full_allowed_before_attempt=allow_full,
                   heavy_calls_before=before, heavy_calls_after=before + counts["full_calls"],
                   overage=overage, heads=[tensor_hash(head) for head in heads])
        if quality is not None:
            row["input_support"] = quality
        pin = digest(row)
        _publish(self.root / f"{seq:012}.result.pt",
                 lambda file: torch.save(dict(record=row, record_hash=pin, predictions=heads), file))
        self._accept(row, pin)
        return {**row, "replayed": False, "response_ms": (perf_counter_ns() - started) / 1e6, **timing}

    def _execute(self, request, decision, allow_full, fault, *, prefer_full):
        if "execution" in self.policy and request.x.device.type == "cpu":
            from inference.wp11_frozen_deployment import place_requests

            request, = place_requests([request], self.runtime.device)
        options = dict(min_coverage=self.policy["min_coverage"],
                       faults={request.key: fault} if fault is not None else None, allow_full=allow_full)
        if decision == "adaptive":
            return self.runtime.run([request], "adaptive", threshold=self.policy["threshold"], **options)
        if decision == "fixed_full":
            return self.runtime.run([request], "full", **options)
        if decision == "hash_direct":
            prefer_full = hash_prefers_full(self.policy["seed"], request.key)
        heavy = allow_full and prefer_full
        return self.runtime.run([request], "direct", direct_light=[] if heavy else [request.key], **options)

    def summary(self):
        total = self.counts["full_calls"]
        current = self.attempts.get(len(self.records), [])
        pending = len(current)
        cap = self.policy["heavy_budget"]
        uncertain_full = self.uncertain_full_upper + sum(row["allow_full"] for row in current)
        uncertain = self.uncertain_attempts + pending
        return dict(
            completed_requests=len(self.records), published=sum(r["status"] == "published" for r, _ in self.records),
            counts=dict(self.counts), heavy_budget=self.policy["heavy_budget"],
            heavy_overage=0 if cap is None else max(0, total - cap), overage_causes=dict(self.overage_causes),
            pending_attempts=pending, uncertain_attempts=uncertain,
            unconfirmed_extra_upper_bounds=dict(light_calls=uncertain, full_calls=uncertain_full, graph_builds=uncertain_full),
            last_record_hash=self.previous_hash,
        )


def hash_prefers_full(seed, key):
    return int(digest([seed, key])[:16], 16) < 2**63
