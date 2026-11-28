"""Durable one-request WP11 execution with a soft heavy-call limit."""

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

from inference.native_deployment import COUNTS, RouteFailure
from model.research_config import digest
from research_runtime import tensor_hash

_RESULT = re.compile(r"(\d{12})\.result\.pt")
_ATTEMPT = re.compile(r"(\d{12})\.(\d{6})\.intent\.json")
_REQUIRED = {
    "metadata_or_coverage": "metadata_or_coverage",
    "confidence_or_control": "below_frozen_margin",
    "light_failure": "light_failure",
}


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _read_json(path):
    return json.loads(path.read_bytes())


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
def open_stream(root, runtime, *, commit, fixture, threshold, min_coverage, heavy_budget):
    if (type(heavy_budget) is not int or heavy_budget < 0 or type(threshold) not in (int, float)
            or not 0 <= threshold <= 1 or type(min_coverage) not in (int, float) or not 0 <= min_coverage <= 1):
        raise ValueError("Use a frozen margin rule and a nonnegative integer heavy-call budget")
    if runtime.graph_policy != "rebuild":
        raise ValueError("Journaled streaming requires reconstructed graphs on each full call")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    policy = {
        "version": 1, "commit": commit, "fixture": fixture, "models": runtime.identity,
        "partition": runtime.partition, "graph_policy": runtime.graph_policy,
        "threshold": threshold, "min_coverage": min_coverage, "heavy_budget": heavy_budget,
        "budget_kind": "soft_limit_required_full_is_charged",
    }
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
                if (set(row) != {"seq", "attempt", "request", "contract"} or row["seq"] != seq
                        or row["attempt"] != index or row["contract"] != self.contract_hash
                        or row["request"] != self.attempts[seq][0]["request"]):
                    raise ValueError("Journal attempt identity changed")

        for seq, path in sorted(results):
            packet = torch.load(path, map_location="cpu", weights_only=True)
            row = packet["record"]
            if (seq != len(self.records) or row["seq"] != seq or row["contract"] != self.contract_hash
                    or digest(row) != packet["record_hash"] or row["before"] != self.previous_hash
                    or row["heads"] != [tensor_hash(head) for head in packet["predictions"]]
                    or len(self.attempts.get(seq, [])) != row["attempts"]
                    or self.attempts[seq][0]["request"] != row["request"]):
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
        if row["overage"]:
            self.overage_causes[row["route_reason"]] += row["overage"]

    def consume(self, seq, request, *, fault=None, retry_pending=False):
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
        intent = dict(seq=seq, attempt=attempt, request=key, contract=self.contract_hash)
        _publish(self.root / f"{seq:012}.{attempt:06}.intent.json", lambda file: file.write(_json_bytes(intent)))
        intents.append(intent)
        try:
            result = self.runtime.run([request], "adaptive", threshold=self.policy["threshold"],
                                      min_coverage=self.policy["min_coverage"],
                                      faults={request.key: fault} if fault is not None else None)
            route = result["routes"][0]
            route_kind, route_reason = route["route"], route["reason"]
            counts = result["counts"]
            heads = tuple(tensor.detach().cpu() for tensor in result["predictions"][0])
            status = "published"
        except RouteFailure as failure:
            counts = {k: failure.stats[k] for k in COUNTS}
            route_kind, route_reason = "full", failure.route_reason
            heads = ()
            status = "required_full_failed"
        route_reason = _REQUIRED.get(route_reason, route_reason)
        before, cap = self.counts["full_calls"], self.policy["heavy_budget"]
        overage = max(0, before + counts["full_calls"] - cap) - max(0, before - cap)
        row = dict(seq=seq, request=key, contract=self.contract_hash, before=self.previous_hash,
                   status=status, route=route_kind, route_reason=route_reason,
                   counts=counts, attempts=attempt + 1,
                   heavy_calls_before=before, heavy_calls_after=before + counts["full_calls"],
                   overage=overage, heads=[tensor_hash(head) for head in heads])
        pin = digest(row)
        _publish(self.root / f"{seq:012}.result.pt",
                 lambda file: torch.save(dict(record=row, record_hash=pin, predictions=heads), file))
        self._accept(row, pin)
        return {**row, "replayed": False, "response_ms": (perf_counter_ns() - started) / 1e6}

    def summary(self):
        total = self.counts["full_calls"]
        pending = len(self.attempts.get(len(self.records), []))
        uncertain = self.uncertain_attempts + pending
        return dict(
            completed_requests=len(self.records), published=sum(r["status"] == "published" for r, _ in self.records),
            counts=dict(self.counts), heavy_budget=self.policy["heavy_budget"],
            heavy_overage=max(0, total - self.policy["heavy_budget"]), overage_causes=dict(self.overage_causes),
            pending_attempts=pending, uncertain_attempts=uncertain,
            unconfirmed_extra_upper_bounds=dict(light_calls=uncertain, full_calls=uncertain, graph_builds=uncertain),
            last_record_hash=self.previous_hash,
        )
