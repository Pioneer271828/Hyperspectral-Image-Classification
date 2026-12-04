"""Synthetic-only input and JSON Lines transport for the WP11 online runtime."""

import json
from pathlib import Path
import sys
from time import perf_counter_ns

import torch

from evaluation.wp11_deployment_synthetic import models
from inference.native_deployment import Request, Runtime
from inference.wp11_online import open_stream
from research_runtime import require_frozen_code
from transfer.container_runtime import training_container_kind

FIXTURE = "wp11_online_xuzhou_synthetic_margin_v1"
# Reuse the previously accepted strict synthetic WP11 gate. The score stays
# fixed even if a very short or differently ordered stream is received.
THRESHOLD = 0.
COVERAGE_FLOOR = .8
KINDS = {"known": None, "unknown": None, "light-fault": "light", "full-fault": "full"}


def fixture_request(fixture_id, kind):
    if type(fixture_id) is not int or not 0 <= fixture_id < 10**12 or kind not in KINDS:
        raise ValueError("Expected a synthetic ordinal and known fixture kind")
    known = kind in ("known", "light-fault")
    waves = torch.linspace(450., 750., 12) if known else None
    rng = torch.Generator().manual_seed(64 + fixture_id)
    x = torch.randn((6, 7, 14), generator=rng)
    return Request(f"fixture-{fixture_id}", "xuzhou", "synthetic", "synthetic-parent", "synthetic-full",
                   x, waves, None, None, 9, 1., known)


def emit(value):
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def run(args, code, directory):
    if (training_container_kind() != "lxc" or torch.cuda.is_available()
            or not Path(directory).is_relative_to(Path("/dev/shm"))):
        raise ValueError("The synthetic stream fixture requires the CPU LXC memory directory")

    started = perf_counter_ns()
    full, light = models(64, "xuzhou")
    runtime = Runtime(device="cpu", full=full, light=light)
    with open_stream(directory, runtime, commit=code["commit"], fixture=FIXTURE,
                     threshold=THRESHOLD, min_coverage=COVERAGE_FLOOR, heavy_budget=args.heavy_budget) as stream:
        emit(dict(event="ready", scope="synthetic_engineering_only", contract=stream.contract_hash,
                  policy=stream.policy, setup_ms=(perf_counter_ns() - started) / 1e6))
        invocation_start = perf_counter_ns()
        first_ms = None
        issued = 0
        for line in sys.stdin:
            arrival = perf_counter_ns()
            item = json.loads(line)
            if not isinstance(item, dict) or set(item) != {"seq", "fixture_id", "kind"}:
                raise ValueError("Fixture arrivals accept only seq, fixture_id and kind")
            seq, kind = item["seq"], item["kind"]
            if not isinstance(kind, str):
                raise ValueError("The fixture kind must be a string")
            request = fixture_request(item["fixture_id"], kind)
            row = stream.consume(seq, request, fault=KINDS[kind], retry_pending=args.retry_interrupted)
            ready_ms = (perf_counter_ns() - arrival) / 1e6
            if first_ms is None:
                first_ms = ready_ms
            emit(dict(event="response", **row, arrival_to_ready_ms=ready_ms))
            issued += 1
        require_frozen_code(code)
        emit(dict(event="eof", **stream.summary(), responses_this_invocation=issued,
                  first_arrival_to_ready_ms=first_ms,
                  stream_open_to_eof_ms=(perf_counter_ns() - invocation_start) / 1e6,
                  real_inputs=0, labels_read=0, query_reads=0, optimizer_updates=0))
