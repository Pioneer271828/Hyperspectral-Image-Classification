"""Verify live released streaming against the existing WP11 per-head receipts."""

import argparse
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_wp11_online import ms, read_event
from inference.wp11_call_budget import authenticated
from evaluation.wp11_released_stream import archives

ENTRY = ROOT / "scripts/run_wp11_execution.py"
PREVIOUS_REFERENCE = "df8a2ac023c96a01ff71a98bb77e5c81ef3b077cc479c0e0ee1d5d27a27ae439"
BUDGET = 2
SEED = 64


def trace_entry(trace, arguments):
    def inspect(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        name = Path(os.fsdecode(args[0])).name.lower()
        if name in {"labels.json", "development.json", "support-10.json", "confirmation.json"} \
                or name.startswith("query") or name.endswith(("_gt.mat", "_gt.npy")):
            raise RuntimeError("Label or query member refused")
        if re.fullmatch(r"tile-\d+\.npy", name):
            with trace.open("a", encoding="utf-8") as out:
                out.write("raw_observation\n")
    sys.addaudithook(inspect)
    sys.argv = [str(ENTRY), *arguments]
    runpy.run_path(str(ENTRY), run_name="__main__")


def identity(row):
    return {key: row[key] for key in ("seq", "request", "input_sha256", "status", "route", "route_reason",
                                      "heads", "counts", "heavy_calls_before", "heavy_calls_after", "overage")}


def stream(args, release, pin, name, journal, policy, requests, *, stop=False):
    trace = args.work / (name + ".reads")
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--entry", str(trace),
               "--expected-commit", args.expected_commit, "deploy-released-stream",
               "--paper-case", str(args.paper_case), "--release", str(release), "--release-sha256", pin,
               "--policy", policy, "--out", str(journal)]
    if policy == "hash_direct":
        command += ["--seed", str(SEED), "--heavy-budget", str(BUDGET)]
    start = perf_counter_ns() if not args.proof_only else None
    with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0) as process:
        try:
            ready = read_event(process)
            setup = ms(start) if start is not None else None
            assert ready["event"] == "ready"
            assert not trace.exists(), "Raw observation was opened before an arrival"
            rows, waits = [], []
            stream_start = perf_counter_ns() if start is not None else None
            for sequence, key in requests:
                arrival = perf_counter_ns() if start is not None else None
                process.stdin.write((json.dumps(dict(seq=sequence, request_id=key)) + "\n").encode())
                row = read_event(process)
                if arrival is not None:
                    waits.append(ms(arrival))
                assert row["event"] == "response" and row["seq"] == sequence
                assert len(trace.read_text().splitlines()) == len(rows) + 1, "Exactly one arrived view may start I/O"
                rows.append(row)
            summary = None
            if stop:
                process.kill()
                assert process.wait(timeout=10) < 0
            else:
                process.stdin.close()
                summary = read_event(process)
                assert summary["event"] == "eof" and process.wait(timeout=40) == 0
                assert not process.stderr.read()
            result = dict(rows=rows, summary=summary)
            if stream_start is not None:
                result.update(setup_ms=setup, first_ms=waits[0],
                              per_request_wait_ms=waits, wall_ms=ms(stream_start))
            return result
        finally:
            if process.poll() is None:
                process.kill()


def save(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def main():
    if sys.argv[1:2] == ["--entry"]:
        trace_entry(Path(sys.argv[2]), sys.argv[3:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--paper-case", required=True, type=Path)
    parser.add_argument("--original-capsule", required=True, type=Path)
    parser.add_argument("--previous-reference", required=True, type=Path)
    parser.add_argument("--proof-only", action="store_true", help="Verify outputs without collecting latency samples")
    args = parser.parse_args()
    assert args.work.resolve().is_relative_to(Path("/dev/shm")) and __debug__
    reference = json.loads(authenticated(args.previous_reference, PREVIOUS_REFERENCE))
    setup, _ = archives(args.paper_case)
    assert setup["input_hash"] == reference["frozen_input_hash"]
    keys = [row["key"] for row in setup["requests"]]
    # Select the first authorized parent and reuse precisely its four recorded views.
    arrivals = [(i, row["key"]) for i, row in enumerate(row for row in setup["requests"]
                if row["parent"] == setup["requests"][0]["parent"])]
    assert len(arrivals) == 4
    args.work.mkdir()
    release = args.work / "release"
    start = perf_counter_ns() if not args.proof_only else None
    prep = subprocess.check_output([
        sys.executable, "-B", str(Path(__file__).resolve()), "--entry", str(args.work / "stage.reads"),
        "--expected-commit", args.expected_commit, "publish-released-stream",
        "--paper-case", str(args.paper_case), "--original-capsule", str(args.original_capsule), "--out", str(release),
    ], cwd=ROOT, text=True)
    publish_ms = ms(start) if start is not None else None
    pin = json.loads(prep)["release_sha256"]
    assert not (args.work / "stage.reads").exists()
    cases = {
        "light": stream(args, release, pin, "light", args.work / "light", "fixed_light", arrivals),
        "full": stream(args, release, pin, "full", args.work / "full", "fixed_full", arrivals),
        "direct": stream(args, release, pin, "direct", args.work / "direct", "hash_direct", arrivals),
        "short": stream(args, release, pin, "short", args.work / "short", "hash_direct", arrivals[:1]),
        "interrupt": stream(args, release, pin, "interrupt", args.work / "resume", "hash_direct", arrivals[:1], stop=True),
        "resume": stream(args, release, pin, "resume", args.work / "resume", "hash_direct", arrivals),
    }
    for name, value in cases.items():
        for (sequence, key), row in zip(arrivals, value["rows"]):
            assert row["seq"] == sequence and row["status"] == "published"
            assert row["heads"] == reference["endpoints"][row["route"]]["endpoints"][keys.index(key)], name
        if value["summary"] is not None:
            assert value["summary"]["counts"]["graph_reuses"] == 0
    assert cases["light"]["summary"]["counts"]["full_calls"] == cases["light"]["summary"]["invocation_heavy_weight_reads"] == 0
    assert cases["full"]["summary"]["counts"]["full_calls"] == 4
    assert cases["full"]["summary"]["counts"]["graph_builds"] == 4
    assert cases["direct"]["summary"]["counts"]["full_calls"] <= BUDGET
    assert cases["direct"]["summary"]["counts"]["gate_calls"] == 0
    assert identity(cases["direct"]["rows"][0]) == identity(cases["short"]["rows"][0])
    assert cases["resume"]["rows"][0]["replayed"] and cases["resume"]["rows"][0]["new_heavy_weight_reads"] == 0
    assert [identity(row) for row in cases["direct"]["rows"]] == [identity(row) for row in cases["resume"]["rows"]]
    assert cases["resume"]["summary"]["last_record_hash"] == cases["direct"]["summary"]["last_record_hash"]
    assert not cases["resume"]["summary"]["uncertain_attempts"]

    proof = dict(status="passed", candidate=args.expected_commit, release_sha256=pin,
                 previous_head_receipt=PREVIOUS_REFERENCE, current_inputs=4,
                 before_future_exact=True, one_raw_open_per_arrival=True, capped_heavy=BUDGET, seed=SEED,
                 historic_heads_exact=True, replay_kept_exact_record_chain=True, label_reads=0,
                 query_reads=0, optimizer_updates=0, cases={key: {
                     "rows": [identity(row) | {"replayed": row["replayed"],
                                               "new_heavy_weight_reads": row["new_heavy_weight_reads"]}
                              for row in value["rows"]],
                     "summary": None if value["summary"] is None else {
                         k: v for k, v in value["summary"].items() if k != "stream_open_to_eof_ms"
                     },
                 } for key, value in cases.items()})
    save(args.work / "proof.json", proof)
    if args.proof_only:
        return
    timing = {
        key: dict(setup_ms=v["setup_ms"], first_ms=v["first_ms"], wall_ms=v["wall_ms"],
                  per_request_wait_ms=v["per_request_wait_ms"],
                  materialization_ms=[row["materialized_ms"] for row in v["rows"]])
        for key, v in cases.items()
    }
    save(args.work / "timing.json", dict(publication_ms=publish_ms, cases=timing))


if __name__ == "__main__":
    main()
