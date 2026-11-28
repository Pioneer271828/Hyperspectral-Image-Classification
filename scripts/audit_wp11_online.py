"""Exercise the normal public streaming CLI over a live pipe with unknown tails."""

import argparse
import json
from pathlib import Path
import select
import subprocess
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "scripts/run_wp11_execution.py"
FIRST = (0, "known")
TAIL_A = [(1, "unknown"), (2, "unknown"), (3, "light-fault"), (4, "known")]
TAIL_B = [(3, "light-fault"), (1, "unknown"), (2, "unknown"), (4, "known")]


def ms(start):
    return (perf_counter_ns() - start) / 1e6


def read_event(process):
    if not select.select([process.stdout], [], [], 40)[0]:
        raise TimeoutError("No stream event arrived")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(process.stderr.read().decode(errors="replace"))
    return json.loads(line)


def event_identity(row):
    return {key: value for key, value in row.items()
            if key not in {"response_ms", "arrival_to_ready_ms", "replayed"}}


def endpoint_identity(row):
    return {key: row[key] for key in ("request", "status", "route", "route_reason", "heads", "counts")}


def execute(commit, folder, sequence, *, stop=False, budget=2):
    command = [sys.executable, "-B", str(ENTRY), "--expected-commit", commit, "deploy-stream",
               "--engineering-fixture", "--heavy-budget", str(budget), "--out", str(folder)]
    start = perf_counter_ns()
    with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0) as process:
        try:
            ready = read_event(process)
            setup = ms(start)
            assert ready["event"] == "ready" and ready["policy"]["threshold"] == 0.
            rows, waits = [], []
            stream_start = perf_counter_ns()
            for seq, (fixture_id, kind) in sequence:
                arrival = perf_counter_ns()
                payload = dict(seq=seq, fixture_id=fixture_id, kind=kind)
                process.stdin.write((json.dumps(payload) + "\n").encode())
                # This wait occurs before delivery of any future line.
                row = read_event(process)
                waits.append(ms(arrival))
                assert row["event"] == "response" and row["seq"] == seq
                rows.append(row)
            if stop:
                process.kill()
                process.wait(timeout=10)
                summary = None
                assert process.returncode < 0
            else:
                process.stdin.close()
                summary = read_event(process)
                assert summary["event"] == "eof"
                assert process.wait(timeout=40) == 0
                assert not process.stderr.read()
            return dict(rows=rows, summary=summary, process_setup_ms=setup,
                        first_response_wait_ms=waits[0] if waits else None,
                        each_response_wait_ms=waits, stream_wall_ms=ms(stream_start), interrupted=stop)
        finally:
            if process.poll() is None:
                process.kill()


def proof(cases):
    a, b, prefix = (cases[key] for key in ("order_a", "order_b", "prefix_tail"))
    first = event_identity(a["rows"][0])
    assert first == event_identity(b["rows"][0]) == event_identity(prefix["rows"][0])
    assert a["summary"]["counts"] == b["summary"]["counts"]
    assert sorted(row["request"] for row in a["rows"]) == sorted(row["request"] for row in b["rows"])
    endpoints = lambda value: {row["request"]: endpoint_identity(row) for row in value["rows"]}
    assert endpoints(a) == endpoints(b)
    assert a["summary"]["overage_causes"] == {"light_failure": 1}
    assert b["summary"]["overage_causes"] == {"metadata_or_coverage": 1}
    assert prefix["summary"]["counts"]["full_calls"] == 0 and prefix["summary"]["heavy_budget"] == 2
    assert a["summary"]["counts"]["light_calls"] == a["summary"]["counts"]["full_calls"] == 3
    assert a["summary"]["counts"]["graph_builds"] == 3 and a["summary"]["counts"]["graph_reuses"] == 0
    resumed = cases["resume"]
    assert resumed["rows"][0]["replayed"] and resumed["summary"]["uncertain_attempts"] == 0
    assert [event_identity(row) for row in resumed["rows"]] == [event_identity(row) for row in a["rows"][1:]]
    assert resumed["summary"]["counts"] == a["summary"]["counts"]
    assert resumed["summary"]["last_record_hash"] == a["summary"]["last_record_hash"]
    failed = cases["failed_full"]["rows"][0]
    assert failed["status"] == "required_full_failed" and failed["heads"] == []
    assert failed["counts"]["full_calls"] == failed["counts"]["graph_builds"] == 0
    assert cases["failed_full"]["summary"]["published"] == 1

    # The separate deterministic projection is used for a fresh restore.
    return dict(
        status="passed", same_prefix_before_future=True, same_requests_reordered=True,
        replay_without_new_calls=True, budget_kind="soft_limit_required_full_is_charged",
        evidence_scope="synthetic_engineering_only", real_inputs=0, labels_read=0, query_reads=0, optimizer_updates=0,
        cases={key: {
            "rows": [event_identity(r) | {"replayed": r["replayed"]} for r in value["rows"]],
            "summary": None if value["summary"] is None else {
                k: v for k, v in value["summary"].items()
                if k not in ("first_arrival_to_ready_ms", "stream_open_to_eof_ms")
            },
        } for key, value in cases.items()},
    )


def run(commit, target):
    path_a = list(enumerate([FIRST, *TAIL_A]))
    path_b = list(enumerate([FIRST, *TAIL_B]))
    resume_dir = target / "resumable"
    cases = {
        "order_a": execute(commit, target / "a", path_a),
        "order_b": execute(commit, target / "b", path_b),
        "prefix_tail": execute(commit, target / "prefix", path_a[:1]),
        "interrupt": execute(commit, resume_dir, path_a[:2], stop=True),
        "resume": execute(commit, resume_dir, path_a[1:]),
        "failed_full": execute(commit, target / "failed", [(0, (7, "full-fault")), (1, (9, "known"))], budget=0),
    }
    return proof(cases), {
        key: {metric: value[metric] for metric in ("process_setup_ms", "first_response_wait_ms",
                                                  "each_response_wait_ms", "stream_wall_ms", "interrupted")}
        for key, value in cases.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--proof", required=True, type=Path)
    parser.add_argument("--timing", required=True, type=Path)
    args = parser.parse_args()
    assert __debug__ and all(path.resolve().is_relative_to(Path("/dev/shm"))
                             for path in (args.work, args.proof, args.timing))
    args.work.mkdir()
    evidence, times = run(args.expected_commit, args.work)
    for path, payload in ((args.proof, evidence), (args.timing, times)):
        with path.open("x", encoding="utf-8") as output:
            json.dump(payload, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
