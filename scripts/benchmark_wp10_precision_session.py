"""Measure fixed capsule scans from arrival through guarded publication."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import select
import subprocess
import sys
from time import perf_counter_ns

if __package__:
    from .run_wp10_fixed_session import CONTRACT, ROOT, elapsed, read_json, verify_checkout
else:
    from run_wp10_fixed_session import CONTRACT, ROOT, elapsed, read_json, verify_checkout

sys.path.insert(0, str(ROOT))
from research_runtime import external_directory, write_json
from transfer.shared_gpu_lease import dispatch_lease

ENTRY = ROOT / "scripts/run_wp10_fixed_session.py"
RESIDENT_PLAN = ROOT / "docs/references/wp10-resident-precision-20261202.json"
GRAPH_PLAN = ROOT / "docs/references/wp10-graph-replay-cost-20261202.json"


def event(child, name):
    if not select.select([child.stdout], [], [], 180)[0]:
        raise TimeoutError(f"No worker {name} event")
    line = child.stdout.readline()
    if not line:
        raise ValueError(f"Worker exited before {name}")
    row = json.loads(line)
    if row["event"] != name:
        raise ValueError(f"Expected worker event {name}")
    return row


class Session:
    def __init__(self, stack, opts, arm, target, rule, lease_fd, *, session_mode="per-scan",
                 graph_cache="rebuild", telemetry=None):
        self.arm = arm
        self.session_mode = session_mode
        self.graph_cache = graph_cache
        self.graph_hash = None
        self.start = perf_counter_ns()
        errors = stack.enter_context(target.with_suffix(".stderr.log").open("xb"))
        self.child = stack.enter_context(subprocess.Popen([
            sys.executable, "-B", str(ENTRY), "--expected-commit", opts.expected_commit,
            "--producer", str(opts.producer), "--capsule", str(opts.capsule), "--proof-dir", str(opts.proof_dir),
            "--references", str(opts.reference_dir / "reference-hashes.json"), "--arm", arm, "--out", str(target),
            "--lease-fd", str(lease_fd), "--session-mode", session_mode, "--graph-cache", graph_cache,
            *(["--telemetry", telemetry] if telemetry else []),
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, bufsize=0, pass_fds=(lease_fd,)))
        stack.callback(self.kill)
        row = event(self.child, "ready")
        if row.get("telemetry") != telemetry:
            raise ValueError("The worker entered a different telemetry backend")
        assert (row["arm"], row["commit"], row["producer"], row["gpu"], row["observations_sha256"]) == (
            arm, opts.expected_commit, rule["source_commit"], rule["gpu"], rule["observations_sha256"])
        if (row["session_mode"], row["graph_cache"]) != (session_mode, graph_cache):
            raise ValueError("The worker entered a different precision residency policy")
        self.ready_ms = elapsed(self.start)

    def kill(self):
        if self.child.poll() is None:
            self.child.kill()
            self.child.wait()

    def scan(self, ordinal):
        started = perf_counter_ns()
        self.child.stdin.write((json.dumps(dict(seq=ordinal)) + "\n").encode())
        data = event(self.child, "scan")
        parent_ms = elapsed(started)
        assert data["seq"] == ordinal and data["arm"] == self.arm and data["selected"] == self.arm
        receipt = data["producer"]
        cache = receipt.get("resident", {}).get("graph_cache")
        if self.graph_cache == "bounded-frozen":
            expected = (5, 0) if ordinal == 0 else (0, 5)
            if cache is None or (receipt["counts"]["graph_builds"], receipt["counts"]["graph_reuses"]) != expected:
                raise ValueError("The worker did not execute the registered graph replay policy")
            if ordinal == 0:
                self.graph_hash = cache["graph_sha256"]
            elif cache["graph_sha256"] != self.graph_hash:
                raise ValueError("The worker changed the frozen graph across requests")
        elif cache is not None:
            raise ValueError("The rebuild arm reported a graph cache")
        for key in ("label_reads", "query_reads", "optimizer_updates", "calibration_updates"):
            assert receipt[key] == 0
        return dict(parent_ms=parent_ms, publication_ms=data["published_ms"],
                    staged_ms=data["staged_ms"], verification_ms=data["verification_ms"],
                    transaction_admission_ms=data["transaction_admission_ms"],
                    precommit_source_ms=data["precommit_source_ms"],
                    head_hashes=data["head_hashes"], original_producer=receipt,
                    **({"telemetry_samples": data["telemetry_samples"]} if "telemetry_samples" in data else {}))

    def finish(self, scans):
        self.child.stdin.close()
        row = event(self.child, "eof")
        if row["completed_scans"] != scans or any(row[k] for k in ("labels_read", "query_reads", "optimizer_updates")):
            raise ValueError("The worker did not complete its fixed number of scans")
        if self.child.wait(timeout=180) != 0:
            raise ValueError("The worker failed after its scan")
        return elapsed(self.start)


def ordered(arms, offset):
    offset %= len(arms)
    return arms[offset:] + arms[:offset]


def run(args, root, rule, lease_fd, resident=None):
    schedule = rule if resident is None else resident
    specs = (dict((arm, dict(arm=arm, session_mode="per-scan")) for arm in rule["arms"])
             if resident is None else resident["arms"])
    arms = list(specs)
    warm, cold = [], []
    scans = schedule["warmup_scans"] + schedule["warm_measured_scans"]
    warm_root, cold_root = root / "warm", root / "cold"
    warm_root.mkdir()
    cold_root.mkdir()
    with ExitStack() as stack:
        workers = {name: Session(stack, args, target=warm_root / name, rule=rule, lease_fd=lease_fd, **spec)
                   for name, spec in specs.items()}
        for i in range(scans):
            order = ordered(arms, i)
            rows = {arm: workers[arm].scan(i) for arm in order}
            warm.append(dict(round=i, warmup=i < schedule["warmup_scans"], order=order, scans=rows))
        warm_workers = {arm: dict(startup_ms=worker.ready_ms, process_ms=worker.finish(scans))
                        for arm, worker in workers.items()}
    for i in range(schedule["cold_measured_scans"]):
        order = ordered(arms, i)
        rows = {}
        for name in order:
            spec = specs[name]
            with ExitStack() as stack:
                worker = Session(stack, args, target=cold_root / f"{i:02d}-{name}", rule=rule, lease_fd=lease_fd, **spec)
                row = worker.scan(0)
                first = elapsed(worker.start)
                process_total = worker.finish(1)
            rows[name] = dict(row, startup_ms=worker.ready_ms, first_publication_ms=first, process_ms=process_total)
        cold.append(dict(round=i, order=order, scans=rows))
    return dict(warm=warm, cold=cold, warm_workers=warm_workers, commit=args.expected_commit,
                existing_qualified_producer=rule["source_commit"], gpu=rule["gpu"], new_qualification=False,
                mode_comparison=specs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resident-comparison", action="store_true")
    mode.add_argument("--comparison", choices=("precision-residency", "graph-replay", "telemetry"))
    for name in ("producer", "capsule", "proof-dir", "reference-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    verify_checkout(ROOT, args.expected_commit)
    rule = read_json(CONTRACT)
    resident = read_json(RESIDENT_PLAN) if args.resident_comparison else None
    if args.comparison is not None:
        registered = read_json(GRAPH_PLAN)
        if args.comparison == "telemetry":
            # Opposite positions give each pair equal AB/BA order in each four-round cycle.
            arms = {}
            for backend in ("nvidia-smi", "nvml"):
                for label, arm in (("fp32", "budget-fp32"), ("int8", "optimized")):
                    arms[f"{label}-{backend}"] = dict(arm=arm, session_mode="resident",
                                                     graph_cache="bounded-frozen", telemetry=backend)
        else:
            arms = registered[args.comparison]
        resident = dict(registered["schedule"], arms=arms)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != rule["gpu"]:
        raise ValueError("Bind the original qualified physical GPU")
    root = external_directory(args.out)
    root.mkdir()
    with dispatch_lease(rule["gpu"]) as lease:
        result = run(args, root, rule, lease.fileno(), resident)
    verify_checkout(ROOT, args.expected_commit)
    write_json(root / "session.json", dict(result, comparison=args.comparison))


if __name__ == "__main__":
    main()
