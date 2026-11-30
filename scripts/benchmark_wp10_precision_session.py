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

from run_wp10_fixed_session import CONTRACT, ROOT, elapsed, read_json, verify_checkout

sys.path.insert(0, str(ROOT))
from research_runtime import external_directory, write_json
from transfer.shared_gpu_lease import dispatch_lease

ENTRY = ROOT / "scripts/run_wp10_fixed_session.py"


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
    def __init__(self, stack, opts, arm, target, rule, lease_fd):
        self.arm = arm
        self.start = perf_counter_ns()
        errors = stack.enter_context(target.with_suffix(".stderr.log").open("xb"))
        self.child = stack.enter_context(subprocess.Popen([
            sys.executable, "-B", str(ENTRY), "--expected-commit", opts.expected_commit,
            "--producer", str(opts.producer), "--capsule", str(opts.capsule), "--proof-dir", str(opts.proof_dir),
            "--references", str(opts.reference_dir / "reference-hashes.json"), "--arm", arm, "--out", str(target),
            "--lease-fd", str(lease_fd),
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, bufsize=0, pass_fds=(lease_fd,)))
        stack.callback(self.kill)
        row = event(self.child, "ready")
        assert (row["arm"], row["commit"], row["producer"], row["gpu"], row["observations_sha256"]) == (
            arm, opts.expected_commit, rule["source_commit"], rule["gpu"], rule["observations_sha256"])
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
        for key in ("label_reads", "query_reads", "optimizer_updates", "calibration_updates"):
            assert receipt[key] == 0
        return dict(parent_ms=parent_ms, publication_ms=data["published_ms"],
                    staged_ms=data["staged_ms"], verification_ms=data["verification_ms"],
                    head_hashes=data["head_hashes"], original_producer=receipt)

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


def run(args, root, rule, lease_fd):
    arms = rule["arms"]
    warm, cold = [], []
    scans = rule["warmup_scans"] + rule["warm_measured_scans"]
    warm_root, cold_root = root / "warm", root / "cold"
    warm_root.mkdir()
    cold_root.mkdir()
    with ExitStack() as stack:
        workers = {arm: Session(stack, args, arm, warm_root / arm, rule, lease_fd) for arm in arms}
        for i in range(scans):
            order = ordered(arms, i)
            rows = {arm: workers[arm].scan(i) for arm in order}
            warm.append(dict(round=i, warmup=i < rule["warmup_scans"], order=order, scans=rows))
        warm_workers = {arm: dict(startup_ms=worker.ready_ms, process_ms=worker.finish(scans))
                        for arm, worker in workers.items()}
    for i in range(rule["cold_measured_scans"]):
        order = ordered(arms, i)
        rows = {}
        for arm in order:
            with ExitStack() as stack:
                worker = Session(stack, args, arm, cold_root / f"{i:02d}-{arm}", rule, lease_fd)
                row = worker.scan(0)
                first = elapsed(worker.start)
                process_total = worker.finish(1)
            rows[arm] = dict(row, startup_ms=worker.ready_ms, first_publication_ms=first, process_ms=process_total)
        cold.append(dict(round=i, order=order, scans=rows))
    return dict(warm=warm, cold=cold, warm_workers=warm_workers, commit=args.expected_commit,
                existing_qualified_producer=rule["source_commit"], gpu=rule["gpu"], new_qualification=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    for name in ("producer", "capsule", "proof-dir", "reference-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    verify_checkout(ROOT, args.expected_commit)
    rule = read_json(CONTRACT)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != rule["gpu"]:
        raise ValueError("Bind the original qualified physical GPU")
    root = external_directory(args.out)
    root.mkdir()
    with dispatch_lease(rule["gpu"]) as lease:
        result = run(args, root, rule, lease.fileno())
    verify_checkout(ROOT, args.expected_commit)
    write_json(root / "session.json", result)


if __name__ == "__main__":
    main()
