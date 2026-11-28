"""Measure fixed-call WP11 paths on a pinned label-free development replay."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.wp11_call_budget import ARMS, load_stage, ms, prepare, require, run_lane, stage_runtime
from inference.wp11_frozen_deployment import sha
from research_runtime import code_snapshot, require_frozen_code
from transfer.container_runtime import training_container_kind

COLD_ROUNDS = 3
WARM_ROUNDS = 6


def save(path, result):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def summary(samples):
    return dict(p50=float(np.quantile(samples, .50)), p95=float(np.quantile(samples, .95)), n=len(samples))


def one_worker(stage, pin, arm):
    start = perf_counter_ns()
    plan, requests = load_stage(stage, pin)
    read_ms = ms(start)
    loads = []
    started_runtime = perf_counter_ns()
    runtime = stage_runtime(stage, plan, arm, loads)
    setup_ms = ms(started_runtime)
    measured = run_lane(runtime, requests, plan, arm)
    require(len(loads) == (arm != "light"), "Unexpected cold checkpoint reads")
    return dict(measured, input_auth_ms=read_ms, runtime_setup_ms=setup_ms,
                full_checkpoint_reads=len(loads), full_checkpoint_ms=sum(loads),
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def compatibility(reference):
    full, light = reference["full"]["endpoints"], reference["light"]["endpoints"]
    for row in reference.values():
        expected = [full[i] if route == "full" else light[i] for i, route in enumerate(row["route_types"])]
        require(row["endpoints"] == expected, f"{row['arm']}: full/light endpoint identity differs")
    require(reference["random_direct"]["endpoints"] == reference["random_probe"]["endpoints"],
            "Probe and direct control must publish identical predictions")
    require(reference["random_direct"]["route_types"] != reference["content"]["route_types"],
            "Random draw must vary allocation")
    require(sum(a != b for a, b in zip(reference["random_direct"]["route_types"],
                                      reference["direct_fault"]["route_types"], strict=True)) == 1,
            "Fault changed more than one endpoint")


def identity(row):
    return {key: row[key] for key in ("arm", "counts", "output_hash", "endpoints", "route_types")}


def collect(args, code, *, time_paths):
    plan, requests = load_stage(args.stage, args.plan_sha)
    runtimes = {}
    cold, warm, reference = [], [], {}
    for arm in ARMS:
        loads = []
        runtime = stage_runtime(args.stage, plan, arm, loads)
        row = run_lane(runtime, requests, plan, arm)
        require(len(loads) == (arm != "light"), "Unexpected preparation checkpoint reads")
        reference[arm] = identity(row)
        runtimes[arm] = (runtime, loads)
    compatibility(reference)
    receipt = dict(
        status="passed", commit=code["commit"], plan_sha256=args.plan_sha, source_sha256=plan["source_sha256"],
        frozen_input_hash=plan["input_hash"], frozen_model_states=plan["states"], work_groups=plan["cohort_counts"],
        requests=plan["observed_requests"], pixels=plan["observed_pixels"], random_seed=plan["seed"],
        endpoints=reference, original_coverage_counts=plan["historical_coverage_counts"],
        labels_read=0, query_reads=0, optimizer_updates=0,
        cpu_device="single_affinity_core", graph_policy="rebuild", real_online_thresholds_tested=0,
    )
    if not time_paths:
        return receipt

    # Cold includes interpreter start/import, authorized file loading and CPU output materialization.
    # Wall clock continues through receipt collection; the internal phases are also recorded.
    for repeat in range(COLD_ROUNDS):
        order = ARMS[repeat:] + ARMS[:repeat]
        for arm in order:
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--expected-commit", code["commit"],
                       "worker", "--stage", str(args.stage), "--plan-sha", args.plan_sha, "--arm", arm]
            start = perf_counter_ns()
            response = subprocess.check_output(command, cwd=ROOT, text=True)
            elapsed = ms(start)
            row = json.loads(response)
            require(identity(row) == reference[arm], "Cold endpoint or actual work differs")
            cold.append(dict(repeat=repeat, order=order, process_ms=elapsed,
                             **{k: v for k, v in row.items() if k != "endpoints"}))

    # Warm measures resident model/inputs from dispatch through CPU materialization,
    # including graph/rank work. Authentication and common staging are outside this window.
    for repeat in range(WARM_ROUNDS):
        order = ARMS[repeat:] + ARMS[:repeat]
        for arm in order:
            runtime, loads = runtimes[arm]
            before = len(loads)
            row = run_lane(runtime, requests, plan, arm)
            require(identity(row) == reference[arm] and len(loads) == before, "Warm identity or model residency differs")
            warm.append(dict(repeat=repeat, order=order, full_checkpoint_reads=0,
                             **{k: v for k, v in row.items() if k != "endpoints"}))
    counts = {
        arm: {
            "cold_process_ms": summary([row["process_ms"] for row in cold if row["arm"] == arm]),
            "warm_forward_to_cpu_ms": summary([row["forward_to_cpu_ms"] for row in warm if row["arm"] == arm]),
            "warm_graph_ms": summary([row["graph_ms"] for row in warm if row["arm"] == arm]),
            "max_cold_rss_kib": max(row["max_rss_kib"] for row in cold if row["arm"] == arm),
        } for arm in ARMS
    }
    return dict(receipt, cold=cold, warm=warm, summary=counts,
                same_heavy_calls=["content", "random_probe", "random_direct"], time_matched_claim=False,
                cold_scope="new process through serialized hash receipt and exit; OS cache uncontrolled",
                warm_scope="resident models and input; dispatch through CPU prediction materialization",
                random_assignment_reuses_content_scores=False,
                cold_scope_repeats=COLD_ROUNDS, warm_scope_repeats=WARM_ROUNDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    stages = parser.add_subparsers(dest="stage_name", required=True)
    init = stages.add_parser("prepare")
    init.add_argument("--paper-case", required=True, type=Path)
    init.add_argument("--existing-unlabeled", required=True, type=Path)
    init.add_argument("--stage", required=True, type=Path)
    for stage in ("bench", "verify", "worker"):
        runner = stages.add_parser(stage)
        runner.add_argument("--stage", required=True, type=Path)
        runner.add_argument("--plan-sha", required=True)
        if stage == "worker":
            runner.add_argument("--arm", choices=ARMS, required=True)
        else:
            runner.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    code = code_snapshot()
    require(training_container_kind() == "lxc" and __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and not torch.cuda.is_available() and not code["dirty"] and code["commit"] == args.expected_commit,
            "Authorized clean CPU LXC at exact commit required")
    require(args.stage.resolve().is_relative_to(Path("/dev/shm")), "Use a fresh LXC memory-backed stage")
    torch.set_num_threads(1)
    if args.stage_name == "prepare":
        require(not args.stage.exists(), "Use a fresh staged capsule")
        plan = prepare(args.paper_case.resolve(), args.existing_unlabeled.resolve(), args.stage.resolve())
        print(json.dumps(dict(plan_sha256=sha(args.stage / "plan.json"), input_hash=plan["input_hash"],
                              requests=plan["observed_requests"], pixels=plan["observed_pixels"])))
    else:
        require(len(os.sched_getaffinity(0)) == 1, "Use one pinned CPU core")
        if args.stage_name == "worker":
            print(json.dumps(one_worker(args.stage, args.plan_sha, args.arm), sort_keys=True, allow_nan=False))
        else:
            require(args.out.resolve().is_relative_to(Path("/dev/shm")) and not args.out.exists(),
                    "Use a fresh memory-backed receipt path")
            save(args.out, collect(args, code, time_paths=args.stage_name == "bench"))
    require_frozen_code(code)


if __name__ == "__main__":
    main()
