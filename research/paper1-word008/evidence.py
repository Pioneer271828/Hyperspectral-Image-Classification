"""Recompute Word 008 measurements from frozen acceptance receipts."""
import csv
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median, mean

PRODUCER = "84faa03ab413324b337d3fd1f525fbda451afde4"
WP10 = "c6c9085776f44c6dc64a1a19757dcba23ecfa905"
SEEDS = (64, 512, 2048)
NORMS = ("retained", "fixed_row_mass")
ARMS = ("full", "important", "low_weight", "random_67242", "random_67243")
HEADS = ("fused", "graph", "cnn")
EXPERIMENTS = {
    "precision-residency": ("fp32-reload", "fp32-resident", "int8-reload", "int8-resident"),
    "graph-replay": ("fp32-rebuild", "fp32-reuse", "int8-rebuild", "int8-reuse")
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def inputs(root):
    index = root / "source-pins.json"
    require(sha(index) == "229d8e018630e9909d9879595ff02179598c9d19091b70cd98f26208e7b57724",
            "source pin manifest")
    for pin in read(index):
        require(sha(root / pin["path"]) == pin["sha256"], f"source pin {pin['path']}")
    release = root / "wp06-release"
    for pin in (release / "LXC_SHA256SUMS.txt").read_text().splitlines():
        digest, path = pin.split("  ", 1)
        require(sha(release / path) == digest, f"WP06 original LXC pin {path}")


def near(a, b, label, atol=0.002):
    require(abs(float(a) - float(b)) <= atol, f"{label}: {a} != {b}")


def p95(values):
    values = sorted(values)
    position = 0.95 * (len(values) - 1)
    left = int(position)
    return values[left] + (position-left) * (values[left+1]-values[left])


def pro(scan):
    return scan["original_producer"]


def resident(scan):
    return pro(scan).get("resident") or {}


def stage(scan, key):
    return resident(scan).get("stages_ms", {}).get(key, 0)


def signatures(scan):
    return tuple(tuple(tile[h] for h in HEADS) for tile in scan["head_hashes"])


def recompute_wp10(root):
    timings, contrasts, endpoints = {}, {}, {}
    summary = {(x["comparison"], x["arm"]): x for x in rows(root / "summary_2x2_metrics.csv")}
    pairs = rows(root / "paired_2x2_contrasts.csv")
    scans = 0
    for name, arms in EXPERIMENTS.items():
        record = read(root / f"session-{name}.json")
        require(record["commit"] == WP10 and record["comparison"] == name, "WP10 producer or comparison")
        warm, cold = record["warm"], record["cold"]
        require(len(warm) == 13 and len(cold) == 4 and
                [r["warmup"] for r in warm] == [True] + [False]*12, "scan schedule")
        for r in warm + cold:
            require(set(r["scans"]) == set(arms), "WP10 factorial arms")
            for arm, scan in r["scans"].items():
                run = pro(scan)
                route = "qat-first" if arm.startswith("int8") else "fp32"
                require(run["executed"] == route and len(signatures(scan)) == 5
                        and all(len(s) == 64 for t in signatures(scan) for s in t), "WP10 routes")
                require(all(run[k] == 0 for k in ("optimizer_updates", "label_reads",
                        "query_reads", "calibration_updates")), "WP10 scope")
                endpoints.setdefault(route, signatures(scan))
                require(endpoints[route] == signatures(scan), "WP10 endpoint drift")
                scans += 1
        arm_times = {}
        for arm in arms:
            w = [r["scans"][arm] for r in warm[1:]]
            c = [r["scans"][arm] for r in cold]
            times = [r["parent_ms"] for r in w]
            arm_times[arm] = times
            m = {
                "warm_parent_p50_ms": median(times),
                "warm_parent_p95_ms": p95(times),
                "warm_elapsed_p50_ms": median(pro(r)["elapsed_ms"] for r in w),
                "warm_graph_p50_ms": median(pro(r)["graph_ms"] for r in w),
                "warm_load_p50_ms": median(sum(pro(r)["load_ms"]) for r in w),
                "warm_graph_val_p50_ms": median(stage(r, "graph_cache_validate_ms") for r in w),
                "warm_model_guard_p50_ms": median(stage(r, "model_guard_ms") for r in w),
                "cold_first_pub_p50_ms": median(r["first_publication_ms"] for r in c),
            }
            entry = median(stage(r, "device_entry_ms") for r in w)
            exit_ = median(stage(r, "device_exit_ms") for r in w)
            m.update(entry=entry, exit=exit_, telemetry=entry+exit_,
                     telemetry_pct=100*(entry+exit_)/m["warm_parent_p50_ms"],
                     graph_cache_tensor_bytes=median(
                         (resident(r).get("graph_cache") or {}).get("tensor_bytes", 0) for r in w))
            if name == "graph-replay":
                for scan in w:
                    observed = pro(scan)["counts"]
                    require((observed["graph_builds"], observed["graph_reuses"]) ==
                            ((0,5) if arm.endswith("reuse") else (5,0)), "WP10 graph inventory")
            for key in set(m) & summary[name, arm].keys():
                near(m[key], summary[name, arm][key], f"{name}/{arm}/{key}")
            timings[name, arm] = m
        found = set()
        for pair in (p for p in pairs if p["comparison"] == name):
            a, b = pair["arm_a"], pair["arm_b"]
            values = list(zip(arm_times[a], arm_times[b], strict=True))
            delta = median(y-x for x, y in values)
            speed = median(x/y for x, y in values)
            wins = sum(y < x for x, y in values)
            near(delta, pair["paired_median_delta_ms"], "paired median")
            near(speed, pair["paired_median_speedup_x"], "paired speed")
            require(wins == int(pair["arm_b_wins"]) and int(pair["rounds"]) == 12, "paired wins")
            contrasts[name, a, b] = (delta, speed, wins)
            found.add(frozenset((a,b)))
        require(found == {frozenset(p) for p in combinations(arms, 2)}, "pair coverage")
    require(scans == 136 and set(endpoints) == {"fp32", "qat-first"}, "scan count")
    graph = {arm:timings["graph-replay",arm] for arm in EXPERIMENTS["graph-replay"]}
    near(graph["int8-reuse"]["warm_elapsed_p50_ms"],110.75,"manuscript INT8 cached forward",0.005)
    near(graph["int8-reuse"]["warm_parent_p50_ms"],1209.98,"manuscript INT8 transaction",0.005)
    near(graph["int8-rebuild"]["warm_elapsed_p50_ms"]/graph["int8-reuse"]["warm_elapsed_p50_ms"],
         2.14,"manuscript within-INT8 forward speed",0.005)
    shares = [r["telemetry_pct"] for r in graph.values()]
    near(min(shares),50.7,"manuscript lower telemetry share",0.05)
    near(max(shares),60.2,"manuscript upper telemetry share",0.05)
    audit = read(root / "resident-audit.json")
    protection = rows(root / "v5-protection.csv")
    require(audit["commit"] == WP10 and audit["protections"] == len(protection) == 81
            and audit["graphs"]["all_qa_exact"], "independent WP10 audit")
    expected_counts = dict(zip(HEADS, (17,25,8), strict=True))
    for arm in {x["arm"] for x in protection}:
        for head in HEADS:
            cells = sorted((int(x["class_id"]), int(x["support"]), int(x["correct"]))
                           for x in protection if (x["arm"], x["head"]) == (arm,head))
            require([n for _,n,_ in cells] == [5]*9 and [c for c,_,_ in cells] == list(range(1,10))
                    and sum(z for _,_,z in cells) == expected_counts[head], "V5 protection")
    return timings, contrasts


def recompute_wp06(root):
    fixture = read(root / "02_paired_benchmark.json")
    require(fixture["commit"] == PRODUCER, "WP06 producer")
    engineering = {}
    for device in ("cpu","gpu5"):
        record = fixture["devices"][device]
        require(record["exact_equivalence_verified"] and record["enospc_retry_exact_verified"],
                "WP06 engineering exactness")
        for key in ("total_bytes", "max_atomic_write_bytes", "restore_read_bytes",
                    "restore_seconds", "run_seconds", "audit_seconds"):
            legacy, compact = record[f"legacy_{key}"], record[f"compact_{key}"]
            engineering[device, key] = (legacy, compact, 100*(compact/legacy-1))
    plan = read(root / "03_real_zero_update.json")
    require(plan["producer"] == PRODUCER and plan["metric"] == "binned" and
            plan["source_query"] is False and plan["new_updates"] == 0, "WP06 zero-update plan")
    release = root / "wp06-release"
    validation = read(release / "validation.json")
    require(validation["training_commit"] == PRODUCER and validation["total_updates"] == 4500
            and validation["total_compact_commits"] == 330 and validation["endpoint_head_records"] == 180
            and validation["query"] is False and validation["prefix_replay_updates"] == 0
            and validation["completed_reentry_updates"] == 0, "WP06 final scope")
    campaign = read(release / "campaign.json")
    require(sha(release / "campaign.json") == validation["campaign_sha256"], "WP06 campaign link")
    counts, denominators, storage = {}, {}, {}
    for seed in SEEDS:
        p = plan["summary"][f"paviaU/{seed}"]
        require((p["matched_exposures"],p["train_steps"],p["matched_tiles"],p["validation_matched_tiles"],
                 p["validation_tiles"],p["fallback_exposures"]) == (150,150,30,41,41,0), "WP06 pairing")
        folder = release / f"seed-{seed}"
        heads = read(folder / "heads-and-lineage.json")
        replay = read(folder / "prefix-replay.json")
        summary = read(folder / "summary.json")
        lineage = campaign["seeds"][str(seed)]
        require(heads["audit_sha256"] == replay["audit_sha256"] == lineage["sha256"] == summary["audit_sha256"]
                and sha(folder / "prefix-replay.json") == validation["real_prefix_replays"][str(seed)]["prefix_replay_sha256"],
                "WP06 audit identity")
        require(len(heads["arms"]) == len(replay["results"]) == 10 and
                all(x["restored_packet_exact"] and x["validation_tiles"] == 41 and x["cursor"] == 30
                    for x in replay["results"]) and replay["optimizer_updates"] == 0, "WP06 prefix replay")
        storage[seed] = sum(x["storage_breakdown"]["index_bytes"]+x["storage_breakdown"]["object_bytes"]
                            for x in heads["arms"])
        require(storage[seed] == lineage["checkpoint_bytes"] and lineage["updates"] == 1500
                and lineage["phases"] == 30 and lineage["commits"] == 110, "WP06 storage and updates")
        for r in rows(folder / "classes.csv"):
            key = seed, r["normalization"], r["arm"], r["endpoint"], r["head"], int(r["class_id"])
            require(key not in counts and r["step"] == "150", "WP06 selected endpoint")
            n, c = int(r["support"]), int(r["correct"])
            require(0 <= c <= n <= 5 and (r["recall"] == "" if not n else
                    abs(float(r["recall"]) - c/n) < 1e-10), "WP06 class counts")
            counts[key], denominators[key] = c, n
        for arm in heads["arms"]:
            require([e["cursor"] for e in arm["lineage"]] == [0,16,30,46,60,76,90,106,120,136,150],
                    "WP06 checkpoint clock")
            for mode in ("last","selected"):
                for h in HEADS:
                    mtx = arm["endpoints"][mode]["heads"][h]["confusion"]
                    require(len(mtx) == 9 and all(len(x) == 9 for x in mtx), "WP06 confusion shape")
                    k = seed, arm["normalization"], arm["arm"], mode, h
                    require([counts[(*k,c)] for c in range(1,10)] == [mtx[i][i] for i in range(9)]
                            and [sum(row) for row in mtx] == [5]*9, "WP06 class confusion")
    require(len(counts) == 3240, "WP06 class record inventory")
    require(sum(storage.values()) == campaign["checkpoint_bytes"], "WP06 compact byte sum")
    require(sum(storage.values()) == 240845905, "manuscript compact byte sum")
    expected_direct = [5,4,4,4,4,4,0,3,5]
    for key, support in denominators.items():
        require(support == (expected_direct[key[-1]-1] if key[-3]=="diagnostic_direct" else 5),
                "WP06 paired class denominators")
    deltas = {}
    for norm in NORMS:
        for end in ("selected","last","diagnostic_all","diagnostic_direct"):
            for h in HEADS:
                for arm in ARMS[2:]:
                    diff = [sum(counts[s,norm,"important",end,h,k] - counts[s,norm,arm,end,h,k]
                                for k in range(1,10)) for s in SEEDS]
                    deltas[norm,end,h,arm] = diff
    for r in rows(release / "paired-seeds.csv"):
        key = tuple(r[k] for k in ("normalization","endpoint","head","control"))
        require(deltas[key] == [int(r[f"delta_correct_{s}"]) for s in SEEDS], "WP06 signed contrasts")
        near(mean(deltas[key])*100/(33 if key[1]=="diagnostic_direct" else 45), r["mean_delta_pp"],
             "WP06 pp contrast")
    for end,expected in (("last",[-1,1]+[0]*16),("diagnostic_direct",[-1]+[0]*17)):
        comparisons = [d for (_,role,h,_),triple in deltas.items() if (role,h)==(end,"fused") for d in triple]
        require(sorted(comparisons)==sorted(expected), "manuscript fused direction counts")
    return engineering, counts, deltas, storage
