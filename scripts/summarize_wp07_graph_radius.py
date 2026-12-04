"""Validate the small WP07 graph-path audit and produce a portable evidence receipt."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

GPU_BY_SCENE = {
    "xuzhou": ("GPU-0c958696-3721-4009-628f-befb0ef9b867", "GPU 0"),
    "whu-honghu": ("GPU-1c123d1c-2962-6a75-ca3a-b2f13a09e964", "GPU 6"),
}
MODE = "wp07_graph_radius_mechanism_v1"


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def lane_clock(path, gpu):
    rows = path.read_text().splitlines()
    stamps = [row for row in rows if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", row)]
    require(len(stamps) == 2, "Lane is still running or did not record both clock marks")
    start, end = map(datetime.fromisoformat, stamps)
    return dict(device=gpu, started_in_lxc=stamps[0], ended_in_lxc=stamps[-1],
                lane_wall_seconds=(end-start).total_seconds())


def publish(capture, plan_sha, out, oracle):
    raw = (capture / "plan.json").read_bytes()
    require(digest(raw) == plan_sha, "Frozen radius plan digest differs")
    plan = json.loads(raw)
    require(plan["schema"] == MODE and plan["forwards"] == 570 and len(plan["cases"]) == 38
            and plan["train_updates"] == plan["query_reads"] == 0 and plan["role"] == "devval",
            "Unexpected audit scope or case inventory")
    receipt_rows, failures, clocks, classes = [], [], [], []
    for scene, (device, label) in GPU_BY_SCENE.items():
        cases = [row for row in plan["cases"] if row["device"] == device]
        require(len(cases) == 19 and all(row["scene"] == scene for row in cases), "Original physical lane differs")
        clocks.append(lane_clock(capture / f"{device}.log", label))
        for index, expected in enumerate(cases):
            path = capture / device / f"{index:03d}.json"
            if not path.exists():
                failures.append(dict(case=expected["case"], status="unavailable"))
                continue
            raw_case = path.read_bytes()
            case = json.loads(raw_case)
            require(case["case"] == expected["case"], "Captured a different endpoint")
            if case["status"] == "failed":
                failures.append(dict(case=case["case"], status="failed", reason=case["reason"]))
                continue
            require(case["status"] == "verified" and case["plan_sha256"] == plan_sha and
                    all(case[k] == expected[k] for k in ("scene", "seed", "factor", "variant", "state", "checkpoint", "step")) and
                    len(case["views"]) == expected["views"] and
                    [row["ordinal"] for row in case["views"]] == list(range(expected["views"])),
                    "Frozen endpoint, band or ordinal coverage changed")
            base = {**{k: case[k] for k in ("case", "scene", "seed", "factor", "variant", "state", "checkpoint", "step", "kind")},
                    "physical_lane": label, "capture_sha256": digest(raw_case)}
            for view in case["views"]:
                require(view["band"] in ("full", "even_retained_positions"), "Unknown band view")
                receipt_rows.append({**base, **{k: v for k, v in view.items() if k != "graph_head_class_counts"}})
                if case["kind"] == "positive_radius_swap":
                    for i, row in enumerate(view["graph_head_class_counts"], 1):
                        require(all(0 <= n <= row[0] for n in row[1:]), "Class count exceeds the release")
                        classes.append(dict(scene=scene, band=view["band"], ordinal=view["ordinal"], class_id=i,
                                            denominator=row[0], near_correct=row[1], wide_correct=row[2],
                                            changed_predictions=row[3]))
    negative = [row for row in receipt_rows if row["kind"] == "original_two_radius"]
    positive = [row for row in receipt_rows if row["kind"] == "positive_radius_swap"]
    actual = [row for row in positive if row["extra_positive_edges"] > 0]
    geometry = Counter((row["scene"], row["factor"], tuple(row["grid"])) for row in negative)
    positive_geometry = Counter((row["scene"], tuple(row["grid"]), row["narrow_edges"], row["wide_edges"],
                                 row["extra_two_hop_region_pairs"], row["extra_pixel_pairs"]) for row in positive)
    require(len(negative) <= 540 and len(positive) <= 30 and all(
        row["extra_positive_edges"] == 0 and row["adjacency_exact"] and row["stage1_exact"] and
        row["stage2_exact"] and row["broadcast_exact"] for row in negative),
        "The saved negative evidence contains an unresolved propagation difference")
    summary = dict(scope="released_devval", source=plan["source"], plan_sha256=plan_sha,
                   oracle_log_sha256=digest(oracle.read_bytes()), verified_original_views=len(negative),
                   planned_original_views=540, verified_original_size_views=len(positive), planned_original_size_views=30,
                   original_size_views_with_new_edges=len(actual),
                   original_size_views_with_changed_stage1=sum(not row["stage1_exact"] for row in actual),
                   original_size_views_with_changed_stage2=sum(not row["stage2_exact"] for row in actual),
                   original_size_views_with_changed_broadcast=sum(not row["broadcast_exact"] for row in actual),
                   original_size_views_with_new_pixel_reach=sum(row["extra_pixel_pairs"] > 0 for row in actual),
                   original_views_by_geometry=[dict(scene=scene, factor=factor, grid=grid, views=n)
                                               for (scene, factor, grid), n in sorted(geometry.items())],
                   original_size_geometry=[dict(scene=scene, grid=grid, radius1_edges=a, radius2_edges=b,
                                                extra_two_hop_region_pairs=paths, extra_pixel_pairs=pixels, views=n)
                                           for (scene, grid, a, b, paths, pixels), n in sorted(positive_geometry.items())],
                   optimizer_updates=0, query_reads=0, raw_gt_reads=0, lanes=clocks, failed_cases=failures)
    out.mkdir()
    (out / "radius-evidence.json").write_text(json.dumps(
        dict(summary=summary, views=receipt_rows, positive_graph_head_class_counts=classes),
        sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    (out / "oracle.log").write_bytes(oracle.read_bytes())
    print(json.dumps(summary, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("plan_sha")
    parser.add_argument("out", type=Path)
    parser.add_argument("oracle", type=Path)
    args = parser.parse_args()
    publish(args.capture, args.plan_sha, args.out, args.oracle)


if __name__ == "__main__":
    main()
