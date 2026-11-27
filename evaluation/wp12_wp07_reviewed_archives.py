"""Restore the independently audited WP07 evidence through WP12 without model execution."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import tarfile

from evaluation.wp12_cost_primitives import pin, timing_summary
from evaluation.wp12_wp07_frozen_conditions import group_head_pairs
from evaluation.wp12_wp07_native_cost import endpoint, old_key, table
from evaluation.wp12_wp07_quality_cost import (
    AXES, HEADS, VIEWS, files, historic_native, read_csv, require, strict_pairs, unique, wp07_quality,
)
from research_runtime import code_snapshot, external_directory, require_frozen_code

BASELINE = "b106be1d0dbafd0c6efc776f230a85912cd3bcf4"
RADIUS_DRAFT = "929f53389dd8ad67c91bbe003eef8fbe49a4a9eaf8c7ebd3125ae1e0ea385ea8"
RADIUS_PRODUCER = "06a7364b65cfb7c5ab8d951f31019162f0812619"
SENSITIVE = ("metadata", "joint", "constant_joint")
CONDITIONS = ("missing", "fixed", "same_descriptor_permuted")
SEEDS = (64, 512, 2048)
ARCHIVE_FILES = {
    "cost": {"costs.csv", "coverage-summary.csv", "coverage.csv", "historical-gates.csv", "matched-heads.csv",
             "mode-costs.csv", "paired-classes.csv", "paired.csv", "receipt.json", "run-summary.json"},
    "conditions": {"class-pairs.csv", "coverage.csv", "encoder-audit.csv", "head-pairs.csv",
                   "historical-training-arm-reference.csv", "original-cost-reference.csv", "paired-condition-summary.csv",
                   "scale-contributions.csv", "mechanism-summary.json", "receipt.json"},
    "geometry": {"radius-evidence.json", "oracle.log"},
    "radius": {"case-audit.json", "run-ledger.json", "classes.csv", "heads.csv", "paired-classes.csv", "paired-heads.csv"},
}


def archive_bytes(path, expected, purpose):
    """Read verified plain members without extraction or executable archive payloads."""
    require(pin(expected) and path.is_file() and 0 < path.stat().st_size <= 16_000_000, "Invalid archive pin or size")
    content = path.read_bytes()
    require(sha256(content).hexdigest() == expected, "Archive bytes do not match their manifest")
    inventory = ARCHIVE_FILES[purpose]
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as source:
        members = {}
        for member in source:
            require(member.name in inventory | {"SHA256SUMS"} and member.name not in members and member.isfile()
                    and 0 <= member.size <= 16_000_000, "Unexpected or repeated archive member")
            with source.extractfile(member) as stream:
                members[member.name] = stream.read()
        require(set(members) == inventory | {"SHA256SUMS"}, "Incomplete archive member inventory")
    manifest = {}
    for line in members.pop("SHA256SUMS").decode("ascii").splitlines():
        digest, sep, name = line.partition("  ")
        require(sep and name in members and name not in manifest and pin(digest), "Malformed archive checksum list")
        manifest[name] = digest
    require(set(manifest) == inventory and all(sha256(data).hexdigest() == manifest[name]
                                                for name, data in members.items()), "Archive member checksum differs")
    if "receipt.json" in members:
        recorded = json.loads(members["receipt.json"])["files"]
        require(all(manifest.get(name) == value for name, value in recorded.items()),
                "Archive and recognized receipt give different checksums")
    return members


def cost_rows(quality, blobs, cost, manifest_sha):
    receipt = json.loads(cost["receipt.json"])
    require(receipt["schema"] == "wp07_wp12_native_fixed_host_cost_v1" and
            receipt["original_accuracy_manifest_sha256"] == manifest_sha and
            receipt["registered_views"] == receipt["verified_same_device_views"] == 228 and
            receipt["unavailable_original_views"] == receipt["other_device_views"] == 0 and
            receipt["optimizer_updates"] == receipt["query_reads"] == receipt["raw_gt_reads"] == 0,
            "Unadmitted scale-100 cost scope")
    q = unique((dict(row, backend="LXC CUDA deterministic original",
                     population=sha256(f'{manifest_sha}/{row["scene"]}/devval'.encode()).hexdigest())
                for row in quality), endpoint)
    t = []
    for raw in read_csv(cost["costs.csv"]):
        row = {**raw, **{key: int(raw[key]) for key in ("seed", "step", "factor", "graph_scale", "n")}}
        for key in ("p50_ms", "p95_ms", "throughput"):
            row[key] = float(raw[key])
        quality_row = q[endpoint(row)]
        require(all(row[k] == quality_row[k] for k in ("checkpoint", "step", "graph_scale", "role", "n"))
                and row["endpoint"] == "selected" and row["boundary"] == "fixed_host_view"
                and row["timed_blocks"] == "1" and row["repeats"] == "5",
                "Cost receipt references a different original checkpoint, scope, or role")
        stat = timing_summary(json.loads(row["samples_ms"]), repeats=5, blocks=1)
        require(all(math.isclose(row[k], stat[name], rel_tol=1e-12)
                    for k, name in (("p50_ms", "p50_ms"), ("p95_ms", "p95_ms"), ("throughput", "blocks_per_second"))),
                "Recorded median, tail or throughput disagrees with raw samples")
        t.append(row)
    pairs = strict_pairs(q.values(), t, boundary="fixed_host_view")
    require(len(pairs) == len(t) == len(q) == 228, "Cost and accuracy identity do not match one-to-one")
    old_heads = unique(read_csv(blobs["accuracy-heads.csv"]), old_key)
    old_classes = unique((row for row in read_csv(blobs["accuracy-classes.csv"]) if row["view"] in VIEWS),
                         lambda r: (*old_key(r), int(r["class_id"])))
    combined, counts = [], []
    published = unique(read_csv(cost["matched-heads.csv"]),
                       lambda r: (r["scene"], int(r["seed"]), int(r["factor"]), r["variant"], r["band"], r["head"]))
    for score, timing in pairs:
        key = endpoint(score)
        joined = {**{k:timing[k] for k in AXES}, "checkpoint":timing["checkpoint"], "role":timing["role"],
                  "boundary":"fixed_host_view", "timed_blocks":1, "repeats":5,
                  **{k:timing[k] for k in ("p50_ms","p95_ms","throughput","throughput_unit","pixels")}}
        for head in HEADS:
            line = old_heads[(*key,head)]
            output = dict(**joined, head=head, n=int(line["n"]), correct=int(line["correct"]),
                          **{m:float(line[m]) for m in ("oa","aa","nll")})
            reference = published[(*key,head)]
            require(reference["state"] == timing["state"] and all(
                float(reference[k]) == output[k] for k in ("oa","aa","nll","p50_ms","p95_ms")),
                "Reproduced head disagrees with the archived accepted join")
            combined.append(output)
            for class_id in range(1, 10 if score["scene"] == "xuzhou" else 23):
                class_row = old_classes[(*key,head,class_id)]
                require(int(class_row["denominator"]) == 5, "Original class denominator differs")
                counts.append(dict(**{k:joined[k] for k in (*AXES,"checkpoint","role")}, head=head,
                                   class_id=class_id, n=5, correct=int(class_row["correct"])))
    require(len(combined) == len(published) == 684 and len(counts) == len(old_classes) == 10602,
            "Original three-head or per-class scope differs")
    return combined, counts, q, unique(t, endpoint), old_heads


def check_link(record, expected, fields):
    require(all(str(record[key]) == str(expected[key]) for key in fields),
            "Evidence mixes scenes, bands, devices, seeds, endpoints or mechanisms")


def text_key(row):
    return (row["scene"], int(row["seed"]), int(row["factor"]), row["variant"], row["band"])


def intervention_rows(archive, q, costs, old_heads, cost_digest, manifest_sha):
    receipt = json.loads(archive["receipt.json"])
    require(receipt["schema"] == "wp07_wp12_frozen_selector_v1" and receipt["verified_case_views"] == 228
            and receipt["verified_forwards"] == receipt["expected_forwards"] == 2088
            and receipt["verified_coverage"] == {"all_development_blocks":72,"representative_negative":156}
            and receipt["original_cost_receipt_sha256"] == cost_digest
            and receipt["original_accuracy_manifest_sha256"] == manifest_sha and
            receipt["optimizer_updates"] == receipt["raw_gt_reads"] == receipt["query_reads"] == 0,
            "Frozen intervention receipt has different source or update scope")
    references = unique(read_csv(archive["original-cost-reference.csv"]), text_key)
    require(set(references) == set(q), "Frozen intervention cost reference omits an endpoint")
    for key, row in references.items():
        check_link(row, q[key], ("checkpoint","state","device","step"))
        require(row["original_cost_receipt"] == cost_digest and row["original_boundary"] == "fixed_host_view"
                and float(row["original_p50_ms"]) == costs[key]["p50_ms"]
                and float(row["original_p95_ms"]) == costs[key]["p95_ms"],
                "Intervention cannot inherit a counterfactual cost")
    original = unique(read_csv(archive["head-pairs.csv"]),
                      lambda r: (*text_key(r),r["head"],r["condition"]))
    output = []
    block_scope = {}
    decisions = 0
    for key, old in q.items():
        scope = "all_development_blocks" if old["variant"] in SENSITIVE else "representative_negative"
        original_mode = "fixed" if old["variant"] == "constant_joint" else "missing"
        for head in HEADS:
            variants = {mode:original[(*key,head,mode)] for mode in CONDITIONS}
            cleaned = lambda r:{k:v for k,v in r.items() if k != "condition"}
            require(cleaned(variants["fixed"]) == cleaned(variants["same_descriptor_permuted"]) and
                    (scope != "representative_negative" or cleaned(variants["fixed"]) == cleaned(variants["missing"])),
                    "An identity intervention changed its matched negative control")
            for mode, row in variants.items():
                check_link(row, old, ("device","step"))
                require(row["scope"] == scope and row["original_condition"] == original_mode,
                        "A training-arm record cannot substitute for a frozen intervention")
                if mode == original_mode and scope == "all_development_blocks":
                    audited = old_heads[(*key,head)]
                    require(int(row["n"]) == int(audited["n"]) and int(row["correct"]) == int(audited["correct"])
                            and math.isclose(float(row["nll"]), float(audited["nll"]), rel_tol=1e-12),
                            "Frozen original head does not reproduce its accuracy")
                integer = ("seed","factor","step","blocks","n","correct","original_correct","changed_points")
                floating = ("oa","oa_delta_pp","nll","nll_delta","max_probability_delta")
                parsed = dict(row, **{k:int(row[k]) for k in integer}, **{k:float(row[k]) for k in floating})
                output.append(parsed)
                if head == "fused" and mode != "same_descriptor_permuted" and mode != original_mode and scope == "all_development_blocks":
                    decisions += parsed["changed_points"]
                if head == "fused" and mode == original_mode:
                    block_scope[key] = parsed["blocks"]
    require(len(output) == len(original) == 2052 and decisions == 56, "Frozen intervention decision totals differ")
    validate_intervention_classes(archive["class-pairs.csv"], output)
    return output, group_head_pairs(output), block_scope


def validate_intervention_classes(data, heads):
    key = lambda row: (*text_key(row), row["head"], row["condition"])
    expected = unique(heads, key)
    classes = unique(read_csv(data), lambda row: (*key(row), int(row["class_id"])))
    require(len(classes) == 31806, "Intervention class panels are incomplete")
    totals = Counter()
    for token, row in classes.items():
        head = expected[token[:-1]]
        class_id = token[-1]
        check_link(row, head, ("device","step","scope","original_condition","capture_sha256"))
        n, correct, old = (int(row[field]) for field in ("denominator","correct","original_correct"))
        require(1 <= class_id <= (9 if row["scene"] == "xuzhou" else 22) and
                0 <= correct <= n <= 5 and 0 <= old <= n and correct-old == int(row["delta_correct"]),
                "Intervention class integers disagree with their released support")
        for field, value in (("n",n),("correct",correct),("original_correct",old)):
            totals[token[:-1],field] += value
    require(all(totals[token,field] == head[field] for token,head in expected.items()
                for field in ("n","correct","original_correct")), "Class and head intervention totals differ")


def geometry_rows(archive, q, block_scope):
    raw = json.loads(archive["radius-evidence.json"])
    summary = raw["summary"]
    require(sha256(archive["oracle.log"]).hexdigest() == summary["oracle_log_sha256"] and summary["scope"] == "released_devval"
            and summary["verified_original_views"] == 540 and summary["verified_original_size_views"] == 30
            and summary["optimizer_updates"] == summary["query_reads"] == summary["raw_gt_reads"] == 0,
            "Unaudited geometry or oracle archive")
    observed = Counter()
    positives = Counter()
    unique(raw["views"], lambda r: (*endpoint(r), r["ordinal"]))
    for row in raw["views"]:
        key = endpoint(row)
        check_link(row, q[key], ("state","checkpoint","step"))
        require(row["physical_lane"].replace(" ", "") == q[key]["device"].replace("LXC ", "").replace(" ", ""),
                "Graph observation came from another physical lane")
        if row["kind"] == "original_two_radius":
            require(row["variant"] in SENSITIVE and row["factor"] in (2,4) and
                    row["extra_positive_edges"] == row["extra_pixel_pairs"] == 0 and
                    all(row[k] for k in ("adjacency_exact","stage1_exact","stage2_exact","broadcast_exact")),
                    "A graph equivalence record did not reproduce the production path")
            observed[key] += 1
        else:
            require(row["kind"] == "positive_radius_swap" and row["variant"] == "off" and row["factor"] == 1
                    and row["seed"] == 64 and row["extra_positive_edges"] > 0 and row["extra_pixel_pairs"] == 0
                    and not row["broadcast_exact"], "Positive radius comparator scope differs")
            positives[row["scene"],row["band"]] += 1
    require(observed == {key:block_scope[key] for key in q if q[key]["variant"] in SENSITIVE}
            and positives == {(scene,band):count for scene,count in (("xuzhou",5),("whu-honghu",10)) for band in VIEWS},
            "Geometry does not cover the same original role, cases and views")
    return summary


def radius_rows(archive):
    audited = json.loads(archive["case-audit.json"])
    cases = unique(audited["cases"], lambda row: row["case"])
    launch = audited["launch"]
    require(audited["schema"] == "wp07_scale16_radius_real_development_v1" and audited["optimizer_updates"] == 372
            and audited["query_reads"] == audited["raw_gt_reads"] == audited["completed_resume_updates"] == 0
            and launch["scientific_plan_sha256"] == RADIUS_DRAFT and launch["scientific_diff"] == []
            and launch["current"]["engineering"] == RADIUS_PRODUCER and launch["device"] == "LXC GPU0"
            and launch["launch_free_bytes"] >= 56_000_000, "Unrelated scale-16 training contract")
    require(set(cases) == {f"xuzhou/{seed}/1/radius{radius}" for seed in SEEDS for radius in (1,2)},
            "Fixed-radius experiment must contain two matched models per seed")
    published = unique(read_csv(archive["heads.csv"]), lambda r:(int(r["seed"]),r["arm"],r["band"],r["head"]))
    prior = unique(read_csv(archive["classes.csv"]),
                   lambda r:(int(r["seed"]),r["arm"],r["band"],r["head"],int(r["class_id"])))
    heads, classes = [], []
    for seed in SEEDS:
        a,b = (cases[f"xuzhou/{seed}/1/radius{radius}"] for radius in (1,2))
        check_link(a,b,("source_state","initial_state","parameters"))
        for radius, case in ((1,a),(2,b)):
            require(case["optimizer_updates"] == case["selected_step"] == 62 and case["completed_resume_updates"] == 0
                    and case["validation_events"] == [0,31,62] and case["released_train_exposures"] == [10]*9
                    and [(s["phase"],s["updates"]) for s in case["phase_data"]] == [("prefix",31),("resume",31),("completed",0)]
                    and set(case["head_metrics"]) == set(HEADS), "Restored fixed-radius scientific state differs")
            arm = f"radius{radius}"
            for head, bands in case["head_metrics"].items():
                require(set(bands) == set(VIEWS), "Scale-16 evidence omitted a band")
                for band, score in bands.items():
                    key = (seed,arm,band,head)
                    row = published[key]
                    matrix = score["confusion_matrix"]
                    diagonals = [values[i] for i,values in enumerate(matrix)]
                    require(len(matrix) == 9 and all(len(values) == 9 and sum(values) == 5 for values in matrix)
                            and sum(diagonals) == int(row["correct"]) and int(row["selected_step"]) == case["selected_step"]
                            and all(float(row[metric]) == score[metric] for metric in ("oa","aa","nll")),
                            "Fixed-radius scores disagree with the selected confusion")
                    common = dict(scene="xuzhou", seed=seed, factor=1, graph_scale=16, arm=arm, band=band,
                                  step=62, head=head, device="LXC GPU0", role="devval", evidence="separately_trained")
                    heads.append(dict(**common,n=45,correct=sum(diagonals),oa=score["oa"],aa=score["aa"],nll=score["nll"]))
                    for class_id, correct in enumerate(diagonals,1):
                        require(int(prior[(*key,class_id)]["correct"]) == correct, "Fixed-radius class integer differs")
                        classes.append(dict(**common,class_id=class_id,n=5,correct=correct))
    require(len(heads) == len(published) == 36 and len(classes) == len(prior) == 324, "Incomplete fixed-radius score evidence")
    head_pairs = read_csv(archive["paired-heads.csv"])
    class_pairs = read_csv(archive["paired-classes.csv"])
    validate_radius_pairs(heads, classes, head_pairs, class_pairs)
    return heads, classes, head_pairs, class_pairs


def validate_radius_pairs(heads, classes, head_pairs, class_pairs):
    axes = ("seed","band","head")
    token = lambda r:(int(r["seed"]),r["band"],r["head"])
    head_index = unique(heads, lambda r:(*token(r),r["arm"]))
    class_index = unique(classes, lambda r:(*token(r),r["arm"],r["class_id"]))
    require(len(unique(head_pairs,token)) == 18 and len(unique(class_pairs,lambda r:(*token(r),r["class_id"]))) == 162,
            "Scale-16 paired roster differs")
    for row in head_pairs:
        key = token(row)
        a,b = (head_index[(*key,f"radius{arm}")] for arm in (1,2))
        check_link(a,b,(*axes,"scene","graph_scale","device","role"))
        require(int(row["r1_correct"]) == a["correct"] and int(row["r2_correct"]) == b["correct"]
                and math.isclose(float(row["delta_nll"]),b["nll"]-a["nll"],abs_tol=1e-12)
                and all(math.isclose(float(row[f"delta_{metric}_pp"]),100*(b[metric]-a[metric]),abs_tol=1e-12)
                        for metric in ("oa","aa")), "Radius head delta differs from its matched pair")
    for row in class_pairs:
        key, class_id = token(row), int(row["class_id"])
        before, after = (class_index[(*key,f"radius{arm}",class_id)]["correct"] for arm in (1,2))
        require(int(row["r1_correct"]) == before and int(row["r2_correct"]) == after
                and int(row["delta_recall_pp"]) == 20*(after-before), "Radius class delta differs from its released counts")


def publish(root, manifest_sha, sources, out, producer):
    _, blobs = files(root, root / "source-manifest.json", manifest_sha)
    quality, _ = wp07_quality(blobs)
    inputs = {key:archive_bytes(path, digest, key) for key,(path,digest) in sources.items()}
    historical, historical_classes = historic_native(blobs)
    combined, counts, q, cost_index, old_heads = cost_rows(quality, blobs, inputs["cost"], manifest_sha)
    condition, groups, view_blocks = intervention_rows(inputs["conditions"], q, cost_index, old_heads,
        sha256(inputs["cost"]["receipt.json"]).hexdigest(), manifest_sha)
    geometry = geometry_rows(inputs["geometry"], q, view_blocks)
    heads, classes, head_pairs, class_pairs = radius_rows(inputs["radius"])
    fused = [row for row in head_pairs if row["head"] == "fused"]
    require(len(fused) == 6 and all(row["r1_correct"] == row["r2_correct"] for row in fused)
            and all(row["r1_correct"] == row["r2_correct"] for row in class_pairs if row["head"] == "fused")
            and all(row["loss"] == "False" for row in class_pairs if row["focus_class"] == "True"),
            "Published radius conclusion differs from its preserved observed counts")
    out.mkdir()
    outputs = {
        "scale100-precision-cost.csv":combined, "scale100-classes.csv":counts,
        "scale100-condition-heads.csv":condition, "scale100-condition-summary.csv":groups,
        "scale16-precision.csv":heads, "scale16-classes.csv":classes,
        "scale16-paired-heads.csv":head_pairs, "scale16-paired-classes.csv":class_pairs,
        "historical-paviau-precision-cost.csv":historical, "historical-paviau-classes.csv":historical_classes,
    }
    for name, rows in outputs.items():
        table(out/name, rows, list(rows[0]))
    for name in ("costs.csv", "mode-costs.csv", "paired-classes.csv"):
        (out / ("scale100-cost-" + name)).write_bytes(inputs["cost"][name])
    for name in ("class-pairs.csv", "scale-contributions.csv", "historical-training-arm-reference.csv"):
        (out / ("scale100-condition-" + name)).write_bytes(inputs["conditions"][name])
    (out / "scale100-radius-equivalence.json").write_text(json.dumps(geometry, sort_keys=True, indent=2)+"\n")
    (out / "scale100-radius-by-view.json").write_bytes(inputs["geometry"]["radius-evidence.json"])
    result = dict(schema="wp12_wp07_reviewed_archives_v1", baseline=BASELINE, producer=producer,
                  sources={"accuracy":manifest_sha, **{key:entry[1] for key,entry in sources.items()}},
                  original_cases=len(q)//2, same_endpoint_cost_views=len(cost_index),
                  original_equivalent_graph_views=geometry["verified_original_views"],
                  original_size_positive_graph_views=geometry["verified_original_size_views"],
                  conditioned_views=len(condition)//9, radius_scale16_cases=len(heads)//6,
                  historical_paviau_same_endpoint_cost_views=len(historical)//3,
                  current_replayed_forwards=0,current_optimizer_updates=0,current_timing_samples=0,current_query_reads=0,
                  files={path.name:sha256(path.read_bytes()).hexdigest() for path in sorted(out.iterdir())})
    (out / "receipt.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wp07-end-to-end-review", action="store_true", required=True)
    parser.add_argument("--accuracy-inputs", type=Path, required=True)
    parser.add_argument("--accuracy-manifest-sha256", required=True)
    for key in ARCHIVE_FILES:
        parser.add_argument("--" + key + "-archive", required=True, nargs=2, metavar=("ARCHIVE","SHA256"))
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == args.expected_commit, "Unexpected WP12 checkout")
    root, out = args.accuracy_inputs.resolve(strict=True), external_directory(args.out)
    src = {key:(Path(path).resolve(strict=True), expected) for key in ARCHIVE_FILES
           for path, expected in [getattr(args,key+"_archive")]}
    require(not out.exists() and all(out != source and out not in source.parents and source not in out.parents
                                    for source in (root, *(value[0] for value in src.values()))),
            "A fresh output separate from the approved source archives is required")
    result = publish(root, args.accuracy_manifest_sha256, src, out, code["commit"])
    print(json.dumps(result, sort_keys=True))
    return result
