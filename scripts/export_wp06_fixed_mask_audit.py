"""Export de-identified development tables and paired summaries from WP06 fixed-mask audits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

NORMS = ("retained", "fixed_row_mass")
ARMS = ("full", "important", "low_weight", "random_67242", "random_67243")
HEADS = ("fused", "graph", "cnn")


def checked(value, message):
    if not value:
        raise ValueError(message)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _metrics_from_confusion(matrix):
    classes = len(matrix)
    support = [sum(row) for row in matrix]
    correct = [row[i] for i, row in enumerate(matrix)]
    total = sum(support)
    pred = [sum(matrix[r][c] for r in range(classes)) for c in range(classes)]
    oa = sum(correct) / total if total else None
    recalls = [c / s if s else None for c, s in zip(correct, support, strict=True)]
    valid_recalls = [r for r in recalls if r is not None]
    aa = sum(valid_recalls) / len(valid_recalls) if valid_recalls else None
    expected = sum(s * p for s, p in zip(support, pred, strict=True)) / (total ** 2) if total else 0.0
    kappa = (oa - expected) / (1.0 - expected) if (total and expected < 1.0) else None
    f1s = [2.0 * c / (s + p) if (s + p) else 0.0 for c, s, p in zip(correct, support, pred, strict=True)]
    macro_f1 = sum(f1s) / classes if classes else None
    return dict(total=total, correct=sum(correct), support=support, counts=correct,
                recalls=recalls, oa=oa, aa=aa, kappa=kappa, macro_f1=macro_f1)


def extract_group(directory, expected_sha=None, *, expected_producer=None):
    directory = Path(directory)
    audit_path = directory / "independent.json"
    actual_sha = sha256_file(audit_path)
    if expected_sha is not None:
        checked(actual_sha == expected_sha, f"Independent audit digest differs for {directory}")
    audit = json.loads(audit_path.read_bytes())
    group = audit["group"]
    scene, seed_text = group.split("/")
    seed = int(seed_text)
    checked(audit["engineering"] is False and audit["query"] is False,
            f"Expected non-engineering, zero-query WP06 audit: {group}")
    if expected_producer is not None:
        checked(audit["producer"] == expected_producer, f"Unexpected producer for {group}")
    checked(set(audit["results"]) == set(NORMS), f"Normalization inventory differs for {group}")

    totals_rows = []
    class_rows = []
    storage_rows = []
    delta_rows = []
    direct_support_ref = None

    for norm in NORMS:
        arms = audit["results"][norm]
        checked(set(arms) == set(ARMS), f"Arm inventory differs for {group}/{norm}")
        arm_endpoints = {}
        for arm in ARMS:
            row = arms[arm]
            place = directory / norm / arm
            done = json.loads((place / "completed.json").read_bytes())
            checked(done["updates"] == 0 and row["reentry"] == 0, f"Non-zero reentry updates for {group}/{norm}/{arm}")
            if "lineage" in row:
                checked(done["checkpoint"] == row["lineage"][-1], f"Final lineage mismatch for {group}/{norm}/{arm}")
                for pin in row["lineage"]:
                    checked(sha256_file(pin["path"]) == pin["sha256"], f"Lineage file changed: {pin['path']}")
            size = row.get("storage_breakdown", dict(index_bytes=row["checkpoint_bytes"], object_bytes=0, unique_objects=0))
            checked(row["checkpoint_bytes"] == size["index_bytes"] + size["object_bytes"],
                    f"Committed storage mismatch for {group}/{norm}/{arm}")
            storage_rows.append(dict(
                scene=scene, seed=seed, group=group, normalization=norm, arm=arm,
                updates=row["updates"], reentry_updates=row["reentry"],
                commits=len(row.get("lineage", [])), committed_bytes=row["checkpoint_bytes"],
                index_bytes=size["index_bytes"], object_bytes=size["object_bytes"],
                unique_objects=size["unique_objects"], a2_trace_sha256=row["a2_trace_sha256"],
            ))
            arm_endpoints[arm] = {}
            for mode in ("selected", "last", "diagnostic_all", "diagnostic_direct"):
                arm_endpoints[arm][mode] = {}
                for head in HEADS:
                    if mode in ("selected", "last"):
                        ep = row["endpoints"][mode]
                        step = ep["step"]
                        entry = ep["heads"][head]
                        m = _metrics_from_confusion(entry["confusion"])
                        checked(m["counts"] == entry["counts"] and m["correct"] == entry["correct"]
                                and m["total"] == entry["n"], f"Confusion mismatch for {group}/{norm}/{arm}/{mode}/{head}")
                        totals_rows.append(dict(
                            scene=scene, seed=seed, group=group, normalization=norm, arm=arm,
                            mode=mode, head=head, step=step, correct=m["correct"], n=m["total"],
                            oa=m["oa"], aa=m["aa"], kappa=m["kappa"], macro_f1=m["macro_f1"],
                            nll=entry["nll"], mean_margin=None,
                        ))
                        arm_endpoints[arm][mode][head] = m["oa"]
                        for cls_idx, (sup, cnt, rec) in enumerate(zip(m["support"], m["counts"], m["recalls"], strict=True), 1):
                            class_rows.append(dict(
                                scene=scene, seed=seed, group=group, normalization=norm, arm=arm,
                                mode=mode, head=head, step=step, class_id=cls_idx,
                                support=sup, correct=cnt, recall=rec, margin_sum=None,
                            ))
                    else:
                        part = mode.split("_", 1)[1]
                        entry = row["diagnostic_last"][head][part]
                        support = entry["support"]
                        correct = entry["correct"]
                        margins = entry["margin"]
                        if part == "direct":
                            if direct_support_ref is None:
                                direct_support_ref = list(support)
                            checked(list(support) == direct_support_ref,
                                    f"Direct support denominator differs for {group}/{norm}/{arm}/{head}")
                        total_n = sum(support)
                        total_c = sum(correct)
                        oa = total_c / total_n if total_n else None
                        valid_rec = [c / s for c, s in zip(correct, support, strict=True) if s > 0]
                        aa = sum(valid_rec) / len(valid_rec) if valid_rec else None
                        mean_margin = sum(margins) / total_n if total_n else None
                        totals_rows.append(dict(
                            scene=scene, seed=seed, group=group, normalization=norm, arm=arm,
                            mode=mode, head=head, step=row["updates"], correct=total_c, n=total_n,
                            oa=oa, aa=aa, kappa=None, macro_f1=None, nll=None, mean_margin=mean_margin,
                        ))
                        arm_endpoints[arm][mode][head] = oa
                        for cls_idx, (sup, cnt, msum) in enumerate(zip(support, correct, margins, strict=True), 1):
                            class_rows.append(dict(
                                scene=scene, seed=seed, group=group, normalization=norm, arm=arm,
                                mode=mode, head=head, step=row["updates"], class_id=cls_idx,
                                support=sup, correct=cnt, recall=(cnt / sup if sup else None), margin_sum=msum,
                            ))

        for mode in ("selected", "last", "diagnostic_all", "diagnostic_direct"):
            for head in HEADS:
                imp = arm_endpoints["important"][mode][head]
                full = arm_endpoints["full"][mode][head]
                low = arm_endpoints["low_weight"][mode][head]
                r1 = arm_endpoints["random_67242"][mode][head]
                r2 = arm_endpoints["random_67243"][mode][head]
                rand_mean = (r1 + r2) / 2.0 if (r1 is not None and r2 is not None) else None
                delta_rows.append(dict(
                    scene=scene, seed=seed, group=group, normalization=norm, mode=mode, head=head,
                    oa_full=full, oa_important=imp, oa_low_weight=low,
                    oa_random_67242=r1, oa_random_67243=r2, oa_random_mean=rand_mean,
                    delta_imp_minus_full=(imp - full if imp is not None and full is not None else None),
                    delta_imp_minus_low=(imp - low if imp is not None and low is not None else None),
                    delta_imp_minus_r1=(imp - r1 if imp is not None and r1 is not None else None),
                    delta_imp_minus_r2=(imp - r2 if imp is not None and r2 is not None else None),
                    delta_imp_minus_rand_mean=(imp - rand_mean if imp is not None and rand_mean is not None else None),
                ))

    meta = dict(
        scene=scene, seed=seed, group=group, audit_sha256=actual_sha,
        producer=audit["producer"], journal_format=audit.get("journal_format"),
        edge_budget=audit.get("edge_budget", 4), edge_disjoint=audit.get("edge_disjoint", False),
        updates_total=sum(r["updates"] for r in storage_rows),
        reentry_updates=0,
        committed_bytes=sum(r["committed_bytes"] for r in storage_rows),
        direct_support_by_class=direct_support_ref,
        audit_wall_seconds=audit["audit_wall_seconds"],
        query=False,
    )
    return meta, totals_rows, class_rows, storage_rows, delta_rows


def summarize_scene_deltas(delta_rows):
    """Aggregate 3-seed paired OA deltas (in percentage points) by (scene, normalization, mode, head)."""
    grouped = {}
    for row in delta_rows:
        key = (row["scene"], row["normalization"], row["mode"], row["head"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (scene, norm, mode, head), rows in sorted(grouped.items()):
        def agg(field, scale=100.0):
            vals = [r[field] * scale for r in rows if r[field] is not None]
            if not vals:
                return None, None
            mean = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return mean, sd

        full_m, full_sd = agg("oa_full")
        imp_m, imp_sd = agg("oa_important")
        low_m, low_sd = agg("oa_low_weight")
        rm_m, rm_sd = agg("oa_random_mean")
        d_full_m, d_full_sd = agg("delta_imp_minus_full")
        d_low_m, d_low_sd = agg("delta_imp_minus_low")
        d_rm_m, d_rm_sd = agg("delta_imp_minus_rand_mean")
        n_worse_than_rand = sum(1 for r in rows if r["delta_imp_minus_rand_mean"] is not None and r["delta_imp_minus_rand_mean"] < 0)
        n_worse_than_low = sum(1 for r in rows if r["delta_imp_minus_low"] is not None and r["delta_imp_minus_low"] < 0)
        n_worse_than_full = sum(1 for r in rows if r["delta_imp_minus_full"] is not None and r["delta_imp_minus_full"] < 0)
        summary.append(dict(
            scene=scene, normalization=norm, mode=mode, head=head, seeds=len(rows),
            oa_full_mean_pct=full_m, oa_full_sd_pct=full_sd,
            oa_important_mean_pct=imp_m, oa_important_sd_pct=imp_sd,
            oa_low_weight_mean_pct=low_m, oa_low_weight_sd_pct=low_sd,
            oa_random_mean_pct=rm_m, oa_random_sd_pct=rm_sd,
            delta_imp_minus_full_pp=d_full_m, delta_imp_minus_full_sd_pp=d_full_sd,
            delta_imp_minus_low_pp=d_low_m, delta_imp_minus_low_sd_pp=d_low_sd,
            delta_imp_minus_rand_pp=d_rm_m, delta_imp_minus_rand_sd_pp=d_rm_sd,
            seeds_imp_below_full=n_worse_than_full,
            seeds_imp_below_low=n_worse_than_low,
            seeds_imp_below_rand_mean=n_worse_than_rand,
            consistent_extra_loss_vs_controls=(
                n_worse_than_full == len(rows) and n_worse_than_low == len(rows) and n_worse_than_rand == len(rows)
            ),
        ))
    return summary


def export_campaign(group_dirs, out_dir, *, expected_producer=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas, totals, classes, storage, deltas = [], [], [], [], []
    for item in group_dirs:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            d, sha = item
        else:
            d, sha = item, None
        m, t, c, s, dl = extract_group(d, sha, expected_producer=expected_producer)
        metas.append(m)
        totals.extend(t)
        classes.extend(c)
        storage.extend(s)
        deltas.extend(dl)
    agg = summarize_scene_deltas(deltas)
    write_csv(out_dir / "wp06_totals.csv", totals)
    write_csv(out_dir / "wp06_classes.csv", classes)
    write_csv(out_dir / "wp06_storage.csv", storage)
    write_csv(out_dir / "wp06_paired_deltas.csv", deltas)
    write_csv(out_dir / "wp06_scene_summary.csv", agg)
    summary = dict(
        schema="wp06_fixed_mask_campaign_summary_v1",
        groups=metas,
        total_updates=sum(m["updates_total"] for m in metas),
        total_reentry_updates=0,
        total_committed_bytes=sum(m["committed_bytes"] for m in metas),
        scene_summary=agg,
        tables={p.name: sha256_file(p) for p in sorted(out_dir.glob("*.csv"))},
        query=False,
    )
    (out_dir / "wp06_campaign_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-dir", action="append", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-producer")
    args = parser.parse_args()
    summary = export_campaign(args.group_dir, args.out, expected_producer=args.expected_producer)
    print(json.dumps(dict(
        groups=[g["group"] for g in summary["groups"]],
        total_updates=summary["total_updates"],
        total_committed_bytes=summary["total_committed_bytes"],
        tables=summary["tables"],
    ), indent=2))


if __name__ == "__main__":
    main()
