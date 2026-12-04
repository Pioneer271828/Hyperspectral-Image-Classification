"""Export development-only tables from the authenticated WP06 independent audit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

NORMS = ("retained", "fixed_row_mass")
ARMS = ("full", "important", "low_weight", "random_67242", "random_67243")
HEADS = ("fused", "graph", "cnn")
CLOCK = (0, 16, 30, 46, 60, 76, 90, 106, 120, 136, 150)
PRODUCER = "84faa03ab413324b337d3fd1f525fbda451afde4"


def checked(value, message):
    if not value:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(directory, audit_sha, out):
    path = directory / "independent.json"
    checked(sha256(path) == audit_sha, "Independent audit digest differs")
    audit = json.loads(path.read_bytes())
    group = audit["group"]
    checked(group in {f"paviaU/{s}" for s in (64, 512, 2048)}
            and directory.name == group.replace("/", "-")
            and audit["producer"] == PRODUCER and audit["engineering"] is False
            and audit["query"] is False and audit["journal_format"] == "wp08_compact_checkpoint_v1",
            "Unexpected independent WP06 audit")
    checked(set(audit["results"]) == set(NORMS), "Normalization inventory differs")
    classes, totals, storage, deltas = [], [], [], []
    direct_support = None
    for norm, arms in audit["results"].items():
        checked(set(arms) == set(ARMS), "Arm inventory differs")
        for arm, row in arms.items():
            key = dict(group=group, normalization=norm, arm=arm)
            place = directory / norm / arm
            indices = [place / f"compact-{step:04}.json" for step in CLOCK]
            pins = [dict(path=str(p), sha256=sha256(p)) for p in indices]
            checked(pins == row["lineage"] and row["updates"] == 150 and row["reentry"] == 0,
                    "Commit or cursor mismatch")
            done = json.loads((place / "completed.json").read_bytes())
            checked(done["updates"] == 0 and done["checkpoint"] == pins[-1]
                    and done["cursor"] == 150, "Completed re-entry differs")
            size = row["storage_breakdown"]
            checked(row["checkpoint_bytes"] == size["index_bytes"] + size["object_bytes"],
                    "Committed storage mismatch")
            storage.append(dict(**key, commits=len(pins), updates=150, reentry_updates=0,
                                committed_bytes=row["checkpoint_bytes"], **size,
                                final_commit_sha256=pins[-1]["sha256"], a2_trace=row["a2_trace_sha256"]))
            for mode in ("selected", "last", "diagnostic_all", "diagnostic_direct"):
                for head in HEADS:
                    stats = dict(oa=None, aa=None, kappa=None, macro_f1=None, nll=None, probabilities_sha256=None)
                    if mode in ("selected", "last"):
                        endpoint = row["endpoints"][mode]
                        step = endpoint["step"]
                        entry = endpoint["heads"][head]
                        matrix = entry["confusion"]
                        support = [sum(r) for r in matrix]
                        correct = [r[i] for i, r in enumerate(matrix)]
                        checked(support == [5] * 9 and correct == entry["counts"]
                                and entry["correct"] == sum(correct) and entry["n"] == 45,
                                "Invalid three-head confusion")
                        pred = list(map(sum, zip(*matrix, strict=True)))
                        expected = sum(n * p for n, p in zip(support, pred, strict=True)) / 45**2
                        oa = sum(correct) / 45
                        stats.update(kappa=(oa - expected) / (1 - expected),
                                     macro_f1=sum(2 * c / (n + p) for c, n, p in
                                                  zip(correct, support, pred, strict=True)) / 9,
                                     nll=entry["nll"], probabilities_sha256=entry["probabilities"])
                        margins = [None] * 9
                    else:
                        step = 150
                        part = mode.split("_")[1]
                        entry = row["diagnostic_last"][head][part]
                        support, correct, margins = entry["support"], entry["correct"], entry["margin"]
                        checked(len(support) == 9 and all(0 <= c <= n <= 5 for c, n in
                                zip(correct, support, strict=True)), "Invalid diagnostic denominators")
                        if part == "direct":
                            if direct_support is None:
                                direct_support = support
                            checked(direct_support == support, "Unpaired directly touched validation points")
                        else:
                            checked(support == [5] * 9, "Unpaired diagnostic total")
                    scores = []
                    for i, (c, n, margin) in enumerate(zip(correct, support, margins, strict=True), 1):
                        recall = c / n if n else None
                        if n:
                            scores.append(recall)
                        classes.append(dict(**key, endpoint=mode, step=step, head=head, class_id=i,
                                            correct=c, support=n, recall=recall,
                                            mean_log_margin=margin / n if n and margin is not None else None))
                    stats.update(oa=sum(correct) / sum(support) if sum(support) else None,
                                 aa=sum(scores) / len(scores) if scores else None)
                    totals.append(dict(**key, endpoint=mode, step=step, head=head, correct=sum(correct),
                                       support=sum(support), **stats))
    for norm in NORMS:
        for mode in ("selected", "last", "diagnostic_all", "diagnostic_direct"):
            for head in HEADS:
                paired = {r["arm"]: r for r in totals if r["normalization"] == norm
                          and r["endpoint"] == mode and r["head"] == head}
                for control in ("low_weight", "random_67242", "random_67243"):
                    imp, ref = paired["important"], paired[control]
                    checked(imp["support"] == ref["support"], "Unpaired contrast")
                    deltas.append(dict(group=group, normalization=norm, endpoint=mode, head=head,
                                       control=control, support=imp["support"],
                                       important_correct=imp["correct"], control_correct=ref["correct"],
                                       difference_correct=imp["correct"] - ref["correct"],
                                       difference_pp=100 * (imp["oa"] - ref["oa"]) if imp["support"] else None))
    out.mkdir()
    for name, rows in (("classes", classes), ("endpoints", totals), ("contrasts", deltas), ("storage", storage)):
        write_csv(out / f"{name}.csv", rows)
    summary = dict(group=group, producer=PRODUCER, audit_sha256=audit_sha, updates=1500, arms=10,
                   commits=sum(r["commits"] for r in storage), completed_reentry_updates=0,
                   checkpoint_bytes=sum(r["committed_bytes"] for r in storage),
                   direct_support_by_class=direct_support, audit_seconds=audit["audit_wall_seconds"],
                   query=False, tables={p.name: sha256(p) for p in sorted(out.glob("*.csv"))})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("audit_sha")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extract(args.directory, args.audit_sha, args.out)
