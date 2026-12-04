"""Recount support-by-band directions from the accepted development summaries."""
import argparse
from collections import Counter
import json
from pathlib import Path

from research_runtime import code_snapshot, hash_file, require_frozen_code


PINS = {
    "budget512": ("wp03-support-budget-20261123", "9082249e13d18baa4bc0402ed62388d646d2bb049b2cf421fdedede495b55525"),
    "budget2048": ("wp03-support-budget-replication-20261123", "1eff5c7a7e9af3ffdfcf7ff744afa43b07d293e2618f13f17935d7513338de05"),
    "budget10": ("wp03-support-sensitivity-20261123", "b85f438027d7b131bb93813cbe2e2baf224526bd2e5d89b2d9343846e44a5e18"),
    "plan512": ("wp03-support-budget-20261123/plan.json", "8473c80da474b2ce6e790df92f53b0112178d231908f2175e143b0bb9404f07a"),
    "plan2048": ("wp03-support-budget-replication-20261123/plan.json", "411ca00a138ecb8aa4ae0d5e60ac6a7b8c57d4d1da2e044161fb20f2ea37592e"),
    "readiness": ("wp02-wp05-wp06-real-readiness-20261120-qa/evidence/wp12-real-readiness.json", "cc37616ef9a2d3afdac4405560c27a497e368edd3a8f84ef6e930f82453d155e"),
    "long": ("wp05-p4-gpu0-supplement-20261124/combined-audit/short-science.json", "b0e75c402dba2dfc10b97e59a020feb76852e491c602cbea6c1bc74c2874133f"),
}
FOCUS = {"xuzhou": (5, 6), "whu-honghu": (15, 21)}
HEADS = ("fused", "graph", "cnn")
SEEDS = ("64", "512", "2048")


def require(value, error):
    if not value:
        raise ValueError(error)


def counts(before, after):
    n = before["n"]
    require(type(n) is int and n > 0 and n == after["n"]
            and all(type(x["correct"]) is int and 0 <= x["correct"] <= n for x in (before, after)),
            "Invalid paired class denominator")
    return dict(n=n, before=before["correct"], after=after["correct"], delta=after["correct"]-before["correct"])


def matched_ridge(source):
    result = {}
    for case in source.values():
        scene = case["scene"]
        r = case["results"]
        views = r["views"]
        require(case["protocol"]["width"] == 64 and len(r["point_order"]) == 64,
                "Unmatched frozen ridge protocol")
        rows = []
        # Distinct support identities, rather than logical draw aliases, are the units.
        seen = set()
        for name, selection in [*r["draws"].items(), ("all", "all")]:
            support = r["selections"][selection]
            k = name.split("-")[0] if name != "all" else "all"
            identity = (k, support["support_sha256"])
            if identity in seen:
                continue
            if k == "all" and support["support_sha256"] in {key[1] for key in seen}:
                continue
            seen.add(identity)
            for layer in HEADS:
                for c in FOCUS[scene]:
                    left, right = (views[v]["matched"][selection][layer]["focus"][str(c)]
                                   for v in ("matched_dispersed", "central_gap"))
                    row = counts(left, right)
                    require(row["n"] == 5, "Expected original historical V5")
                    rows.append(dict(draw=name, selection=selection, k=k, layer=layer, category=c, **row))
        result[scene] = dict(stage=case["stage"], match="central_gap_minus_matched_dispersed",
                             endpoint_model_state=case["state"], rows=rows,
                             unique_support_sets=dict(Counter(k for k, _ in seen)), support_fit="ridge_only")
    return result


def honghu_short(source):
    rows, cursors = [], Counter()
    for case, r in sorted(source.items()):
        require(r["model_seed"] == 64 and r["role"] == "historical_selection_devval"
                and len(set(r["supports"])) == 2 and len(r["validation"]) == 64 and
                r["matched_checkpoint_cursor"] == (r["steps"][0] == r["steps"][1]),
                "Foreign short-run pairing")
        cursors["/".join(map(str, r["steps"]))] += 1
        for view, details in r["views"].items():
            for head, classes in details.items():
                for c, scores in classes.items():
                    pairs = [scores[f"seed_{s}"] for s in (512, 2048)]
                    n = scores["n"]
                    effects = [counts(dict(n=n, correct=a), dict(n=n, correct=b)) for a, b in pairs]
                    require(n == 5, "Short-run class denominators changed")
                    rows.append(dict(case=case, view=view, head=head, category=int(c), steps=r["steps"],
                                     fixed_cursor=r["matched_checkpoint_cursor"], support512=effects[0],
                                     support2048=effects[1], interaction=effects[1]["delta"]-effects[0]["delta"]))
    require(len(source) == 20 and len(rows) == 600, "Incomplete historical support pairing")
    return dict(model_seed=64, cursor_groups=dict(cursors), nonzero_effects=sum(
        any(row[k]["delta"] != 0 for k in ("support512", "support2048")) for row in rows), rows=rows)


def budget(plan, summary, support):
    require(plan["support_seed"] == support and plan["steps"] == [1, 31, 61, 91, 121]
            and summary["raw_gt_access"] is summary["query_access"] is False,
            "Foreign training budget")
    result = {}
    for scene, cats in FOCUS.items():
        records = summary["scenes"][scene]
        require(set(records["rows"]) == set(SEEDS), "Missing model seed")
        rows = []
        for model, data in records["rows"].items():
            for head in HEADS:
                for c in cats:
                    arms = {}
                    for k, arm in data["arms"].items():
                        cm = arm["scores"][head]["confusion"]
                        n = sum(cm[c-1])
                        require(n == 5, "Wrong V5 denominator")
                        arms[k] = dict(n=n, correct=cm[c-1][c-1], selected_step=arm["selected"])
                    rows.append(dict(model_seed=int(model), head=head, category=c, arms=arms))
        result[scene] = dict(development_digest=plan["scenes"][scene]["development_indices_sha256"],
                             support_budget_rows=rows, endpoint="historical_full_band_selected")
    return result


def review(inputs):
    data = {}
    for name, (relative, expected) in PINS.items():
        path = inputs / relative
        if path.is_dir():
            path /= "summary.json"
        require(path.resolve(strict=True).is_relative_to(inputs) and hash_file(path) == expected,
                f"Archive identity changed for {name}")
        data[name] = json.loads(path.read_bytes())
    legacy = {str(s): budget(data[f"plan{s}"], data[f"budget{s}"], s) for s in (512, 2048)}
    require(all(legacy["512"][s]["development_digest"] != legacy["2048"][s]["development_digest"] for s in FOCUS),
            "Development partition changed from the accepted archive")
    k10 = data["budget10"]["scenes"]
    require(all(k10[s]["common_development_count"] == 0 for s in FOCUS), "Unexpected shared development pixels")
    require(all(row["shared_development"] == 0 for scene in FOCUS for row in k10[scene]["overlaps"].values()),
            "Unexpected pairwise shared development pixels")
    old = data["readiness"]
    require(old["query_accessed"] is old["raw_gt_loaded"] is False and old["optimizer_updates"] == 0,
            "Development receipt includes unauthorized roles")
    long = data["long"]
    require(len(long["cases"]) == 20 and long["query_accessed"] is long["raw_gt_loaded"] is False
            and all(key == row["case"] and key.startswith("s2048-") and "-m512-" in key
                    for key, row in long["cases"].items()), "Unmatched 60-step roster")
    exposure = {key: {k: row["exposure"][k] for k in ("support_label_count", "unique_support_at_end",
                                                      "first_all_support_step", "class21_counts_at_events")}
                for key, row in long["cases"].items()}
    return dict(pins={key: value[1] for key,value in PINS.items()}, legacy_budget=legacy,
                k10_three_support_common_points={s:k10[s]["common_development_count"] for s in FOCUS},
                honghu_short=honghu_short(old["honghu"]["short_support_pairs"]),
                matched_ridge=matched_ridge(old["equal_capacity"]),
                honghu60=dict(cases=len(long["cases"]), support_seed=2048, model_seed=512,
                              selected_steps=dict(Counter(row["selected_step"] for row in long["cases"].values())),
                              actual_exposure=exposure),
                model_forwards=0, optimizer_updates=0, query_reads=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    code = code_snapshot()
    require_frozen_code(code)
    require(code["commit"] == args.expected_commit, "Unexpected source commit")
    print(json.dumps(review(args.runs.resolve(strict=True)), sort_keys=True))


if __name__ == "__main__":
    main()
