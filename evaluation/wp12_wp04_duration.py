"""Recount the accepted Xuzhou development-duration endpoints."""

import math


NAME = "wp04-duration.json"
PIN = "f1bdcd2953ef4908a685f7b3907feedb46c1754a9e2f005ba46eb460ae34c58b"
SOURCE = "6d0f2eed6457586f24b0bedbb57bd0f320253068"
SOURCE_RECEIPTS = {
    "historic_trajectory": "9b87cceaee2a3be20c78957259d953f065b386ff7bac5d42dcf9f65b00223ff9",
    "independent_24": "d0792761ca7d3fbb61b9249ba4592c7d97875cfd39cf622f35781f7c3aed8dea",
    "registered_24": "e7f579a67f22cf5002eb2a93dab6603f5c64e7127619f16a15817adbdba06c4d",
}
SEED_GPU = {64: 0, 512: 7, 2048: 5}
HEADS = ("fused", "graph", "cnn")
ARMS = ("local", "g2c")
LABELS = tuple(range(1, 10))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_pin(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def recounted_focal(label, local, g2c, moves):
    gained = sum(n for a, b, n in moves if b == label)
    lost = sum(n for a, b, n in moves if a == label)
    require(all(a in LABELS and b in LABELS and a != b and type(n) is int and 0 < n <= 5
                for a, b, n in moves) and sum(n for _, _, n in moves) <= 5
            and local[label - 1] - lost == g2c[label - 1] - gained >= 0,
            "WP04 same-point focal changes disagree with class counts")
    return dict(class_id=label, denominator=5, local_correct=local[label - 1], g2c_correct=g2c[label - 1],
                delta_pp=20 * (gained - lost), gained=gained, lost=lost, changed_predictions=moves)


def recount(receipt, count_metrics):
    require(receipt["schema"] == "wp04_xuzhou_duration_deidentified_v1"
            and receipt["source_commit"] == SOURCE and receipt["source_receipts"] == SOURCE_RECEIPTS
            and receipt["scene"] == "xuzhou" and receipt["role"] == "released_development_validation"
            and (receipt["unique_points"], receipt["points_per_class"], receipt["split_repetitions"]) == (45, 5, 1)
            and receipt["independent_confirmation"] is receipt["query_access"] is False
            and receipt["budgets"] == [12, 24] and receipt["new_updates"] == 144
            and receipt["failed_attempt_updates"] == [0, 0],
            "WP04 duration identity, role or budget differs")
    seed_rows = receipt["rows"]
    require([r["seed"] for r in seed_rows] == list(SEED_GPU), "WP04 duration seed roster differs")
    expected = {f"{s}-{a}" for s in SEED_GPU for a in ("G2C", "local-G2C")}
    archives = receipt["archive_readback"]
    require(len(archives) == 6 and {a["case"] for a in archives} == expected
            and all(sha256_pin(a["sha256"]) and type(a["bytes"]) is int and a["bytes"] > 0
                    and type(a["restored_files"]) is int and a["restored_files"] > 0 for a in archives)
            and sum(a["bytes"] for a in archives) == receipt["archive_bytes"] == 112_172_672
            and receipt["prior_floor_bytes"] == 86_000_000, "WP04 duration archive readback differs")
    rows, focal, fused = [], [], {12: [], 24: []}
    for item in seed_rows:
        seed = item["seed"]
        require(item["new_gpu_index"] == SEED_GPU[seed] and sha256_pin(item["new_gpu_token"])
                and item["new_updates"] == [24, 24] and item["new_recovery"] == [[12, 12, 0]] * 2
                and len(item["old_pins"]) == 2 and all(sha256_pin(p) for p in item["old_pins"]),
                "WP04 device ownership or recovery receipt differs")
        for budget, version in ((12, "old"), (24, "new")):
            require(item[f"{version}_selected"] == [budget, budget]
                    and set(item[f"{version}_heads"]) == set(HEADS), "WP04 endpoints or heads differ")
            for head in HEADS:
                values = item[f"{version}_heads"][head]
                require(set(values) == set(ARMS), "WP04 duration arm roster differs")
                for arm in ARMS:
                    nll = values[arm]["nll"]
                    require(math.isfinite(nll) and nll >= 0, "Invalid WP04 duration NLL")
                    metrics = count_metrics(LABELS, [(5, k) for k in values[arm]["correct"]])
                    rows.append(dict(seed=seed, budget=budget, actual_updates=budget, arm=arm, head=head,
                                    selected_step=budget, terminal_step=budget, metrics=dict(metrics, nll=nll)))
                if head != "fused":
                    continue
                local, g2c = (values[a]["correct"] for a in ARMS)
                fused[budget].append(sum(g2c) - sum(local))
                for label in (5, 6):
                    if budget == 12:
                        moves = [[a, b, n] for cls, a, b, n in item["old_focal_moves"] if cls == label]
                        archived = None
                    else:
                        archived = item["new_focal"][str(label)]
                        moves = [[*map(int, k.split("->")), n] for k, n in archived["local_to_g2c"].items()]
                    counted = recounted_focal(label, local, g2c, moves)
                    if archived is not None:
                        require(all(archived[k] == counted[k] for k in ("local_correct", "g2c_correct", "gained", "lost", "delta_pp"))
                                and all(sum(archived[k].values()) == 5 - counted[f"{side}_correct"]
                                        for k, side in (("local_errors", "local"), ("g2c_errors", "g2c"))),
                                "WP04 focal errors or recorded deltas differ")
                        counted.update(local_errors=archived["local_errors"], g2c_errors=archived["g2c_errors"])
                    focal.append(dict(seed=seed, budget=budget, **counted))
    details = dict(source_commit=SOURCE, input_receipts={NAME: PIN, **SOURCE_RECEIPTS},
                   role=receipt["role"], unique_validation_points=45, points_per_class=5,
                   split_repetitions=1, budgets=[12, 24], endpoint_rule="first_minimum_fused_nll",
                   comparison_scope="within_budget_same_point_development_only",
                   across_budget_scope="short_run_persistence_on_same_points",
                   independent_confirmation=None, verified_24_updates=144, failed_attempt_updates=[0, 0],
                   queue=dict(status="completed", completed_cases=6, committed_updates=144, eligible_cases=[],
                              failed_zero_update_attempts=2),
                   new_index_updates=0, fused_correct_difference=fused,
                   fused_improved_seeds={budget: sum(n > 0 for n in values) for budget, values in fused.items()},
                   focal=focal, archive_readback=archives,
                   archive_bytes=receipt["archive_bytes"], prior_floor_bytes=receipt["prior_floor_bytes"],
                   devices=[dict(seed=r["seed"], gpu_index=r["new_gpu_index"], uuid_sha256=r["new_gpu_token"],
                                 recovery=r["new_recovery"]) for r in seed_rows])
    return rows, details
