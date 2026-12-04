"""Audit geometry, support identity and matched archived development metrics in one read-only run."""
import argparse
from collections import defaultdict
import csv
import io
from itertools import combinations
import json
import math
from pathlib import Path
import sys

from evaluation import development_comparison as check
from model.research_config import digest
from research_runtime import code_snapshot, hash_file, require_frozen_code
from scripts import review_wp05_support_band as previous
from transfer.container_runtime import training_container_kind
from transfer.development_bank import _gap
from transfer.development_blocks import sample_identity


BANKS = {
    "xuzhou": ("wp02-bank-xuzhou03.json", "8345449bd1a121672816bc23232587b20490e247f2885551b5c1e769fbe154c2"),
    "paviaU": ("wp02-paviau-bank-nov18.json", "54c87a5f5d4a84bc4d6e4055dbf8874f633874dce7a01d82d79a66488073c8a4"),
    "whu-honghu": ("wp02-bank-honghu03.json", "87c47c0eb04c3e93ec91b00c11ca0606266d41495a1550cd4167524842e52286"),
}
VARIANTS = {
    "xuzhou": ("p4-spatial-dev-curator01/xuzhou-", {
        (512, 1): "f09db6cf1028804ded5794ce884957e4a9e808c4d5552ef7c0e9ca6d66f6c5b1",
        (512, 5): "9268492d0fff44600e3f09ff423b5c01e6bb2347469bf1d78f3b58a34c9d2518",
        (2048, 1): "f522bd9d0780247f566dc131647f7e9b6d0cce50666d8903240875f6f54a3745",
        (2048, 5): "4827bc38fdff26b40c5f3b89e61981d6015d8fe7dce9272dfe5f5e1700559482",
    }),
    "paviaU": ("p4-spatial-role-curator01/paviaU-", {
        (512, 1): "ba5614f5bc16059855be0089e8fba0c6b7781cdeba97cf45e73797f05e23e9bf",
        (512, 5): "173686d110d46c73c43e84d3d412afce4bc3bbae08df40f8efc11d552274e2f0",
        (2048, 1): "91cc49ac8d311bf566e4412f66da2c72a86456c746ef69763f36f7578affb661",
        (2048, 5): "02f3f32755b2279ef7bd0be9a0c366f10fc7206e3e4ff7437fab4e861e3ca9a1",
    }),
    "whu-honghu": ("wp02-honghu-guarded-roles01/", {
        (512, 1): "74b9725b59f27ece165ada041a09fad9ec842221a4cecf94201c49934bf442d4",
        (512, 5): "262595da6af511c9c385f326d009e4827005d8215b946e597e8dce2a488ae6ac",
        (2048, 1): "b4e2700616054fffcb0d8ea43fcc538a71227a3e0eafdc3474dd831ad3d6df1b",
        (2048, 5): "c0ce157d9e69854940bd9f245bb82309346690fd9ad46bf57f487b606cbf033f",
    }),
}
HISTORY = "wp02-wp05-wp06-spatial-20261119"
HISTORY_SPEC = "354562ee401501d35804a6b309fc230f1354926b0e9ab5fae9625dd67b5df9d1"
HISTORY_RESULT = "7f5a17bd808109efb6d7ce1cfe1c65c54846291989003558a0db0f37f6e7adb7"
PAVIA_ROOT = "paper-a-external-pavia-20261127"
PAVIA_REVIEW = "cf23ce22f97f6c7bc789e3bac7cc4c62f7c7fd6e7cfd3c702ac244342c953eab"
PAVIA_PROBABILITIES = "91e261567694d2a04e856bef38c87e022d9f11d724ca8f2374605b10c56c5a27"
MODES = ("subblock", "parent", "parent_buffer")
WITNESS_DESIGNS = ((1, 5, 1), (5, 5, 1), (10, 5, 1), (1, 1, 2), (5, 5, 2))
SEEDS = (512, 2048)


def pinned(root, name, expected):
    where = (root / name).resolve(strict=True)
    check.require(where.is_relative_to(root) and where.suffix in (".json", ".csv")
                  and hash_file(where) == expected, f"Released input identity differs: {Path(name).name}")
    return where


def read(root, name, expected):
    return json.loads(pinned(root, name, expected).read_bytes())


def sample_map(document):
    i, y = document["indices"], document["labels"]
    check.require(len(i) == len(set(i)) == len(y), "Repeated released center")
    return dict(zip(i, y, strict=True))


def assign_roles(bank, populations, classes):
    result = {}
    h, w, _ = bank["shape"]
    for role in check.ROLES:
        rows = [dict(row, samples=[]) for row in bank["rows"] if row["role"] == role and row["blocked"] is None]
        for index, label in populations[role].items():
            check.require(type(index) is int and 0 <= index < h*w
                          and type(label) is int and 1 <= label <= classes, "Released center or class outside bank")
            y, x = divmod(index, w)
            hits = [row for row in rows if row["box"][0] <= y < row["box"][1]
                    and row["box"][2] <= x < row["box"][3]]
            check.require(len(hits) == 1, "Released point escapes its role or has no authorized block")
            hits[0]["samples"].append((index, label))
        result[role] = rows
    for rows in result.values():
        for row in rows:
            row["samples"].sort()
    check.verify_roster(result, classes)
    return result


def scenario(rows, labels, level, gap):
    k, v, repeats = level
    results = {}
    for mode in MODES:
        result = check.allocator(rows, labels, k, v, mode, gap, repeats)
        if result["status"] == "infeasible":
            blockers = [c for c in labels if check.allocator(rows, (c,), k, v, mode, gap, repeats)["status"]
                        == "infeasible"]
            result["class_blockers"] = blockers
            result["joint_constraint"] = not blockers
        results[mode] = result
        if result["status"] == "candidate_shortage":
            for later in MODES[MODES.index(mode)+1:]:
                results[later] = result
            break
    return dict(k=k, v=v, repetitions=repeats, geometry=results)


def geometry(root, scene, historical):
    pub = read(root, *BANKS[scene])
    bank = read(root, Path(pub["root"]) / "registration.json", pub["registration"])
    complete = read(root, Path(pub["root"]) / "bank.json", pub["sha256"])
    classes, min_gap = bank["classes"], bank["custody"]["minimum_buffer"]
    historical_space = historical["spaces"][scene]
    check.require(bank["scene"] == scene and pub["sha256"] == historical_space["authority"]
                  and classes == historical_space["classes"] and min_gap == historical_space["buffer"]
                  and bank["plan_hash"] == historical_space["plan"] and complete["registration"] == pub["registration"],
                  "Bank geometry differs from accepted development roles")
    prefix, pins = VARIANTS[scene]
    releases = {}
    for (seed, k), expected in pins.items():
        release = read(root, f"{prefix}support{seed}-k{k}.json", expected)
        check.require(release["scene"] == scene, "Release belongs to a different scene")
        roles = {role: sample_map(release[name]) for role, name in zip(check.ROLES, ("support","validation"), strict=True)}
        rows = assign_roles(bank, roles, classes)
        caps = check.capacities(rows, classes)
        check.require([row["points"] for row in caps["devtrain"]] == [k]*classes
                      and [row["points"] for row in caps["devval"]] == [5]*classes, "Candidate count or full class list differs")
        releases[seed, k] = (roles, rows, caps)
    canonical, canonical_rows, _ = releases[512, 5]
    check.require(bank["custody"]["label_release"]["sha256"] == pins[512,5], "Canonical label release differs")
    for role in check.ROLES:
        for row in canonical_rows[role]:
            check.require(sample_identity(row, bank["shape"], classes) == row["released_samples"],
                          "Bank sample identity differs")
    comparisons = []
    for a, b in combinations(sorted(releases), 2):
        left, right = releases[a][0], releases[b][0]
        p = check.paired_kind(*(set(x[r]) for r in check.ROLES for x in (left, right)), same_layout=True)
        common = set(left["devval"]) & set(right["devval"])
        check.require(all(left["devval"][i] == right["devval"][i] for i in common), "Conflicting validation label")
        p["strictly_nested_support"] = (a[0] == b[0] and set(left["devtrain"]) < set(right["devtrain"]))
        comparisons.append(dict(left=a, right=b, **p))
    by_parent = {role: {r["parent_tile"] for r in canonical_rows[role]} for role in check.ROLES}
    parent_conflicts = by_parent["devtrain"] & by_parent["devval"]
    m = min(_gap(a["box"],b["box"]) for a in canonical_rows["devtrain"] for b in canonical_rows["devval"])
    check.require(m == historical_space["actual_gap"] and len(parent_conflicts) == historical_space["common_parent_count"],
                  "Accepted geometry baseline changed")
    labels = tuple(range(1,classes+1))
    normalized = {}
    for (seed,k), (roles, rows, caps) in releases.items():
        normalized[f"{seed}/K{k}"] = dict(pin=pins[seed,k], capacity=caps,
            support_identity=digest(sorted(roles["devtrain"].items())), validation_identity=digest(sorted(roles["devval"].items())),
            admission=scenario(rows, labels, (k,5,1), min_gap),
            confirmed_independent_validation=False)
    mixed = {role: {} for role in check.ROLES}
    for roles,_,_ in releases.values():
        for role in check.ROLES:
            for point, label in roles[role].items():
                check.require(mixed[role].setdefault(point,label) == label, "Release variants disagree on point class")
    check.require(not (set(mixed["devval"]) & set(mixed["devtrain"])), "Cross-release role leakage")
    joint = assign_roles(bank,mixed,classes)
    return dict(scene=scene, classes=classes, bank_sha256=pub["sha256"], registration_sha256=pub["registration"],
                block_counts={role:len(canonical_rows[role]) for role in check.ROLES}, minimum_subblock_gap=m,
                registered_buffer=min_gap, shared_original_parents=len(parent_conflicts),
                historical_context_leakage=dict(registered_seen_development=historical_space["points_seen_validation"],
                    intersection=historical_space["previously_seen_intersection"],
                    newly_released_independent=historical_space["previously_unseen_validation"],
                    status="not_authorized_or_verified_outside_released_pool"),
                releases=normalized, pairs=comparisons, pooled_capacity=check.capacities(joint,classes),
                pooled_hypothetical=[scenario(joint,labels,d,min_gap) for d in WITNESS_DESIGNS],
                pooled_authorizes_training=False)


def replay_metrics(root, specification):
    old = read(root, f"{HISTORY}/wp12/receipt.json", HISTORY_RESULT)
    check.require(old["registration"] == HISTORY_SPEC and not old["independent_cases"]
                  and old["raw_gt_loaded"] is old["query_accessed"] is False, "Old receipt scope differs")
    location = f"{HISTORY}/wp12"
    name = "support-predictions.csv"
    rows = pinned(root,f"{location}/{name}",old["artifacts"][name]).read_bytes()
    folds = read(root, f"{location}/folds.json", old["artifacts"]["folds.json"])
    cost = read(root, f"{location}/cost.json", old["artifacts"]["cost.json"])
    cases = defaultdict(lambda: defaultdict(dict))
    for row in csv.DictReader(io.StringIO(rows.decode())):
        n = specification["spaces"][specification["cases"][row["case"]]["scene"]]["classes"]
        band, space, head = (row[k] for k in ("band","spatial","head"))
        alias = row["point"]
        expected,predicted = int(row["truth"]),int(row["predicted"])
        probability = json.loads(row["probabilities"])
        check.require(len(probability) == n and all(math.isfinite(p) and 0 <= p <= 1 for p in probability)
                      and abs(sum(probability)-1) < 1e-5 and probability.index(max(probability))+1 == predicted,
                      "Prediction class axis or probabilities differ")
        case = cases[row["case"]][band,space,head]
        check.require(alias not in case, "Repeated prediction point")
        case[alias] = (expected,predicted)
    result = {}
    count = 0
    for key, cells in sorted(cases.items()):
        scene = specification["cases"][key]["scene"]
        classes = specification["spaces"][scene]["classes"]
        check.require(set(cells) == {(b,s,h) for b in ("full","continuous","dispersed")
                                   for s in ("clean","target","matched") for h in ("cnn","graph","fused")},
                      "Incomplete frozen prediction grid")
        expected_counts = [sum(f["held_counts"][c] for f in folds[key]) for c in range(classes)]
        metrics = check.score_prediction_pairs({"/".join(k):v for k,v in sorted(cells.items())}, classes,
                                               expected_counts=expected_counts)
        n = next(iter(metrics.values()))["n"]
        count += n*len(metrics)
        check.require(n == sum(f["held"] for f in folds[key]) and sum(f["fit"] for f in folds[key]) == n,
                      "Archived fold population differs")
        result[key] = dict(scene=scene, role="historical_devtrain_support",
                           support_identity=digest(sorted(next(iter(cells.values())).keys())),
                           independent_space=False, n=n, folds=folds[key], metrics=metrics)
    check.require(count == 10854 and len(result) == 8 and set(result) == set(specification["cases"]),
                  "Incomplete historical support predictions")
    return dict(rows=count, metrics=result, cost=cost)


def existing_comparisons(root):
    data = {}
    for key in ("budget512", "budget2048", "plan512", "plan2048", "readiness"):
        name, pin = previous.PINS[key]
        if (root/name).is_dir():
            name += "/summary.json"
        data[key] = read(root,name,pin)
    result = {}
    for seed in SEEDS:
        plan,summary = data[f"plan{seed}"],data[f"budget{seed}"]
        previous.budget(plan,summary,seed)
        for scene in previous.FOCUS:
            output = {}
            for model, case in summary["scenes"][scene]["rows"].items():
                output[model] = {kind:dict(selected=cell["selected"],
                    scores={head:check.score_confusion(cell["scores"][head]["confusion"],
                                                      22 if scene=="whu-honghu" else 9) for head in previous.HEADS})
                    for kind,cell in case["arms"].items()}
            result[f"{scene}/{seed}"] = dict(validation_identity=plan["scenes"][scene]["development_indices_sha256"],
                scope="nested_K_comparison_on_its_own_already_used_development_population", results=output)
    matched = previous.honghu_short(data["readiness"]["honghu"]["short_support_pairs"])
    return dict(nested_k=result, honghu_same_development_support_pairs=matched)


def pavia_method_archive(root, geometry):
    review = read(root, f"{PAVIA_ROOT}/full-review.json", PAVIA_REVIEW)
    probabilities = read(root, f"{PAVIA_ROOT}/full-probabilities.json", PAVIA_PROBABILITIES)
    check.require(review["probability_receipt_sha256"] == PAVIA_PROBABILITIES
                  and review["registration_sha256"] == probabilities["registration_sha256"]
                  and review["query_reads"] == probabilities["query_reads"] == 0
                  and review["independent_spatial_confirmation"] is probabilities["confirmation"] is False
                  and review["development_points"] == 45, "PaviaU method archive role differs")
    rows, cost = {}, {}
    endpoints = {(r["seed"],r["method"]):r for r in probabilities["cases"]}
    for row in review["cases"]:
        seed, method = row["seed"], row["method"]
        joined = endpoints[seed,method]
        check.require(row["native_probability_readback"] == joined
                      and row["selected_metrics"]["confusion"] == joined["selected"]["confusion"]
                      and row["selected_step"] == joined["selected"]["step"], "PaviaU probability readback differs")
        scores = {}
        for endpoint in ("selected", "last"):
            archived = joined[endpoint]
            metrics = check.score_confusion(archived["confusion"],9)
            check.require([u["n"] for u in metrics["classes"]] == [5]*9
                          and abs(metrics["oa"]-archived["oa"]) < 1e-12, "PaviaU class denominator differs")
            scores[endpoint] = dict(step=archived["step"], nll=archived["nll"], **metrics)
        rows[f"{seed}/{method}"] = scores
        cost[f"{seed}/{method}"] = dict(checkpoint_bytes=row["checkpoint_bytes"],
                                        historical_components=row["measured_components"])
    check.require(len(rows) == len(endpoints) == 6
                  and {seed for seed,_ in endpoints} == {64,512,2048}, "Incomplete PaviaU comparison")
    return dict(independent_space=False, support_release=geometry["releases"]["512/K5"]["pin"],
                scope="same_development_points_different_method_footprints_and_objectives", rows=rows), cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    root = args.runs.resolve(strict=True)
    out = args.out.resolve()
    code = code_snapshot()
    require_frozen_code(code)
    check.require(code["commit"] == args.expected_commit and training_container_kind() == "lxc"
                  and out.is_relative_to(Path("/dev/shm")) and not out.exists(),
                  "Expected committed version in authorized LXC with a new memory destination")

    def custody(event, values):
        if event == "open" and isinstance(values[0], (str, bytes)):
            path = Path(values[0].decode() if isinstance(values[0], bytes) else values[0]).resolve()
            check.require(not path.is_relative_to(root.parent/"datasets")
                          and not path.name.lower().startswith(("query","confirmation"))
                          and (not path.is_relative_to(root) or path.suffix in (".json",".csv")),
                          "Raw input or sealed role is outside this audit")
    sys.addaudithook(custody)
    spec = read(root,f"{HISTORY}/registration.json",HISTORY_SPEC)
    atlas = {scene:geometry(root,scene,spec) for scene in BANKS}
    frozen = replay_metrics(root,specification=spec)
    contrast = existing_comparisons(root)
    contrast["pavia_method"], pavia_cost = pavia_method_archive(root, atlas["paviaU"])
    if type(frozen["cost"]) is not dict:
        raise ValueError("Invalid historical cost receipt")
    members = {"geometry.json":atlas, "support-metrics.json":frozen["metrics"],
               "comparison.json":contrast, "historical-cost.json":{
                   "support_only":frozen["cost"],"pavia_methods":pavia_cost},
               "historical-honghu-admission.json":spec["honghu_feasibility"]}
    out.mkdir()
    for name,data in members.items():
        text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n"
        check.require(str(root) not in text and "global_index" not in text, "Private geometry escaped into report")
        (out/name).write_text(text)
    receipt = dict(commit=code["commit"], source_hash=code["source_hash"],
                   roles_checked=24, scenes=list(BANKS), geometry_releases=12, frozen_predictions=frozen["rows"],
                   independent_space_cells=0, training_authorized=False, model_forwards=0, optimizer_updates=0,
                   raw_gt_reads=0, query_reads=0, files={name:hash_file(out/name) for name in members})
    (out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(json.dumps(receipt,sort_keys=True))


if __name__ == "__main__":
    main()
