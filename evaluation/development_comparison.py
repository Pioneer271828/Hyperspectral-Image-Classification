"""Role-preserving capacity and paired metric checks for released development data."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from model.research_config import digest
from transfer.development_bank import _gap


ROLES = ("devtrain", "devval")


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_roster(rows, classes):
    all_ids = set()
    for role in ROLES:
        require(role in rows, "Missing released role")
        for row in rows[role]:
            require(row["role"] == role and row["blocked"] is None, "Block escapes its released role")
            for point, label in row["samples"]:
                require(point not in all_ids and 1 <= label <= classes, "Repeated or invalid released label")
                all_ids.add(point)


def disjoint_blocks(a, b, mode, gap):
    if mode == "subblock":
        return _gap(a["box"], b["box"]) >= gap
    if a["parent_tile"] == b["parent_tile"]:
        return False
    return mode == "parent" or _gap(a["parent_box"], b["parent_box"]) >= gap


def capacities(rows, classes):
    result = {}
    for role, blocks in rows.items():
        by_class = defaultdict(list)
        for row in blocks:
            for index, label in row["samples"]:
                by_class[label].append((row["parent_tile"], index))
        result[role] = [
            dict(points=len(by_class[k]), parents=len({parent for parent, _ in by_class[k]}),
                 max_in_one_parent=max(Counter(parent for parent, _ in by_class[k]).values(), default=0))
            for k in range(1, classes + 1)]
    return result


def allocator(rows, labels, k, v, mode, gap, repeats):
    """Choose blocks without changing roles or reusing a block or point between layouts."""
    require(mode in ("subblock", "parent", "parent_buffer") and repeats in (1, 2), "Unknown geometry policy")
    quota = dict(zip(ROLES, (k, v), strict=True))
    pool = [(rep, role, block, Counter(label for _, label in block["samples"]))
            for rep in range(repeats) for role in ROLES for block in rows[role] if block["samples"]]
    shortage = []
    for role in ROLES:
        available = Counter(label for block in rows[role] for _, label in block["samples"])
        for label in labels:
            if available[label] < quota[role] * repeats:
                shortage.append(dict(role=role, category=label, available=available[label],
                                     required=quota[role]*repeats))
    if shortage:
        return dict(status="candidate_shortage", shortage=shortage)
    constraints, minimum, maximum = [], [], []
    for rep in range(repeats):
        for role in ROLES:
            for label in labels:
                constraints.append([counts[label] if (r, use) == (rep, role) else 0
                                    for r, use, _, counts in pool])
                minimum.append(quota[role])
                maximum.append(np.inf)
    for i, j in combinations(range(len(pool)), 2):
        a, ar, x, _ = pool[i]
        b, br, y, _ = pool[j]
        if (a, ar) != (b, br) and not disjoint_blocks(x, y, mode, gap):
            row = [0] * len(pool)
            row[i] = row[j] = 1
            constraints.append(row)
            minimum.append(0)
            maximum.append(1)
    matrix = np.asarray(constraints, dtype=np.int64)
    proof = digest(dict(matrix=matrix.tolist(), minimum=minimum,
                        maximum=[None if n == np.inf else n for n in maximum]))
    result = milp(np.arange(len(pool), dtype=np.float64) / (len(pool)+1) + 1,
                  integrality=np.ones(len(pool)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, minimum, maximum),
                  options=dict(presolve=False, time_limit=4., mip_rel_gap=0.))
    if result.status == 2:
        return dict(status="infeasible", constraint_sha256=proof, solver_status=2)
    if not result.success or result.status != 0:
        return dict(status="unresolved", constraint_sha256=proof, solver_status=int(result.status))
    bits = np.rint(result.x).astype(np.int64)
    actual = matrix @ bits
    require(np.isin(bits, [0, 1]).all() and np.max(abs(bits - result.x)) <= 1e-7
            and np.all(actual >= minimum) and np.all(actual <= maximum), "Invalid integer allocation")
    assignment = {}
    for rep in range(repeats):
        for role in ROLES:
            blocks = [block for include, (r, use, block, _) in zip(bits, pool, strict=True)
                      if include and (rep, role) == (r, use)]
            ordered = sorted((label, index) for block in blocks for index, label in block["samples"])
            assignment[rep, role] = {label: [i for c, i in ordered if c == label][:quota[role]]
                                     for label in labels}
    witness = [{role: assignment[rep, role] for role in ROLES} for rep in range(repeats)]
    flat = [p for layout in witness for role in ROLES for ids in layout[role].values() for p in ids]
    require(len(flat) == len(set(flat)) == (k+v)*len(labels)*repeats, "Allocation reuses a released point")
    return dict(status="feasible", constraint_sha256=proof, assignment_sha256=digest(witness),
                counts=[{role: [len(layout[role][c]) for c in labels] for role in ROLES} for layout in witness])


def paired_kind(left_support, right_support, left_validation, right_validation, *, same_layout):
    require(not (left_support & left_validation or right_support & right_validation
                 or left_support & right_validation or right_support & left_validation),
            "Support and validation overlap across comparison arms")
    common = len(left_validation & right_validation)
    same_population = left_validation == right_validation and same_layout
    return dict(support_overlap=len(left_support & right_support), validation_overlap=common,
                kind="same_development_population" if same_population
                else "different_or_overlapping_development_populations", independent_space=False)


def score_confusion(cm, classes):
    require(len(cm) == classes and all(len(row) == classes for row in cm)
            and all(type(x) is int and x >= 0 for row in cm for x in row), "Invalid full-class confusion")
    rows = [dict(category=i+1, correct=row[i], n=sum(row)) for i, row in enumerate(cm)]
    total = sum(row["n"] for row in rows)
    require(total > 0, "Empty prediction roster")
    present = [row["correct"] / row["n"] for row in rows if row["n"]]
    correct = sum(row["correct"] for row in rows)
    return dict(oa=correct/total, aa=sum(present)/len(present) if len(present) == classes else None,
                aa_present=sum(present)/len(present), n=total, correct=correct, classes=rows,
                absent=[row["category"] for row in rows if not row["n"]])


def score_prediction_pairs(records, classes, *, expected_counts, independent_space=False):
    require(not independent_space, "Previously scored populations do not supply independent spatial evidence")
    require(len(records) >= 2, "Paired predictions require at least two arms")
    rosters = list(records.values())
    truth = {alias: val[0] for alias, val in rosters[0].items()}
    require(all({a:v[0] for a,v in rows.items()} == truth for rows in rosters[1:]),
            "Mismatched or removed prediction denominator")
    counts = Counter(truth.values())
    require([counts[c] for c in range(1, classes+1)] == expected_counts,
            "Prediction population removed or changed a released class")
    result = {}
    for arm, rows in records.items():
        cm = [[0]*classes for _ in range(classes)]
        for expected, predicted in rows.values():
            require(1 <= expected <= classes and 1 <= predicted <= classes, "Class escapes fixed vocabulary")
            cm[expected-1][predicted-1] += 1
        result[arm] = score_confusion(cm, classes)
    return result
