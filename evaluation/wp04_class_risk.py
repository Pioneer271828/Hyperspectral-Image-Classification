"""Compare class risks in released confusion counts without joining point identities."""

from dataclasses import dataclass
from statistics import fmean

from evaluation.classification_metrics import metrics_from_confusion


ROLES = ("train", "val", "archived_final_aggregate")


@dataclass(frozen=True)
class Counts:
    """One trained head at an observed step of a registered split."""
    scene: str
    seed: int
    role: str
    split: str
    step: int
    head: str
    axis: tuple
    matrix: tuple

    def __post_init__(self):
        if self.role not in ROLES or not self.split or self.head not in ("fused", "graph", "cnn"):
            raise ValueError("Missing evaluation role or split identity")
        verified = metrics_from_confusion(self.matrix, self.axis)
        object.__setattr__(self, "axis", tuple(verified["class_ids"]))
        object.__setattr__(self, "matrix", tuple(map(tuple, verified["confusion_matrix"])))

    @property
    def support(self):
        return tuple(map(sum, self.matrix))

    @property
    def correct(self):
        return tuple(row[i] for i, row in enumerate(self.matrix))

    @property
    def oa(self):
        return sum(self.correct) / sum(self.support) if sum(self.support) else None

    @property
    def aa(self):
        return fmean(hit / n for hit, n in zip(self.correct, self.support)) if all(self.support) else None

    def pair_identity(self):
        return self.scene, self.seed, self.role, self.split, self.head, self.axis


def admit(records, *, selected=False):
    """Different populations or matched-step denominators cannot form a contrast."""
    if len(records) < 2:
        raise ValueError("More than one released record is required")
    first = records[0]
    for record in records[1:]:
        if record.pair_identity() != first.pair_identity() or record.support != first.support:
            raise ValueError("Head, role, seed, split, class order or class denominators differ")
        if not selected and record.step != first.step:
            raise ValueError("Matched-clock contrast used different observation steps")
    return first


def net_cells(records, weights, *, selected=False):
    first = admit(records, selected=selected)
    if len(records) != len(weights) or sum(weights) != 0 or not any(weights):
        raise ValueError("Contrast requires one signed weight per arm with zero total")
    matrix = [[sum(w * r.matrix[i][j] for w, r in zip(weights, records, strict=True))
               for j in range(len(first.axis))] for i in range(len(first.axis))]
    if any(sum(row) for row in matrix):
        raise ValueError("Each truth row must retain its published denominator")
    totals = first.support
    deltas = [row[i] for i, row in enumerate(matrix)]
    support = sum(totals)
    rows = [dict(label=label, n=n, correct_net=delta,
                 recall_delta_pp=100 * delta / n if n else None,
                 predictions_net=net)
            for label, n, delta, net in zip(first.axis, totals, deltas, matrix, strict=True)]
    return dict(n=support, correct_net=sum(deltas), oa_delta_pp=100 * sum(deltas)/support if support else None,
                aa_delta_pp=fmean(row["recall_delta_pp"] for row in rows) if all(totals) else None,
                class_axis=list(first.axis), classes=rows)


def switch_bounds(before, after, support):
    """Bounds from margins alone for same-population correct↔incorrect changes."""
    overlap_min = max(0, before + after - support)
    overlap_max = min(before, after)
    return dict(lost=[before - overlap_max, before - overlap_min],
                recovered=[after - overlap_max, after - overlap_min])


def replay_gate_by_validation(pairs, policy, expected_seeds, training_counts):
    """Replay the preregistered arithmetic on authorized validation scores only."""
    if len({c.seed for c, _ in pairs}) != len(pairs):
        raise ValueError("Duplicate seed in the release comparison")
    if any(c.role != "val" or b.role != "val" or c.head != "fused" or b.head != "fused" for c, b in pairs):
        raise ValueError("The release gate requires the trained validation fused head")
    expected = set(expected_seeds)
    grouped = {(c.scene, c.seed): (c, b) for c, b in pairs}
    if {c.seed for c,b in pairs} != expected or len(training_counts) != 1:
        return dict(status="not_evaluable", passing=None, missing_seeds=sorted(expected-{c.seed for c,b in pairs}))
    scene, train = next(iter(training_counts.items()))
    if any(c.scene != scene for c,b in pairs):
        raise ValueError("A per-scene gate may not pool support across scenes")
    if len(train) != len(pairs[0][0].axis) or any(type(n) is not int or n < 0 for n in train):
        raise ValueError("Original training counts must cover the protected class axis")
    if any(c.split != pairs[0][0].split or c.axis != pairs[0][0].axis for c,b in pairs):
        raise ValueError("Release seeds must refer to a single published split and class axis")
    rows = [net_cells(grouped[scene, seed], [1,-1], selected=True)
            for seed in expected_seeds]
    class_data = []
    for i, train_count in enumerate(train):
        values = [row["classes"][i]["recall_delta_pp"] for row in rows]
        mean = fmean(values) if None not in values else None
        protected = train_count <= policy["small_class_max_train_labels"]
        floor = 100 * policy["each_small_class_recall_floor"]
        class_data.append(dict(label=pairs[0][0].axis[i], train_points=train_count, protected=protected,
                               delta_pp=mean, validation_denominators=[r["classes"][i]["n"] for r in rows],
                               passing=mean >= floor if protected and mean is not None else None))
    aa_values = [row["aa_delta_pp"] for row in rows]
    oa_values = [row["oa_delta_pp"] for row in rows]
    complete = None not in aa_values and None not in oa_values
    return dict(status="evaluated" if complete else "not_evaluable", classes=class_data,
                aa_delta_pp=fmean(aa_values) if complete else None, seed_oa_delta_pp=oa_values,
                aa_pass=fmean(aa_values) >= 100 * policy["each_dataset_aa_floor"] if complete else None)


def preselection_signals(by_seed, steps, cutoffs, config):
    """Use a fixed event grid. Missing observations never bridge a negative run."""
    tail = config["tail_length"]
    length = config["signal_consecutive_events"]
    threshold = config["common_seed_support"]
    if not steps or steps != sorted(set(steps)) or set(cutoffs) != set(by_seed):
        raise ValueError("Expected a chronological event grid and a cutoff for each seed")
    bits, tails = {}, {}
    for seed, observations in by_seed.items():
        prior = [step for step in steps if step < cutoffs[seed]]
        pieces = [observations.get(step) for step in prior[-tail:]]
        valid = lambda row: row is not None and row["n"] >= config["min_validation_points"]
        full_tail = len(pieces) == tail and all(map(valid, pieces))
        tails[seed] = dict(steps=prior[-tail:], observations=pieces,
                           mean_delta_pp=fmean(row["delta_pp"] for row in pieces) if full_tail else None)
        for index in range(length-1, len(prior)):
            window = [observations.get(step) for step in prior[index-length+1:index+1]]
            flags = bits.setdefault(prior[index], dict(evaluable=[], negative=[]))
            if all(map(valid, window)):
                flags["evaluable"].append(seed)
                if all(row["net"] < 0 for row in window):
                    flags["negative"].append(seed)
    available = {time: row for time, row in bits.items() if len(row["evaluable"]) >= threshold}
    hits = [step for step in sorted(available) if len(available[step]["negative"]) >= threshold]
    return dict(earliest=hits[0] if hits else None, latest=hits[-1] if hits else None,
                flagged_complete_windows=len(hits), complete_windows=len(available),
                at_first=available[hits[0]] if hits else None, tail=tails)
