"""Known-class-only diagnostic using the original source-validation quantile."""

from collections import Counter
from itertools import combinations
import math

import numpy as np

from evaluation.open_set import _array_hash, _ids, _matrix, calibrate, detection_metrics, digest


METHODS = ("msp", "energy", "prototype_squared_distance")


class KnownScorer:
    """Calibrator adapter with a fixed known axis and no declared unknown classes."""

    def __init__(self, method, classes, state, head, *, fit=None, ids=None, labels=None):
        self.method = method
        self.classes = np.asarray(classes, dtype=np.int64)
        if method not in METHODS or list(self.classes) != sorted(set(self.classes)) or len(self.classes) < 2:
            raise ValueError("A fixed known-class score and column axis are required")
        self.kind = "features" if method == "prototype_squared_distance" else "raw_logits"
        self.source_ids = list(ids) if ids is not None else []
        self.prototypes = None
        if method == "prototype_squared_distance":
            x = _matrix(fit)
            _ids(self.source_ids, len(x))
            if set(labels) != set(classes):
                raise ValueError("Prototype fitting requires the full known source axis")
            self.prototypes = np.stack([x[labels == label].mean(0) for label in self.classes])
        elif any(v is not None for v in (fit, ids, labels)):
            raise ValueError("Only prototypes fit source feature means")
        self.sha256 = digest(dict(scope="known_source_only", head=head, method=method, state=state,
                                  columns=classes, temperature=1,
                                  prototypes=None if self.prototypes is None else _array_hash(self.prototypes),
                                  fit=None if fit is None else _array_hash(fit),
                                  label_identity=None if labels is None else _array_hash(np.asarray(labels)),
                                  support=self.source_ids))

    def as_dict(self):
        return dict(known=[{"id":int(label)} for label in self.classes], source_ids=list(self.source_ids))

    def score(self, values, *, input_kind):
        x = _matrix(values)
        if input_kind != self.kind:
            raise ValueError("Incorrect representation kind")
        if self.prototypes is not None:
            if x.shape[1] != self.prototypes.shape[1]:
                raise ValueError("Prototype representation shape differs")
            distances = ((x[:, None] - self.prototypes[None, :]) ** 2).sum(-1)
            index = distances.argmin(1)
            score = distances[np.arange(len(x)), index]
        else:
            if x.shape[1] != len(self.classes):
                raise ValueError("Logit column identity differs")
            largest = x.max(1)
            mass = np.exp(x - largest[:, None]).sum(1)
            index = x.argmax(1)
            score = 1 - 1/mass if self.method == "msp" else -largest-np.log(mass)
        if not np.isfinite(score).all():
            raise ValueError("Known score must be finite")
        return score, self.classes[index]


def choose_roles(rows, classes, protocol):
    """Plan by released role, whole parents and known support, without predictions."""
    by_parent = {}
    for row in rows:
        parent = int(row["parent_tile"])
        by_parent.setdefault(parent, []).extend((int(i), int(y)) for i,y in row["samples"])
    parent_ids = sorted(by_parent)
    if not 2 <= len(parent_ids) <= 20:
        raise ValueError("Bounded original parent set is required")
    all_points = sorted(p for pairs in by_parent.values() for p in pairs)
    if len(all_points) != 45 or len({i for i,_ in all_points}) != len(all_points) or Counter(
            label for _,label in all_points) != dict.fromkeys(classes, 5):
        raise ValueError("Wrong original constant-size known development roster")
    hist = np.array([[sum(y == label for _, y in by_parent[k]) for label in classes] for k in parent_ids])
    feasible = []
    for size in range(1, len(parent_ids)):
        for group in combinations(range(len(parent_ids)), size):
            heldout = hist[list(group)].sum(0)
            n = int(heldout.sum())
            if heldout.max() <= 3 and len(all_points) - n >= protocol["calibration_count"]:
                parent = tuple(parent_ids[i] for i in group)
                feasible.append((-int(np.count_nonzero(heldout)), abs(n-18), int(np.abs(heldout-2).sum()), parent))
    if not feasible:
        raise ValueError("Original released parents cannot supply the predeclared disjoint known subsets")
    parents = min(feasible)[-1]
    eval_points = sorted(p for k in parents for p in by_parent[k])
    calibr_pool = sorted(p for k in parent_ids if k not in parents for p in by_parent[k])
    draw = {}
    for seed in protocol["calibration_seeds"]:
        rng = np.random.default_rng(seed)
        chosen = set()
        for label in classes:
            choices = [i for i,y in calibr_pool if y == label]
            chosen.update(int(i) for i in rng.choice(choices, 2, replace=False))
        left = [i for i,_ in calibr_pool if i not in chosen]
        chosen.update(int(i) for i in rng.choice(left, protocol["calibration_count"]-len(chosen), replace=False))
        draw[str(seed)] = sorted(chosen)
    return dict(eval_parents=list(parents), calibration_parents=[k for k in parent_ids if k not in parents],
                evaluation=[i for i,_ in eval_points], calibration_sets=draw,
                calibration_pool=[i for i,_ in calibr_pool], eval_support=dict(Counter(y for _,y in eval_points)),
                calibration_pool_support=dict(Counter(y for _,y in calibr_pool)))


def thresholds(scorer, table, y, numeric_ids, coverage, provenance):
    names = [str(id_) for id_ in numeric_ids]
    native = {}
    for goal in coverage:
        line, _ = calibrate(scorer, table, y, names, input_kind=scorer.kind, role="source_validation",
                            provenance_sha256=provenance, known_coverage=goal)
        native[str(goal)] = dict(threshold=line["threshold"], empirical_coverage=line["empirical_known_coverage"],
                                 rank=math.ceil(goal*len(y)))
    i = numeric_ids.index(min(numeric_ids))
    duplicate_x = np.concatenate((table, np.repeat(table[i:i+1], 3, axis=0)))
    duplicate_y = np.append(y, [y[i]]*3)
    duplicate_id = names + [names[i]]*3
    try:
        calibrate(scorer, duplicate_x, duplicate_y, duplicate_id, input_kind=scorer.kind,
                  role="source_validation", provenance_sha256=provenance, known_coverage=coverage[0])
    except ValueError as error:
        if str(error) != "Unique global sample IDs required":
            raise
    else:
        raise AssertionError("Normal calibrator admitted duplicate sample identities")
    score, _ = scorer.score(table, input_kind=scorer.kind)
    repeated = np.sort(np.append(score, [score[i]]*3))
    for goal in coverage:
        row = native[str(goal)]
        row["duplicate_threshold_invalid"] = float(repeated[math.ceil(goal*len(repeated))-1])
    return native


def known_metrics(scores, predictions, truth, classes, threshold):
    # Rejection is a prediction-only column and never a semantic label.
    rejected = scores > threshold
    predicted = np.where(rejected, 0, predictions)
    correct = predictions == truth
    confusion = np.array([[int(((truth == y) & (predicted == p)).sum()) for p in (*classes,0)] for y in classes])
    recalls, f1 = [], []
    per_class = []
    for i,label in enumerate(classes):
        n = int((truth == label).sum())
        tp = int(confusion[i,i])
        fp = int(confusion[:,i].sum()) - tp
        per_class.append(dict(label=label,count=n,correct_before=int((correct & (truth == label)).sum()),
                              accepted_correct=tp,rejected=int(confusion[i,-1]),recall=tp/n if n else None))
        recalls.append(tp/n if n else None)
        f1.append(2*tp/(n+tp+fp) if n else None)
    unknown = detection_metrics(scores,np.zeros(len(truth),dtype=bool))
    return dict(n=len(truth),correct_closed=int(correct.sum()),accepted_correct=int((correct & ~rejected).sum()),
                known_rejected=int(rejected.sum()),correct_rejected=int((correct & rejected).sum()),
                misclassified_rejected=int((~correct & rejected).sum()),ties_retained=int((scores==threshold).sum()),
                known_false_rejection_rate=float(rejected.mean()),
                osstar=float(np.mean(recalls)) if None not in recalls else None,
                known_macro_f1=float(np.mean(f1)) if None not in f1 else None,
                supported_class_osstar=float(np.mean([value for value in recalls if value is not None])),
                supported_class_macro_f1=float(np.mean([value for value in f1 if value is not None])),
                worst_classes=[r["label"] for r in per_class if r["recall"]==min(v for v in recalls if v is not None)],
                per_class=per_class,confusion=confusion.tolist(),
                unknown_count=unknown["unknown_count"],unknown_recall=None,hos=None,auroc=unknown["auroc"],
                fpr95=unknown["fpr95"]), rejected
