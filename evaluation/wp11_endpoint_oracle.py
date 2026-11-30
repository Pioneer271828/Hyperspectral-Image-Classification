"""Exact, post-hoc routing bounds on already scored fixed endpoints."""

from itertools import combinations, islice

import numpy as np


def choice_groups(delta):
    """Sum each subset inside one half of the request axis, grouped by size."""
    return [
        np.stack([delta[list(selection)].sum(axis=0, dtype=np.int16)
                  for selection in combinations(range(len(delta)), k)])
        for k in range(len(delta) + 1)
    ]


def _frontier_row(width):
    return dict(assignments=0, protected_assignments=0, max_correct=None,
                max_protected_correct=None, min_failed_constraints=width, min_missing_correct=None)


def _update(row, correct, bad_count, deficit):
    passed = bad_count == 0
    row["assignments"] += correct.size
    row["protected_assignments"] += np.count_nonzero(passed).item()
    row["max_correct"] = max(row["max_correct"] or 0, int(correct.max()))
    if passed.any():
        bound = int(correct[passed].max())
        row["max_protected_correct"] = max(row["max_protected_correct"] or 0, bound)
    row["min_failed_constraints"] = min(row["min_failed_constraints"], int(bad_count.min()))
    loss = int(deficit.min())
    if row["min_missing_correct"] is None or loss < row["min_missing_correct"]:
        row["min_missing_correct"] = loss


def endpoint_frontiers(light, full, delta):
    """Bounds over each exact heavy count, for shared or per-model routing.

    delta[request, model, constraint] is full-correct minus light-correct.
    Each constraint is one fixed (view, class) within a model.
    """
    light, full, delta = (np.asarray(a, dtype=np.int16) for a in (light, full, delta))
    if delta.ndim != 3:
        raise ValueError("Expected request, model, class-view axes")
    count, models, width = delta.shape
    if (count > 20 or count < 1 or light.shape != (models, width) or full.shape != light.shape
            or not np.array_equal(light + delta.sum(axis=0), full)):
        raise ValueError("Fixed endpoints and request-level counts differ")
    frontiers = [[_frontier_row(width) for _ in range(count + 1)] for _ in range(models)]
    common = [_frontier_row(models * width) for _ in range(count + 1)]
    middle = count // 2
    left, right = choice_groups(delta[:middle]), choice_groups(delta[middle:])
    for a, prefix in enumerate(left):
        for b, suffix in enumerate(right):
            actual = (prefix[:, None] + suffix[None, :] + light).reshape(-1, models, width)
            margin = actual - full
            correct = actual.sum(axis=2, dtype=np.int32)
            bad = (margin < 0).sum(axis=2, dtype=np.int16)
            missing = np.maximum(-margin, 0).sum(axis=2, dtype=np.int16)
            for model in range(models):
                _update(frontiers[model][a+b], correct[:, model], bad[:, model], missing[:, model])
            _update(common[a+b], correct.sum(axis=1), bad.sum(axis=1), missing.sum(axis=1))
    return common, frontiers


def within_budget(frontier, budget):
    rows = frontier[:budget + 1]
    protected = [r["max_protected_correct"] for r in rows if r["max_protected_correct"] is not None]
    return dict(assignments=sum(r["assignments"] for r in rows),
                protected_assignments=sum(r["protected_assignments"] for r in rows),
                max_correct=max(r["max_correct"] for r in rows),
                max_protected_correct=max(protected, default=None),
                min_failed_constraints=min(r["min_failed_constraints"] for r in rows),
                min_missing_correct=min(r["min_missing_correct"] for r in rows),
                minimum_heavy_for_protection=next(i for i, row in enumerate(frontier)
                                                  if row["protected_assignments"] > 0))


def independent_exact(light, full, delta, budget):
    """Independently enumerate exact-budget sets by summing request IDs directly."""
    light, full, delta = (np.asarray(a, dtype=np.int16) for a in (light, full, delta))
    _, models, width = delta.shape
    total = [_frontier_row(models * width), *(_frontier_row(width) for _ in range(models))]
    subsets = iter(combinations(range(len(delta)), budget))
    for chunk in iter(lambda: tuple(islice(subsets, 1024)), ()):
        indices = np.asarray(chunk, dtype=np.intp).reshape(len(chunk), budget)
        actual = light + delta[indices].sum(axis=1, dtype=np.int16)
        correct = actual.sum(axis=2)
        bad_count = (actual < full).sum(axis=2)
        deficit = np.maximum(full - actual, 0).sum(axis=2)
        _update(total[0], correct.sum(axis=1), bad_count.sum(axis=1), deficit.sum(axis=1))
        for model in range(models):
            _update(total[model+1], correct[:, model], bad_count[:, model], deficit[:, model])
    return total[0], total[1:]
