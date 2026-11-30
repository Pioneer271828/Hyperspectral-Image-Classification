"""Independent candidate and change counts for registered native refresh."""

from collections import Counter
from math import dist

import numpy as np

from model.research_config import digest
from transfer.native_live_slots import DISTANCES


def candidates(selector, spectra, graph, epoch):
    """Rebuild row pools by stable index, inspecting eligible points directly."""
    rows = [dict() for _ in range(selector.n)]
    for (r, c), weight in zip(selector.base.indices().T.tolist(), selector.base.values().tolist(), strict=True):
        rows[r][c] = weight
    seed = int(digest([selector.seed, selector.context["block"], epoch])[:8], 16)
    rng = np.random.default_rng(seed)
    descriptors = []
    for value in (spectra, graph):
        value = np.array(value, dtype=np.float64)
        descriptors.append(value / np.maximum(np.linalg.norm(value, axis=1)[:, None], 1e-12))
    spectral, feature = descriptors
    matched, failures = {}, Counter()
    for i, existing in enumerate(rows):
        local = [(weight, j) for j, weight in existing.items() if j != i]
        if not local:
            failures["empty_geometry_or_local_slot"] += 1
            continue
        for low, high in zip(DISTANCES[:-1], DISTANCES[1:], strict=True):
            options = [j for j in range(selector.n) if j not in existing and
                       selector.groups[i] == selector.groups[j] and
                       low <= dist(selector.centers[i], selector.centers[j]) < high]
            if len(options) >= 3:
                break
        else:
            failures["no_distance_matched_distinct_controls"] += 1
            continue
        first_scores = spectral[options] @ spectral[i]
        second_scores = first_scores + feature[options] @ feature[i]
        a, b = options[int(np.argmax(first_scores))], options[int(np.argmax(second_scores))]
        other = [j for j in options if j != a and j != b]
        draw = other[int(rng.integers(len(other)))]
        weight, j = min(local)
        matched[str(i)] = dict(drop=j, weight=weight, bin=[low, high], candidates=len(options),
            added=dict(random_remote=draw, spectral_remote=a, joint_remote=b))
    return matched, dict(failures)


def audit_history(packet, run, arm):
    counters, events = Counter(), []
    initial = {}
    for tile, selector in run.train.items():
        if selector.initial is not None:
            initial[tile] = selector._donors(selector.initial, "joint_remote")
            counters["initial_matches"] += len(initial[tile])
    active = {tile: set((int(k), value) for k, value in rows.items()) for tile, rows in initial.items()}
    for row in packet["history"]:
        tile = str(row["tile_id"])
        selector = run.train[tile]
        change = row["support"]["refresh"]
        if change is not None:
            plan = change["plan"]
            expected, failures = candidates(selector, change["spectra"], change["graph"], change["epoch"])
            if expected != plan["rows"] or failures != plan["failures"]:
                raise ValueError("Independent matched refresh candidate replay differs")
            by_arm = {(int(i), r["added"][arm]) for i, r in expected.items()}
            prior = active[tile]
            if (sorted(by_arm-prior) != change["added"] or sorted(prior-by_arm) != change["withdrawn"]
                    or len(prior & by_arm) != change["repeated"]):
                raise ValueError("Independent donor transition count differs")
            active[tile] = by_arm
            count = dict(eligible=len(expected), excluded=sum(failures.values()), added=len(by_arm-prior),
                         withdrawn=len(prior-by_arm), repeated=len(prior & by_arm))
            counters.update(count)
            events.append(dict(step=row["step"], epoch=change["epoch"], **count))
        run._validate_history_extensions(row)
    if arm not in ("fixed", "local") and not events:
        raise ValueError("Registered refresh arm never reached a scheduled training block")
    return dict(events=events, totals=dict(counters), verified_steps=len(packet["history"]))
