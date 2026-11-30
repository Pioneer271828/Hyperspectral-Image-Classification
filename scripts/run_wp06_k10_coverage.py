"""Compare nested, geometry-stratified A2 deletions on frozen K10 roles."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from capture_wp06_k10_edge_replay import render, replay, require
from wp06_coverage import coverage_design, materialize, row_sums


def margins(logits, truth):
    true = logits.gather(1, truth.unsqueeze(1)).squeeze(1)
    other = logits.clone()
    other.scatter_(1, truth.unsqueeze(1), -torch.inf)
    return true - other.max(1).values


def integer_rows(original, changed, labels, affected):
    table = []
    for head, before, after in zip(("fused", "graph"), original[:2], changed[:2], strict=True):
        original_class, current = before.argmax(1), after.argmax(1)
        original_margin, new_margin = margins(before, labels), margins(after, labels)
        reference_delta = (
            after.double().gather(1, labels[:, None]).squeeze(1)
            - after.double().masked_fill(torch.nn.functional.one_hot(labels, after.shape[1]).bool(), -torch.inf).max(1).values
            - before.double().gather(1, labels[:, None]).squeeze(1)
            + before.double().masked_fill(torch.nn.functional.one_hot(labels, before.shape[1]).bool(), -torch.inf).max(1).values
        )
        delta = (new_margin - original_margin).double()
        torch.testing.assert_close(delta, reference_delta, rtol=1e-5, atol=4e-6)
        for scope, rows in (("all", torch.ones_like(affected)), ("direct", affected)):
            for cls in range(-1, before.shape[1]):
                selected = rows if cls < 0 else rows & (labels == cls)
                n = int(selected.sum())
                old_ok, new_ok = original_class[selected] == labels[selected], current[selected] == labels[selected]
                counts = Counter(zip(labels[selected].tolist(), original_class[selected].tolist(),
                                     current[selected].tolist(), strict=True))
                before_correct = sum(v for (y, old, _), v in counts.items() if y == old)
                after_correct = sum(v for (y, _, new), v in counts.items() if y == new)
                require(before_correct == int(old_ok.sum()) and after_correct == int(new_ok.sum()),
                        "Independent integer classification count differs")
                values = delta[selected]
                table.append(dict(head=head, scope=scope, cls=cls + 1, total=n,
                                  before=before_correct, after=after_correct,
                                  changed=sum(v for (_, old, new), v in counts.items() if old != new),
                                  new_correct=int((~old_ok & new_ok).sum()), new_wrong=int((old_ok & ~new_ok).sum()),
                                  margin_mean_delta=float(values.mean()) if n else None,
                                  margin_median_delta=float(values.quantile(.5)) if n else None,
                                  margin_max_absolute_delta=float(values.abs().max()) if n else None,
                                  transitions=[[y+1, a+1, b+1, count] for (y, a, b), count in sorted(counts.items())
                                               if a != b]))
    return table


def analyze(contract, model, scene, q, inputs, graph, cnn, roles, labels, historical_cpu, centers, ordered):
    started = perf_counter()
    series, strata, eligibility = coverage_design(graph, centers, contract)
    require(series == coverage_design(graph, centers, contract)[0], "Repeated label-free discovery differs")
    n = graph.shape[0]
    rows, cols = graph.indices().numpy()
    weight = dict(zip((rows*n+cols).tolist(), graph.values().tolist(), strict=True))
    base_mass = row_sums(graph)
    _, baseline, regional_base, messages, baseline_seconds, baseline_error = render(
        model, scene, inputs, graph, q, cnn, roles, ordered, logits=True)
    for original, replayed in zip(historical_cpu, baseline, strict=True):
        torch.testing.assert_close(original, replayed.softmax(-1), rtol=1e-6, atol=1e-7)
        require(torch.equal(original.argmax(1), replayed.argmax(1)), "Empty graph replay changed decisions")
    for norm in contract["normalizations"]:
        require(materialize(graph, [], norm) is graph, "Empty graph intervention must be an identity")
    region_lookup = q.indices()[1][roles["val"]]
    all_results = []
    for level, masks in series.items():
        expected = None
        masks_set = {tuple(mask) for mask in masks.values()}
        require(len(masks_set) == len(masks), "Repeated intervention masks")
        for arm, mask in masks.items():
            target, source = np.divmod(mask, n)
            squared = np.sum((centers[target] - centers[source]) ** 2, axis=1)
            bins = np.searchsorted(np.square(contract["distance_bins_pixels"]), squared, side="right")
            match = (Counter(target.tolist()), Counter(source.tolist()), Counter(bins.tolist()))
            if expected is None:
                expected = match
            require(match == expected and len(mask) == len(set(target)) == len(set(source)) and
                    all(i in weight for i in mask), "Incorrect matched removal")
            affected = torch.isin(region_lookup, torch.from_numpy(target))
            arm_info = dict(level=level, arm=arm, deleted=len(mask), mask_sha256=sha256(json.dumps(mask).encode()).hexdigest(),
                            distance_mean=float(np.sqrt(squared).mean()),
                            distance_min=float(np.sqrt(squared).min()), distance_max=float(np.sqrt(squared).max()),
                            bins=dict(sorted(match[2].items())),
                            removed_weight=sum(weight[i] for i in mask),
                            coverage_strata=np.bincount(strata[target], minlength=contract["strata_axis"]**2).tolist())
            for norm in contract["normalizations"]:
                changed_graph = materialize(graph, mask, norm)
                _, changed, regional, projected, seconds, numerical_error = render(
                    model, scene, inputs, changed_graph, q, cnn, roles, ordered, logits=True)
                require(torch.equal(projected, messages) and torch.equal(changed[2], baseline[2]),
                        "Intervention changed the frozen projected message or CNN head")
                changed_regions = (regional != regional_base).any(1)
                expected_regions = torch.zeros_like(changed_regions)
                expected_regions[target] = True
                require(not torch.any(changed_regions & ~expected_regions), "Changed an unexposed receiver")
                require(all(torch.equal(a[~affected], b[~affected]) for a, b in zip(baseline, changed, strict=True)),
                        "Changed a row outside direct graph exposure")
                delta = row_sums(changed_graph) - base_mass
                all_results.append(dict(arm_info, normalization=norm, nonzero_edges=changed_graph._nnz(),
                                        actual_receiver_changes=int(changed_regions.sum()),
                                        direct_development_rows=int(affected.sum()),
                                        row_mass_absolute_delta=float(delta.abs().max()),
                                        operator_seconds=seconds, independent_operator_max_error=numerical_error,
                                        metrics=integer_rows(baseline, changed, labels, affected)))
    return dict(eligibility=eligibility, nodes=n, nonzero_edges=graph._nnz(), original_seconds=baseline_seconds,
                original_independent_operator_max_error=baseline_error, arms=all_results,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, seconds=perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "prior", "protocol", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--only", action="append")
    torch.set_num_threads(1)
    replay(parser.parse_args(), consumer=analyze, extra_sources=(__file__, materialize.__code__.co_filename))


if __name__ == "__main__":
    main()
