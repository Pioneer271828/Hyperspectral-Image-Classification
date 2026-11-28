"""Fixed stage-two donor replacement at released development points only."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import torch

from model.region_pixel_alignment import broadcast_regions
from research_runtime import tensor_hash
from transfer.g3_training import state_hash
from transfer.native_released_points import HEADS
from transfer.native_scale_observation import forward


ARMS = ("original", "reachable", "unreachable", "closed_original", "closed_replacement", "local_sham")
CONTRASTS = {"reachable": "original", "unreachable": "original",
             "closed_replacement": "closed_original", "local_sham": "original"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Capture:
    q: torch.Tensor
    regions: torch.Tensor
    a2: torch.Tensor
    cnn: torch.Tensor
    logits: torch.Tensor


@torch.no_grad()
def capture(model, actual, producer, graph_scale):
    backbone = model.backbone
    require(not any(m.training for m in model.modules()) and all(not p.requires_grad for p in model.parameters()),
            "Read-only intervention requires a frozen evaluation model")
    ledger = {}

    def observe(callback, key, argument=False):
        def wrapped(*args, **kwargs):
            require(key not in ledger, f"Unexpected multiple native calls at {key}")
            result = callback(*args, **kwargs)
            ledger[key] = args if argument else result
            return result
        return wrapped

    scene = actual.dataset
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(backbone, "forward_stages",
            new=observe(backbone.forward_stages, "stage_inputs", True)))
        hooks.enter_context(patch.object(backbone, "graph_stage2",
            new=observe(backbone.graph_stage2, "stage2_inputs", True)))
        hooks.enter_context(patch.object(backbone, "cnn_stage2",
            new=observe(backbone.cnn_stage2, "cnn_output")))
        for key, head in zip(HEADS, (model.heads, model.hgnn_heads, model.cnn_heads), strict=True):
            hooks.callback(head[scene].register_forward_hook(
                lambda _mod, _args, out, key=key: ledger.__setitem__(key, out.detach())).remove)
        out, _ = forward(model, actual, producer, "devval", graph_scale=graph_scale)
    require(set(ledger) == {*HEADS, "stage_inputs", "stage2_inputs", "cnn_output"},
            "The original model lacks one coupled native stage")
    q = ledger["stage_inputs"][2].coalesce()
    x, adjacency = ledger["stage2_inputs"][:2]
    require(q.shape == (actual.receipt["pixels"], len(x))
            and adjacency.shape == (len(x), len(x)) and len(x) > 0,
            "Multi-range or foreign stage-two dimensions are outside this assay")
    frozen = Capture(q, x, adjacency.coalesce(), ledger["cnn_output"],
                     torch.stack([ledger[key] for key in HEADS]))
    require(all(torch.equal(z, out[index]) for index, z in enumerate(frozen.logits.softmax(-1))),
            "Native classifier hooks and returned probabilities disagree")
    replay = render(model, scene, frozen, x, frozen.a2)
    require(torch.equal(replay, frozen.logits), "Fixed-input native replay changed original three-head logits")
    return frozen


@torch.no_grad()
def render(model, scene, frozen, features, graph):
    backbone = model.backbone
    regional = backbone.graph_stage2(features, graph, scene)
    displayed = broadcast_regions(frozen.q, regional)
    fused = backbone.fuse_features(frozen.cnn, displayed)
    return torch.stack(model.predict_features(scene, fused, displayed, frozen.cnn, return_logits=True))


def graph_geometry(frozen, shape):
    q = frozen.q.to_dense().numpy()
    a = frozen.a2.to_dense().numpy() > 0
    require(np.isfinite(q).all() and (q >= 0).all() and (q.sum(1) > 0).all(), "Malformed native Q")
    hard = q.argmax(1).reshape(shape)
    footprints = [np.argwhere(hard == i) for i in range(q.shape[1])]
    sizes = np.asarray([len(view) for view in footprints])
    centers = np.stack([view.mean(0) if len(view) else np.array([np.nan, np.nan]) for view in footprints])
    return q, a, hard, footprints, sizes, centers


def match(cell, shape, geometry, rule):
    q, a, hard, footprints, sizes, centers = geometry
    pixel = np.asarray(divmod(cell, shape[1]))
    target = q[cell] > 0
    exposure = a[target].any(0)
    # The reachability test uses all positive Q assignments. Dominant footprints are geometric only.
    distance = np.linalg.norm(centers - pixel, axis=-1)
    eligible = [i for i, footprint in enumerate(footprints) if len(footprint)
                and not target[i] and distance[i] >= rule["minimum_source_centroid_distance_pixels"]
                and np.abs(footprint - pixel).max(1).min() >= rule["minimum_dominant_footprint_clearance_chebyshev"]]
    near = [i for i in eligible if exposure[i]]
    none = [i for i in eligible if not exposure[i]]
    if not near or not none:
        return dict(reason="no_reachable_far_region" if not near else "no_unreachable_far_region",
                    reachable_candidates=len(near), unreachable_candidates=len(none))
    width = rule["distance_band_width_pixels"]
    limit = rule["maximum_dominant_area_ratio"]
    donor_gap = rule["maximum_gap_between_source_to_donor_distances_pixels"]
    choices = []
    for first in near:
        for other in none:
            if int(distance[first]//width) != int(distance[other]//width):
                continue
            for donor in eligible:
                if donor in (first, other):
                    continue
                counts = [int(sizes[i]) for i in (first, other, donor)]
                if max(counts) / min(counts) > limit:
                    continue
                gap = abs(np.linalg.norm(centers[first]-centers[donor]) -
                          np.linalg.norm(centers[other]-centers[donor]))
                if gap <= donor_gap:
                    choices.append((abs(distance[first]-distance[other]), max(counts)/min(counts),
                                    first, other, donor, gap))
    if not choices:
        return dict(reason="no_size_and_distance_matched_donor",
                    reachable_candidates=len(near), unreachable_candidates=len(none))
    mismatch, ratio, first, other, donor, gap = min(choices)
    return dict(reason="qualified", reachable_candidates=len(near), unreachable_candidates=len(none),
                regions=[first, other, donor], target_regions=np.flatnonzero(target).tolist(),
                local=int(hard.flat[cell]), distance_mismatch=float(mismatch), area_ratio=ratio,
                donor_distance_mismatch=float(gap))


def classify_support(cells, labels, hard):
    known = defaultdict(Counter)
    for cell, label in zip(cells, labels, strict=True):
        known[int(hard.flat[cell])][int(label)] += 1
    return dict(known)


def substitute(features, source, donor):
    values = features.clone()
    values[source] = features[donor]
    return values


def closed_support(a2, source, target):
    row, sender = a2.indices()
    target_ids = torch.tensor(target, dtype=row.dtype)
    keep = ~((sender == source) & torch.isin(row, target_ids))
    require((~keep).any() and torch.equal(row[~keep] == source, torch.zeros_like(row[~keep], dtype=torch.bool)),
            "No registered non-self messages to close")
    return torch.sparse_coo_tensor(a2.indices()[:, keep], a2.values()[keep], a2.shape, is_coalesced=True)


@torch.no_grad()
def intervention(model, scene, frozen, cell, plan, tolerance):
    rp, off, donor = plan["regions"]
    local = plan["local"]
    closed = closed_support(frozen.a2, rp, plan["target_regions"])
    pos = substitute(frozen.regions, rp, donor)
    neg = substitute(frozen.regions, off, donor)
    rows = {
        "original": frozen.logits[:, cell],
        "reachable": render(model, scene, frozen, pos, frozen.a2)[:, cell],
        "unreachable": render(model, scene, frozen, neg, frozen.a2)[:, cell],
        "closed_original": render(model, scene, frozen, frozen.regions, closed)[:, cell],
        "closed_replacement": render(model, scene, frozen, pos, closed)[:, cell],
        "local_sham": render(model, scene, frozen, substitute(frozen.regions, local, local), frozen.a2)[:, cell],
    }
    before = rows["original"][HEADS.index("cnn")]
    require(all(torch.equal(value[HEADS.index("cnn")], before) for value in rows.values()),
            "Stage-two intervention leaked into the CNN output")
    errors = {name: float((rows[name] - rows[CONTRASTS[name]]).abs().max())
              for name in ("unreachable", "closed_replacement", "local_sham")}
    require(max(errors.values()) <= tolerance and errors["local_sham"] == 0, "Negative arm changed logits")
    return {key: value.tolist() for key, value in rows.items()}, errors, dict(
        reachable=float((pos[rp] - frozen.regions[rp]).square().mean().sqrt()),
        unreachable=float((neg[off] - frozen.regions[off]).square().mean().sqrt()),
        closed_edges=int(frozen.a2._nnz() - closed._nnz()))


def fingerprint(model, frozen):
    def sparse(value):
        return dict(indices=tensor_hash(value.indices()), values=tensor_hash(value.values()))
    return dict(weights=state_hash(model), q=sparse(frozen.q), a2=sparse(frozen.a2),
                regions=tensor_hash(frozen.regions), cnn=tensor_hash(frozen.cnn),
                original=tensor_hash(frozen.logits))
