"""Label-free common-footprint and image-registration checks for native windows."""

from dataclasses import dataclass
import hashlib
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from rasterio.crs import CRS
from rasterio.transform import Affine

from .adapter import GRID_NM


@dataclass(frozen=True)
class CommonGrid:
    crs: CRS
    transform: Affine
    shape: tuple[int, int]

    @classmethod
    def from_spec(cls, spec):
        if set(spec) != {"crs", "transform", "shape"}:
            raise ValueError("Common grid requires CRS, affine, and shape")
        crs = CRS.from_user_input(spec["crs"])
        if not crs.is_projected or crs.linear_units_factor[1] != 1:
            raise ValueError("Common grid requires a projected metre CRS")
        values = spec["transform"]
        shape = spec["shape"]
        if (len(values) != 6 or not all(type(x) in (float, int) and math.isfinite(x) for x in values)
                or len(shape) != 2 or any(type(x) is not int or not 1 <= x <= 1024 for x in shape)):
            raise ValueError("Invalid or unbounded common grid")
        transform = Affine(*values)
        _require_north_up(transform)
        return cls(crs, transform, tuple(shape))


def _require_north_up(transform):
    if (not np.isfinite(tuple(transform)[:6]).all() or transform.b != 0 or transform.d != 0
            or transform.a <= 0 or transform.e >= 0):
        raise ValueError("Use a north-up metric crop with preserved native IDs")


def _registration_plan(first, second, spec):
    """Use the nearest selected good band to each predeclared geometry anchor."""
    requested = np.asarray(spec["centers_nm"], dtype=float)
    delta = spec["max_band_delta_nm"]
    if (requested.ndim != 1 or not 1 <= len(requested) <= 16
            or not np.isfinite(requested).all() or np.any(np.diff(requested) <= 0)
            or type(delta) not in (int, float) or not np.isfinite(delta) or delta < 0):
        raise ValueError("Invalid predeclared registration wavelengths or tolerance")
    result = []
    for wavelength in requested:
        selected = []
        for view in (first, second):
            good = np.flatnonzero(view.good_bands)
            if not len(good):
                raise ValueError("Registration has no allowed bands")
            ix = int(good[np.argmin(abs(view.wavelengths_nm[good] - wavelength))])
            selected.append(ix)
        a, b = (float(view.wavelengths_nm[index])
                for view, index in zip((first, second), selected))
        allowed = bool(max(abs(a - wavelength), abs(b - wavelength), abs(a - b)) <= delta)
        result.append({"anchor_nm": float(wavelength), "columns": selected, "actual_nm": [a, b],
                       "sensor_difference_nm": abs(a - b), "within_tolerance": allowed})
    if any(len({row["columns"][side] for row in result}) != len(result) for side in (0, 1)):
        raise ValueError("Geometry registration anchors repeat a native band")
    return result


def _band_support(view):
    """Audit exactly the delivered axis, including unbracketed original centers."""
    axis = np.asarray(view.receipt.get("full_wavelengths_nm", view.wavelengths_nm))
    good = np.asarray(view.receipt.get("full_good_bands", view.good_bands))
    delivered = set(view.receipt.get("native_columns", range(len(axis))))
    items = []
    for center in GRID_NM:
        at = int(np.searchsorted(axis, center))
        supported = False
        indices = []
        if at < len(axis) and axis[at] == center:
            indices = [at]
            supported = bool(good[at])
        elif 0 < at < len(axis):
            indices = [at - 1, at]
            supported = bool(good[indices].all() and axis[at] - axis[at - 1] <= 12)
        supported &= delivered.issuperset(indices)
        items.append({"center_nm": float(center), "kind": (
            "exact" if len(indices) == 1 else "bracket" if indices else "outside"),
            "source_nm": [float(axis[index]) for index in indices], "usable": supported})
    return items


def _axis_weights(source_count, target_count, source_offset, target_offset, source_step, target_step):
    """Exact intersection length as a proportion of a target cell's width."""
    source_edges = source_offset + source_step * np.arange(source_count + 1)
    target_edges = target_offset + target_step * np.arange(target_count + 1)
    overlaps = np.minimum(target_edges[1:, None], source_edges[None, 1:])
    overlaps -= np.maximum(target_edges[:-1, None], source_edges[None, :-1])
    return np.maximum(overlaps, 0) / target_step


def _map_window(view, grid, columns, center_error_limit, role_groups, *, sampling="registration"):
    """Map QA over exact cell intersections and carry original centre pixel IDs."""
    source = view.transform
    if (view.crs != grid.crs or source.b != 0 or source.d != 0 or source.a <= 0 or source.e >= 0):
        from .projected_overlap import map_projected

        return map_projected(view, grid, list(columns), center_error_limit, role_groups, sampling)
    sh, sw = view.valid.shape
    h, w = grid.shape
    if sh * h + sw * w > 4_000_000:
        raise ValueError("Native crop is too large for bounded cell-overlap mapping")
    source, target = view.transform, grid.transform
    weights_x = _axis_weights(sw, w, source.c - target.c, 0, source.a, target.a)
    weights_y = _axis_weights(sh, h, target.f - source.f, 0, -source.e, -target.e)
    coverage = weights_y.sum(axis=1)[:, None] * weights_x.sum(axis=1)
    quality = weights_y @ view.valid.astype(np.float64) @ weights_x.T
    full_geometry = coverage >= 1 - 1e-7
    full_valid = full_geometry & (quality >= 1 - 1e-7)

    cols = (target.c - source.c + target.a * (np.arange(w) + .5)) / source.a
    rows = (target.f - source.f + target.e * (np.arange(h) + .5)) / source.e
    inside = ((rows >= 0) & (rows < sh))[:, None] & ((cols >= 0) & (cols < sw))[None, :]
    ri = np.clip(np.floor(rows), 0, sh - 1).astype(int)
    ci = np.clip(np.floor(cols), 0, sw - 1).astype(int)
    dy = abs(rows - (ri + .5))
    dx = abs(cols - (ci + .5))
    center_error = np.maximum(dy[:, None], dx[None, :])
    ids = view.native_ids[np.ix_(ri, ci)]
    present = inside & (ids >= 0)
    within_tolerance = center_error <= center_error_limit + 1e-7
    eligible = full_valid & present & within_tolerance
    ids = np.where(present, ids, -1)
    crossing_ids = 0
    if role_groups is not None:
        hit_x, hit_y = (weights_x > 1e-7).astype(float), (weights_y > 1e-7).astype(float)
        fit = (hit_y.T @ ((role_groups == 1) & eligible) @ hit_x) > 0
        confirm = (hit_y.T @ ((role_groups == 2) & eligible) @ hit_x) > 0
        fit_ids = view.native_ids[fit & (view.native_ids >= 0)]
        confirm_ids = view.native_ids[confirm & (view.native_ids >= 0)]
        crossing_ids = len(np.intersect1d(fit_ids, confirm_ids))
    rasters = []
    for index in columns:
        values = view.reflectance[index]
        valid_values = view.valid & np.isfinite(values)
        if sampling == "nearest":
            rasters.append(np.where(eligible, values[np.ix_(ri, ci)], np.nan))
            continue
        # A very large finite value must never overflow resampling or gradients.
        magnitude = np.max(np.abs(values), where=valid_values, initial=0)
        scale = magnitude if magnitude else 1
        safe = np.zeros(values.shape, dtype=np.float64)
        np.divide(values, scale, where=valid_values, out=safe)
        averaged = weights_y @ safe @ weights_x.T
        if sampling == "area":
            with np.errstate(over="ignore", invalid="ignore"):
                averaged *= scale
            averaged[~eligible | ~np.isfinite(averaged)] = np.nan
        rasters.append(averaged)
    stats = {"geometry_cells": int(full_geometry.sum()), "qa_cells": int(full_valid.sum()),
             "aligned_cells": int(eligible.sum()), "source_resolution_m": [source.a, -source.e],
             "max_native_center_error_px": float(center_error[eligible].max()) if eligible.any() else None,
             "shared_fit_confirm_native_ids": crossing_ids if role_groups is not None else None}
    return np.asarray(rasters), eligible, ids, stats


def _registration_options(options, shape):
    if set(options) != {"centers_nm", "max_band_delta_nm", "search_radius_px", "tolerance_px",
                       "minimum_overlap", "minimum_score", "peak_margin"}:
        raise ValueError("Unexpected or missing registration policy fields")
    radius, tolerance = options["search_radius_px"], options["tolerance_px"]
    count = options["minimum_overlap"]
    score, margin = options["minimum_score"], options["peak_margin"]
    if (type(radius) is not int or not 2 <= radius <= 16 or min(shape) <= 2 * radius + 2
            or type(tolerance) not in (int, float) or not 0 <= tolerance < radius
            or type(count) is not int or count < 4
            or type(score) not in (int, float) or not 0 <= score <= 1
            or type(margin) not in (int, float) or not 0 < margin <= 1):
        raise ValueError("Invalid registration policy")
    return radius, tolerance, count, score, margin


def _gradients(images, mask):
    """Form finite gradients only on supported neighbourhoods."""
    finite = np.isfinite(images).all(axis=0)
    mask = mask & finite
    safe = np.where(mask[None, :, :], images, 0)
    gradients = np.concatenate(np.gradient(safe, axis=(1, 2)), axis=0)
    supported = np.pad(sliding_window_view(mask, (3, 3)).all(axis=(-1, -2)), 1)
    return gradients, supported


def _registration(reference, moving, valid_a, valid_b, options):
    radius, tolerance, minimum_count, minimum_score, margin = _registration_options(
        options, valid_a.shape)
    source, va = _gradients(reference, valid_a)
    target, vb = _gradients(moving, valid_b)
    side = 2 * radius + 1
    core = np.s_[radius:-radius, radius:-radius]
    support = va[core] & sliding_window_view(vb, (side, side)).all(axis=(-1, -2))
    count = int(support.sum())
    if count < minimum_count:
        return {"status": "insufficient_common_gradient_support", "gradient_cells": count}

    anchor = source[(slice(None),) + core][:, support].ravel()
    anchor = anchor - anchor.mean()
    norm = np.linalg.norm(anchor)
    if norm == 0:
        return {"status": "texture_unresolved", "gradient_cells": count}
    scored = []
    hh, ww = support.shape
    for row in range(side):
        for col in range(side):
            signal = target[:, row:row+hh, col:col+ww][:, support].ravel()
            signal = signal - signal.mean()
            length = np.linalg.norm(signal)
            if length:
                scored.append((float(anchor @ signal / (norm * length)), row - radius, col - radius))
    if not scored:
        return {"status": "texture_unresolved", "gradient_cells": count}
    best, dy, dx = max(scored)
    others = [score for score, row, col in scored if max(abs(row - dy), abs(col - dx)) > 1]
    other = max(others, default=None)
    if best < minimum_score or other is None or best - other < margin:
        status = "ambiguous_peak"
    elif max(abs(dy), abs(dx)) == radius:
        status = "search_boundary"
    elif max(abs(dy), abs(dx)) > tolerance:
        status = "offset_exceeds_tolerance"
    else:
        status = "within_tolerance"
    return {"status": status, "gradient_cells": count, "target_offset_row_col": [dy, dx],
            "peak_score": best, "independent_peak_score": other,
            "zero_offset_score": next((score for score, row, col in scored if row == col == 0), None)}


def _spatial_roles(spec, shape):
    if spec is None:
        return None, None
    if not isinstance(spec, list) or not spec:
        raise ValueError("Spatial roles require predeclared disjoint index rectangles")
    units = np.zeros(shape, dtype=np.int64)
    groups = np.zeros(shape, dtype=np.uint8)
    identities = set()
    for index, entry in enumerate(spec, 1):
        if set(entry) != {"unit", "role", "bounds"} or entry["role"] not in {"fit", "confirm", "geometry"}:
            raise ValueError("Invalid spatial role rectangle")
        name, bounds = entry["unit"], entry["bounds"]
        if not isinstance(name, str) or not name or name in identities:
            raise ValueError("Unique named parent units are required")
        if len(bounds) != 4 or any(type(x) is not int for x in bounds):
            raise ValueError("Role bounds must contain four integers")
        r0, c0, r1, c1 = bounds
        if not (0 <= r0 < r1 <= shape[0] and 0 <= c0 < c1 <= shape[1]):
            raise ValueError("Role bounds leave the comparison grid")
        area = units[r0:r1, c0:c1]
        if area.any():
            raise ValueError("Spatial role rectangles overlap")
        area[:] = index
        groups[r0:r1, c0:c1] = {"fit": 1, "confirm": 2, "geometry": 0}[entry["role"]]
        identities.add(name)
    return units, groups


def _eligible_centres(pair, ids_a, ids_b, side, units):
    radius = side // 2
    if side == 1:
        complete = pair.copy()
    else:
        complete = np.pad(sliding_window_view(pair, (side, side)).all(axis=(-1, -2)), radius)
    same_unit = np.ones_like(pair)
    if units is not None:
        region = sliding_window_view(units, (side, side))
        local = (region == region[..., radius, radius, None, None]).all(axis=(-1, -2))
        same_unit = np.pad(local, radius) & (units > 0)
    admitted = complete & same_unit
    seen_left, seen_right, kept = set(), set(), []
    for y, x in zip(*np.nonzero(admitted)):
        left, right = int(ids_a[y, x]), int(ids_b[y, x])
        if left in seen_left or right in seen_right:
            continue
        seen_left.add(left)
        seen_right.add(right)
        kept.append((int(y), int(x), left, right))
    return complete, admitted, kept


def inspect_pair(first, second, spec, *, provider_quality):
    """Return the receipt and the ordered, native-ID-deduplicated centres."""
    fields = {"grid", "max_day_gap", "max_center_error_px", "window_side", "registration"}
    if not fields <= set(spec) or set(spec) - fields - {"roles"}:
        raise ValueError("Unexpected or missing geometry policy fields")
    if first.sensor == second.sensor:
        raise ValueError("Pair requires two distinct sensor identities")
    grid = CommonGrid.from_spec(spec["grid"])
    day_limit, center_limit, side = (spec[k] for k in ("max_day_gap", "max_center_error_px", "window_side"))
    if (type(day_limit) not in (int, float) or not 0 <= day_limit < math.inf
            or type(center_limit) not in (int, float) or not 0 <= center_limit <= .5
            or type(side) is not int or side < 1 or side % 2 != 1 or side > min(grid.shape)):
        raise ValueError("Invalid acquisition or footprint policy")
    registration = spec["registration"]
    _registration_options(registration, grid.shape)
    plan = _registration_plan(first, second, registration)
    comparable = [row["columns"] for row in plan if row["within_tolerance"]]
    units, role_groups = _spatial_roles(spec.get("roles"), grid.shape)
    a, qa, ids_a, stats_a = _map_window(first, grid, [col[0] for col in comparable], center_limit, role_groups)
    b, qb, ids_b, stats_b = _map_window(second, grid, [col[1] for col in comparable], center_limit, role_groups)
    result = (_registration(a, b, qa, qb, registration) if comparable
              else {"status": "no_comparable_registration_bands"})
    common = qa & qb
    complete, role_complete, centres = _eligible_centres(common, ids_a, ids_b, side, units)
    role_counts = None
    if role_groups is not None:
        groups_kept = [int(role_groups[y, x]) for y, x, _, _ in centres]
        role_counts = {"fit": groups_kept.count(1), "confirm": groups_kept.count(2),
                       "geometry": groups_kept.count(0)}
    bands = [_band_support(first), _band_support(second)]
    shared_centres = [a["center_nm"] for a, b in zip(*bands) if a["usable"] and b["usable"]]
    precise_time = all(view.receipt["acquisition_precision"] == "instant" for view in (first, second))
    date_gap = abs((first.acquired_utc.date() - second.acquired_utc.date()).days)
    gap = abs(first.acquired_utc - second.acquired_utc).total_seconds() / 86400 if precise_time else None
    failures = []
    for failed, name in (
        (not provider_quality, "provider_quality_incomplete"),
        ((gap if precise_time else date_gap) > day_limit, "acquisition_gap_exceeded"),
        (result["status"] != "within_tolerance", "registration_unresolved_or_offset"),
        (len(shared_centres) != len(GRID_NM), "fixed_axis_incomplete"),
        (role_counts is None, "no_spatial_role_release"),
        (role_counts is not None and not role_counts["confirm"], "no_complete_confirmation_centres"),
        (any(stats["shared_fit_confirm_native_ids"] for stats in (stats_a, stats_b)), "cross_role_native_support"),
        (not centres, "no_complete_distinct_centres"),
    ):
        if failed:
            failures.append(name)
    footprint = np.asarray(centres, dtype="<i8").reshape((-1, 4))
    return {
        "grid": {"crs": grid.crs.to_string(), "transform": list(grid.transform)[:6], "shape": list(grid.shape)},
        "sensor_grids": [stats_a, stats_b], "acquisition_gap_days": gap,
        "acquisition_calendar_gap_days": date_gap, "acquisition_gap_basis": "instant" if precise_time else "day",
        "maximum_day_gap": day_limit,
        "registration": {**result, "bands": plan, "applied_to_geometry": False},
        "fixed_axis_support": bands, "fixed_axis_common_centers_nm": shared_centres,
        "fixed_axis_scope": "delivered centres only; full native axes must be bound before evaluation",
        "common_cells_before_registration": int(common.sum()),
        "complete_windows_before_roles": int(complete.sum()),
        "role_local_windows_before_deduplication": int(role_complete.sum()),
        "distinct_native_center_pairs": len(centres),
        "deduplication_method": "row_major_greedy_unique_center_ids",
        "distinct_centres_by_role": role_counts,
        "diagnostic_role_units": len({int(units[y, x]) for y, x, _, _ in centres}) if units is not None else None,
        "footprint_sha256": hashlib.sha256(footprint.tobytes()).hexdigest(),
        "registration_and_input_prechecks": "blocked" if failures else "passed",
        "blockers": failures, "independent_confirmation_units": 0,
    }, centres


def assess_pair(first, second, spec, *, provider_quality):
    """Freeze the declared grid and report geometry without changing or scoring pixels."""
    return inspect_pair(first, second, spec, provider_quality=provider_quality)[0]
