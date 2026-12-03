"""Map rotated or cross-CRS source footprints onto a frozen metre grid."""

import numpy as np
from rasterio.errors import RasterioError
from rasterio.warp import transform


AREA_TOLERANCE = 1e-7


def _xy(source, target, x, y):
    if source == target:
        return np.asarray(x), np.asarray(y)
    try:
        xx, yy = transform(source, target, x.ravel(), y.ravel())
    except RasterioError as error:
        raise ValueError("Source or target pixel cannot be reprojected") from error
    if not np.isfinite(xx).all() or not np.isfinite(yy).all():
        raise ValueError("Source or target pixel cannot be reprojected")
    return np.asarray(xx).reshape(x.shape), np.asarray(yy).reshape(y.shape)


def _footprints(view, grid, row, col, subdivisions):
    """Project edges sampled at the same positions on each neighboring cell."""
    import shapely

    fraction = np.arange(subdivisions) / subdivisions
    px = np.concatenate((fraction, 1 + 0 * fraction, 1 - fraction, 0 * fraction))
    py = np.concatenate((0 * fraction, fraction, 1 + 0 * fraction, 1 - fraction))
    x, y = view.transform * (col[:, None] + px, row[:, None] + py)
    xx, yy = _xy(view.crs, grid.crs, x, y)
    # The corner-origin translation also keeps intersection arithmetic local.
    points = np.stack((xx - grid.transform.c, yy - grid.transform.f), axis=-1)
    polygons = shapely.polygons(points)
    if not shapely.is_valid(polygons).all() or np.any(shapely.area(polygons) <= 0):
        raise ValueError("Reprojected source footprints fold or collapse")
    return polygons


def _geometry(source, target, raw_rows, raw_cols, n, crossed):
    import shapely

    if crossed:
        # Refuse when a half-step refinement moves an edge enough to affect the
        # declared whole-cell area tolerance. Refine up to 32 segments per edge
        # so real ~60 m geographic products (e.g. EMIT EPSG:4326 -> EPSG:5070)
        # satisfy the local-chip tolerance while truly curved coarse cells fail.
        allowance = min(target.transform.a, -target.transform.e) * AREA_TOLERANCE / 8
        first = _footprints(source, target, raw_rows, raw_cols, 4)
        result = None
        for subdivisions in (8, 16, 32):
            refined = _footprints(source, target, raw_rows, raw_cols, subdivisions)
            if (shapely.hausdorff_distance(first, refined) <= allowance).all():
                result = refined
                break
            first = refined
        if result is None:
            raise ValueError("Source edge curvature exceeds the frozen whole-cell tolerance")
    else:
        result = _footprints(source, target, raw_rows, raw_cols, 1)
    return result, shapely.STRtree(result), n


def map_projected(view, grid, columns, center_error_limit, role_groups, sampling):
    """Cover each target cell by local projected source polygons and retain source IDs."""
    import shapely

    sh, sw = view.valid.shape
    h, w = grid.shape
    if sh * sw + h * w > 1_000_000:
        raise ValueError("Projected footprint mapping requires a smaller bounded chip")
    target_rows, target_cols = np.indices(grid.shape)
    x, y = grid.transform * (target_cols + .5, target_rows + .5)
    x_source, y_source = _xy(grid.crs, view.crs, x, y)
    cols, rows = ~view.transform * (x_source, y_source)
    inside = (rows >= 0) & (rows < sh) & (cols >= 0) & (cols < sw)
    ri = np.floor(np.clip(rows, 0, sh - 1)).astype(int)
    ci = np.floor(np.clip(cols, 0, sw - 1)).astype(int)
    error = np.maximum(abs(rows - (ri + .5)), abs(cols - (ci + .5)))
    ids = np.where(inside, view.native_ids[ri, ci], -1)

    raw_rows, raw_cols = np.indices(view.valid.shape).reshape(2, -1)
    crossed = view.crs != grid.crs
    source_polygons, index, n = _geometry(view, grid, raw_rows, raw_cols, h * w, crossed)
    dx, dy = grid.transform.a, -grid.transform.e
    x_min, y_top = target_cols.ravel() * dx, -target_rows.ravel() * dy
    full = np.zeros(n, dtype=bool)
    good = np.zeros(n, dtype=bool)
    eligible = np.zeros(n, dtype=bool)
    rasters = np.zeros((len(columns), n), dtype=np.float64)
    touches = {1: set(), 2: set()}
    science = view.reflectance[columns].reshape(len(columns), sh * sw)
    science_valid = view.valid.ravel()[None, :] & np.isfinite(science)
    scales = np.max(np.abs(science), axis=1, where=science_valid, initial=0)
    scales[scales == 0] = 1
    normalized = np.zeros_like(science)
    np.divide(science, scales[:, None], where=science_valid, out=normalized)
    centres_pass = ((ids >= 0) & (error <= center_error_limit + AREA_TOLERANCE)).ravel()
    for start in range(0, n, 128):
        block = slice(start, min(start + 128, n))
        target_polygons = shapely.box(x_min[block], y_top[block] - dy, x_min[block] + dx, y_top[block])
        target_index, raw_index = index.query(target_polygons, predicate="intersects")
        area = shapely.area(shapely.intersection(
            target_polygons[target_index], source_polygons[raw_index])) / (dx * dy)
        hits = area > 0
        target_index, raw_index, area = target_index[hits], raw_index[hits], area[hits]
        sums = np.bincount(target_index, weights=area, minlength=len(target_polygons))
        good_area = area * view.valid.ravel()[raw_index]
        usable_area = np.bincount(target_index, weights=good_area, minlength=len(target_polygons))
        if np.any(sums > 1 + AREA_TOLERANCE):
            raise ValueError("Reprojected source cells overlap beyond the frozen tolerance")
        full[block] = sums >= 1 - AREA_TOLERANCE
        good[block] = full[block] & (usable_area >= 1 - AREA_TOLERANCE)
        eligible[block] = good[block] & centres_pass[block]
        if role_groups is not None:
            target_roles = role_groups.ravel()[block][target_index]
            native = view.native_ids.ravel()[raw_index]
            for role in touches:
                crossing = (eligible[block][target_index] & (target_roles == role)
                            & (native >= 0) & (area > AREA_TOLERANCE))
                touches[role].update(native[crossing].tolist())
        if sampling != "nearest":
            for band, values in enumerate(normalized):
                rasters[band, block] = np.bincount(
                    target_index, weights=area * values[raw_index], minlength=len(target_polygons))
    eligible = eligible.reshape(grid.shape)
    if sampling == "nearest":
        rasters = np.where(eligible[None, :, :], view.reflectance[columns][:, ri, ci], np.nan)
    else:
        if sampling == "area":
            with np.errstate(over="ignore", invalid="ignore"):
                rasters *= scales[:, None]
            rasters[:, ~eligible.ravel()] = np.nan
            rasters[~np.isfinite(rasters)] = np.nan
        rasters = rasters.reshape((len(columns), *grid.shape))
    source_resolution = None if crossed else [
        float(np.hypot(view.transform.a, view.transform.d)),
        float(np.hypot(view.transform.b, view.transform.e)),
    ]
    return rasters, eligible, ids, {
        "geometry_cells": int(full.sum()), "qa_cells": int(good.sum()), "aligned_cells": int(eligible.sum()),
        "source_resolution_m": source_resolution,
        "source_affine_step_in_crs_units": [
            float(np.hypot(view.transform.a, view.transform.d)),
            float(np.hypot(view.transform.b, view.transform.e)),
        ],
        "overlap_method": "local_reprojected_densified_footprints" if crossed else "rotated_affine_footprints",
        "max_native_center_error_px": float(error[eligible].max()) if eligible.any() else None,
        "shared_fit_confirm_native_ids": len(touches[1] & touches[2]) if role_groups is not None else None,
    }
