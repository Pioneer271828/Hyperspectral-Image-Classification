"""Shared-grid reflectance adapter and frozen C8 centroid for the proposed NEON/EMIT pair."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_c_real_baselines"))
from features import transform
from metrics import measures
from models import centroid, predict, sigmoid

GRID_NM = np.arange(450., 1001., 25.)
BANDS = {"NEON": 426, "EMIT": 285}
CLASSES = {41: 0, 42: 0, 43: 0, 52: 1, 71: 1}


def common_label(codes):
    """Accept a cell only when all intersecting reference areas map to one group."""
    mapped = {CLASSES.get(code) for code in codes}
    if len(mapped) == 1 and None not in mapped:
        return mapped.pop()
    return None


def spectral_indices(sensor, wavelengths_nm, good):
    """Find exact bands or valid consecutive bracketing pairs in the delivered axis."""
    centers = np.asarray(wavelengths_nm, dtype=np.float64)
    good = np.asarray(good)
    if (centers.shape != (BANDS[sensor],) or good.shape != centers.shape or
        good.dtype != bool or not np.isfinite(centers).all() or
        np.any(np.diff(centers) <= 0)):
        raise ValueError("Expected complete ordered native wavelength and quality vectors")
    right = np.searchsorted(centers, GRID_NM)
    if np.any(right == len(centers)):
        raise ValueError("Grid extrapolation")
    exact = centers[right] == GRID_NM
    left = right - (~exact).astype(int)
    if np.any(left < 0):
        raise ValueError("Grid extrapolation")
    width = centers[right] - centers[left]
    if np.any(width > 12) or not np.all(good[left] & good[right]):
        raise ValueError("Grid crosses a missing, bad, or oversized band interval")
    fraction = (GRID_NM - centers[left]) / np.where(exact, 1., width)
    return left, right, fraction


def extract_windows(cube, qa, permitted, centers):
    """Extract complete windows from an already aligned C,H,W product."""
    x, qa, permitted = map(np.asarray, (cube, qa, permitted))
    if (x.ndim != 3 or qa.shape != x.shape[1:] or permitted.shape != qa.shape
        or qa.dtype != bool or permitted.dtype != bool or not centers):
        raise ValueError("Expected aligned spectral, quality and role masks")
    usable = qa & permitted
    windows = []
    for row, col in centers:
        if not (3 <= row < x.shape[1] - 3 and 3 <= col < x.shape[2] - 3):
            raise ValueError("Window crosses the observation grid boundary")
        region = np.s_[row-3:row+4, col-3:col+4]
        if not usable[region].all():
            raise ValueError("Window crosses a role or quality boundary")
        windows.append(x[(slice(None),) + region])
    return np.stack(windows), np.ones((len(centers), 7, 7), dtype=bool)


def describe(sensor, patches, usable, wavelengths_nm, good, *, divisor, fill, native_columns=None):
    """Compute fixed descriptors from extracted C,H,W windows on the same metric grid.

    The caller binds the common cell footprints, QA and nodata before extraction.
    NEON integer samples are divided by the product's recorded divisor. EMIT
    samples enter as unpacked fractions. Fractional source windows may contain
    area-weighted NEON integer units before division.
    """
    left, right, fraction = spectral_indices(sensor, wavelengths_nm, good)
    count = BANDS[sensor]
    if native_columns is not None:
        native_columns = np.asarray(native_columns)
        if (native_columns.ndim != 1 or not len(native_columns) or native_columns.dtype.kind not in "iu"
                or np.any(native_columns < 0) or np.any(native_columns >= count)
                or np.any(np.diff(native_columns.astype(np.int64)) <= 0)):
            raise ValueError("Expected distinct ordered original columns")
        lookup = np.full(count, -1, dtype=int)
        lookup[native_columns] = np.arange(len(native_columns))
        left, right = lookup[left], lookup[right]
        if np.any(left < 0) or np.any(right < 0):
            raise ValueError("A required native interpolation column was not delivered")
        count = len(native_columns)
    x = np.asarray(patches)
    valid = np.asarray(usable)
    if (x.ndim != 4 or not len(x) or x.shape[1:] != (count, 7, 7) or
        valid.shape != (len(x), 7, 7) or valid.dtype != bool or not valid.all() or
        not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x)):
        raise ValueError("Every fixed window requires complete geometric and QA coverage")
    if not np.isfinite(divisor) or divisor <= 0 or (sensor == "EMIT" and divisor != 1):
        raise ValueError("Unexpected reflectance encoding")
    lo, hi = x[:, left].astype(np.float64), x[:, right].astype(np.float64)
    if (not np.isfinite(lo).all() or not np.isfinite(hi).all() or
        np.any(lo == fill) or np.any(hi == fill)):
        raise ValueError("Nonfinite or fill values in selected native bands")
    weight = fraction[None, :, None, None]
    return transform((lo + (hi - lo) * weight) / divisor)


def freeze_centroid(source_features, source_truth):
    """Fit the unchanged C8 reference from released source fitting data only."""
    if set(np.asarray(source_truth).tolist()) != {0, 1}:
        raise ValueError("Source fitting requires both confirmed classes")
    model = centroid(source_features, source_truth)
    return {"kind": "centroid", "theta": model["theta"], "optimizer_updates": 0}


def paired_scores(model, views, records):
    """Score aligned views against separately released cell labels in frozen order."""
    if (model["kind"] != "centroid" or model["optimizer_updates"] != 0 or
        not np.isfinite(model["theta"]).all()):
        raise ValueError("Expected a frozen finite C8 centroid")
    ids = [record["id"] for record in records]
    if set(views) != set(BANDS):
        raise ValueError("Both frozen sensor views required")
    predictions = {}
    for sensor in BANDS:
        view = views[sensor]
        if view["ids"] != ids or len(view["features"]) != len(ids):
            raise ValueError("Each sensor must predict every registered cell in frozen order")
        logits, probability, pred = predict(model, view["features"])
        predictions[sensor] = {"ids": ids, "logits": logits,
                               "probabilities": probability, "classes": pred}
    return score_predictions(predictions, records)


def score_predictions(predictions, records):
    """Apply the original paired metrics to sealed, ordered outputs."""
    ids = [record["id"] for record in records]
    units = [record["unit"] for record in records]
    truth = np.array([record["truth"] for record in records])
    if (not ids or len(set(ids)) != len(ids) or any(not x for x in ids + units) or
        set(truth.tolist()) != {0, 1} or set(predictions) != set(BANDS)):
        raise ValueError("Unique paired cells, declared spatial units, and both classes required")
    summaries, correct = {}, {}
    for sensor in BANDS:
        view = predictions[sensor]
        if view["ids"] != ids:
            raise ValueError("Each sensor must predict every registered cell in frozen order")
        logits, probability, pred = (np.asarray(view[key]) for key in ("logits", "probabilities", "classes"))
        summaries[sensor] = measures(truth, logits, probability, pred)
        correct[sensor] = pred == truth
    a, b = correct["EMIT"], correct["NEON"]
    difference = a.astype(int) - b.astype(int)
    units_array = np.array(units)
    by_unit = []
    for unit in dict.fromkeys(units):
        mask = units_array == unit
        by_unit.append({"cells": int(mask.sum()), "OA_delta_pp": float(100 * difference[mask].mean())})
    return {
        "direction": "EMIT minus NEON on the same target cells",
        "summary": summaries,
        "EMIT_only_correct": int((a & ~b).sum()),
        "NEON_only_correct": int((b & ~a).sum()),
        "cell_OA_delta_pp": float(100 * difference.mean()),
        "class_OA_delta_pp": [float(100 * difference[truth == c].mean()) for c in (0, 1)],
        "NLL_delta": summaries["EMIT"]["NLL"] - summaries["NEON"]["NLL"],
        "eligible_cells": len(ids),
        "spatial_units": len(by_unit),
        "units_by_class": [len(set(units_array[truth == c])) for c in (0, 1)],
        "equal_unit_OA_delta_pp": float(np.mean([row["OA_delta_pp"] for row in by_unit])),
        "by_unit": by_unit,
    }
