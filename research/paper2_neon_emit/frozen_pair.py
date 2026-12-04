"""Freeze NIWO-style source-only C8 predictions, then score a separately released query."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .adapter import (
    BANDS, describe, extract_windows, freeze_centroid, predict, score_predictions, sigmoid, spectral_indices,
)
from .custody import verify_release
from .geometry_cli import load_views
from .native_window import read_native_window
from .paired_geometry import CommonGrid, _map_window, _spatial_roles, inspect_pair


KINDS = {"controlled_fixture", "custody_release"}


def _keys(payload, expected, what):
    if not isinstance(payload, dict) or set(payload) != set(expected.split()):
        raise ValueError(f"Invalid {what} fields")


def _string(value, what):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {what}")
    return value


def _bound_json(path, sha256):
    raw = Path(path).read_bytes()
    if not isinstance(sha256, str) or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch for {Path(path).name}")
    return json.loads(raw)


def _asset(root, reference):
    _keys(reference, "path sha256", "JSON asset")
    given = Path(reference["path"])
    if given.is_absolute() or ".." in given.parts:
        raise ValueError("JSON asset must be relative to its authorized root")
    path = (root / given).resolve(strict=True)
    if root not in path.parents or not path.is_file():
        raise ValueError("JSON asset escapes its authorized root")
    return path


def _proof(root, reference):
    return _bound_json(_asset(root, reference), reference["sha256"])


def _bootstrap_options(options):
    _keys(options, "draws seed", "resampling policy")
    draws, seed = options["draws"], options["seed"]
    if type(draws) is not int or not 2 <= draws <= 100_000 or type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Expected a bounded, preregistered unit resampling policy")
    return draws, seed


def _points(items, *, training):
    if not isinstance(items, list) or not items:
        raise ValueError("Fitting and confirmation require registered centres")
    point_fields = "id unit row col truth" if training else "id unit row col"
    identities, coords = set(), set()
    for item in items:
        _keys(item, point_fields, "centre")
        identifier = _string(item["id"], "cell identity")
        _string(item["unit"], "geographic unit identity")
        point = item["row"], item["col"]
        if identifier in identities or point in coords or any(type(x) is not int or x < 0 for x in point):
            raise ValueError("Bound cell IDs and row/column identities must be unique")
        if training and (type(item["truth"]) is not int or item["truth"] not in (0, 1)):
            raise ValueError("Source fitting requires the frozen binary C8 semantics")
        identities.add(identifier)
        coords.add(point)
    return items


def _same_role(items, roles, role, grid):
    units, _ = _spatial_roles(roles, grid.shape)
    if units is None:
        raise ValueError("Missing frozen geographic roles")
    named = {(entry["unit"], entry["role"]): k for k, entry in enumerate(roles, 1)}
    for item in items:
        key = (item["unit"], role)
        row, col = item["row"], item["col"]
        if (key not in named or not (3 <= row < grid.shape[0] - 3 and 3 <= col < grid.shape[1] - 3)
                or not (units[row - 3:row + 4, col - 3:col + 4] == named[key]).all()):
            raise ValueError("An entire 7x7 window must stay in its named geographic role")


def _grids_disjoint(a, b):
    def edges(grid):
        xmin, ymax = grid.transform * (0, 0)
        xmax, ymin = grid.transform * (grid.shape[1], grid.shape[0])
        return xmin, ymin, xmax, ymax
    x0, y0, x1, y1 = edges(a)
    u0, v0, u1, v1 = edges(b)
    return x1 <= u0 or u1 <= x0 or y1 <= v0 or v1 <= y0


def _features(view, grid, axis, items, tolerance):
    _keys(axis, "wavelengths_nm good_bands native_columns", "full native axis")
    wave = np.asarray(axis["wavelengths_nm"], dtype=float)
    good = np.asarray(axis["good_bands"])
    columns = np.asarray(axis["native_columns"])
    if "full_wavelengths_nm" in view.receipt and (
            not np.array_equal(wave, view.receipt["full_wavelengths_nm"])
            or not np.array_equal(good, view.receipt["full_good_bands"])
            or not np.array_equal(columns, view.receipt["native_columns"])):
        raise ValueError("Evaluation spectral contract differs from the embedded full native axis")
    lo, hi, _ = spectral_indices(view.sensor, wave, good)
    if (columns.ndim != 1 or columns.dtype.kind not in "iu" or len(columns) != len(view.wavelengths_nm)
            or np.any(columns < 0) or np.any(columns >= len(wave))
            or np.any(np.diff(columns.astype(np.int64)) <= 0)
            or not np.array_equal(view.wavelengths_nm, wave[columns])
            or not np.array_equal(view.good_bands, good[columns])):
        raise ValueError("Delivered columns do not reproduce the registered native axis")
    required = np.union1d(lo, hi)
    positions = {int(n): i for i, n in enumerate(columns)}
    if not set(required) <= positions.keys():
        raise ValueError("Original spectral brackets are missing from the delivered crop")
    selected = [positions[int(n)] for n in required]
    sampling = "area" if view.sensor == "NEON" else "nearest"
    mapped, qa, ids, _ = _map_window(view, grid, selected, tolerance, None, sampling=sampling)
    indices = [(item["row"], item["col"]) for item in items]
    native_ids = [int(ids[y, x]) for y, x in indices]
    if min(native_ids) < 0 or len(set(native_ids)) != len(native_ids):
        raise ValueError("A registered centre repeats a native pixel")
    patches, support = extract_windows(mapped, qa, np.ones_like(qa), indices)
    try:
        with np.errstate(over="raise", invalid="raise"):
            return describe(view.sensor, patches, support, wave, good, divisor=1, fill=np.nan,
                            native_columns=required)
    except FloatingPointError as error:
        raise ValueError("Nonrepresentable reflectance in the frozen descriptor") from error


def freeze(root, manifest_path, manifest_sha256):
    """Fit on the authorized source and return a prediction ledger with no query labels."""
    root = Path(root).resolve(strict=True)
    plan = _bound_json(manifest_path, manifest_sha256)
    _keys(plan, "schema_version protocol_id evidence_kind target_manifest target_geometry axes source "
                "target_centres bootstrap", "evaluation plan")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1 or plan["evidence_kind"] not in KINDS:
        raise ValueError("Only registered fixture or custody evaluation plans can be frozen")
    protocol = _string(plan["protocol_id"], "protocol identity")
    _bootstrap_options(plan["bootstrap"])
    target_ref, evidence_ref = plan["target_manifest"], plan["target_geometry"]
    evidence = _proof(root, evidence_ref)
    if (evidence.get("protocol_id") != protocol or evidence.get("evidence_kind") != plan["evidence_kind"]
            or evidence.get("manifest_sha256") != target_ref["sha256"]
            or evidence.get("quality_scope") != "provider_quality"
            or evidence.get("label_reads") != 0 or evidence.get("query_reads") != 0
            or evidence.get("geometry", {}).get("registration_and_input_prechecks") != "passed"):
        raise ValueError("A passing, zero-label target geometry receipt is required before fitting")
    target_path = _asset(root, target_ref)
    _bound_json(target_path, target_ref["sha256"])
    raw, target, views, full_quality = load_views(target_path, root)
    if (hashlib.sha256(raw).hexdigest() != target_ref["sha256"] or not full_quality
            or target["comparison"]["window_side"] != 7
            or {v.sensor for v in views} != set(BANDS) or set(plan["axes"]) != set(BANDS)):
        raise ValueError("The fixed C8 geometry and two native sensors are required")
    report, candidates = inspect_pair(*views, target["comparison"], provider_quality=full_quality)
    if report != evidence["geometry"] or report["registration_and_input_prechecks"] != "passed":
        raise ValueError("The target geometry no longer matches its frozen release")
    evaluation_points = _points(plan["target_centres"], training=False)
    cells = {(r, c) for r, c, _, _ in candidates}
    if any((point["row"], point["col"]) not in cells for point in evaluation_points):
        raise ValueError("Confirmation cells are outside the native-ID-deduplicated geometry")
    target_grid = CommonGrid.from_spec(target["comparison"]["grid"])
    _same_role(evaluation_points, target["comparison"].get("roles"), "confirm", target_grid)
    tolerance = target["comparison"]["max_center_error_px"]
    descriptors = {v.sensor: _features(v, target_grid, plan["axes"][v.sensor],
                                       evaluation_points, tolerance) for v in views}

    source = plan["source"]
    if not isinstance(source, dict) or set(source) not in (
            {"view", "grid", "roles", "points"}, {"view", "grid", "roles", "points", "axis"}):
        raise ValueError("Invalid source support fields")
    source_grid = CommonGrid.from_spec(source["grid"])
    if (source_grid.crs != target_grid.crs or (source_grid.transform.a, source_grid.transform.e) != (
            target_grid.transform.a, target_grid.transform.e) or not _grids_disjoint(source_grid, target_grid)):
        raise ValueError("Source and confirmation grids must have equal metric scale and disjoint footprints")
    if not isinstance(source["view"], dict):
        raise ValueError("Source view specification must be an object")
    layers = source["view"].get("required_quality_layers") or []
    if not isinstance(layers, list) or not set(layers) - {"declared_nodata"}:
        raise ValueError("Source fit requires explicit product QA")
    source_view = read_native_window(root, source["view"])
    if source_view.sensor != "NEON" or source_view.scene_id in {v.scene_id for v in views}:
        raise ValueError("The original source-only C8 fit requires a distinct NEON acquisition")
    labels = _proof(root, source["points"])
    _keys(labels, "items", "source training rows")
    supports = _points(labels["items"], training=True)
    _same_role(supports, source["roles"], "fit", source_grid)
    for field in ("id", "unit"):
        if {p[field] for p in supports} & {p[field] for p in evaluation_points}:
            raise ValueError("Source fitting and independent confirmation identities overlap")
    fit_truth = [p["truth"] for p in supports]
    source_features = _features(source_view, source_grid, source.get("axis", plan["axes"]["NEON"]),
                                supports, tolerance)
    model = freeze_centroid(source_features, fit_truth)
    predictions = {}
    for sensor, values in descriptors.items():
        logits, probabilities, classes = predict(model, values)
        predictions[sensor] = {"ids": [p["id"] for p in evaluation_points],
                               "logits": logits.tolist(), "probabilities": probabilities.tolist(),
                               "classes": classes.tolist()}
    return {"schema_version": 1, "protocol_id": protocol, "evidence_kind": plan["evidence_kind"],
            "evaluation_plan_sha256": manifest_sha256, "target_geometry_sha256": evidence_ref["sha256"],
            "state": "predictions_frozen_before_confirmation", "centres": evaluation_points,
            "model": model, "source_role": "fit", "source_class_denominators": [fit_truth.count(c) for c in (0, 1)],
            "optimizer_updates": 0, "source_label_reads": 1, "confirmation_label_reads": 0,
            "predictions": predictions, "bootstrap": plan["bootstrap"]}


def _validate_predictions(predictions, items):
    if not isinstance(predictions, dict) or set(predictions) != set(BANDS):
        raise ValueError("Both complete frozen prediction views are required")
    ids = [item["id"] for item in items]
    for view in predictions.values():
        _keys(view, "ids logits probabilities classes", "frozen device predictions")
        logits = np.asarray(view["logits"], dtype=float)
        probabilities = np.asarray(view["probabilities"], dtype=float)
        classes = np.asarray(view["classes"])
        if (view["ids"] != ids or any(a.shape != (len(ids),) for a in (logits, probabilities, classes))
                or not np.isfinite(logits).all() or not np.isfinite(probabilities).all()
                or np.any((probabilities < 0) | (probabilities > 1))
                or classes.dtype.kind not in "iu" or not np.array_equal(classes, logits > 0)
                or not np.allclose(probabilities, sigmoid(logits), rtol=1e-13, atol=1e-15)):
            raise ValueError("Incomplete or invalid frozen device predictions")


def score(root, prediction_path, release_path, release_sha256, *, custody_signature=None):
    """Open the sealed confirmation once its independent release binds frozen predictions."""
    root = Path(root).resolve(strict=True)
    release = _bound_json(release_path, release_sha256)
    _keys(release, "schema_version protocol_id evidence_kind prediction_sha256 target_geometry_sha256 "
                   "authority confirmation", "confirmation release")
    if type(release["schema_version"]) is not int or release["schema_version"] != 1 or release["evidence_kind"] not in KINDS:
        raise ValueError("Unexpected confirmation custody scope")
    _string(release["protocol_id"], "protocol identity")
    _string(release["authority"], "independent confirmation authority")
    custody = None
    if release["evidence_kind"] == "custody_release":
        custody = verify_release(root, release, release_sha256, custody_signature)
    elif custody_signature is not None:
        raise ValueError("Fixture receipts do not accept custody credentials")
    ledger = _bound_json(prediction_path, release["prediction_sha256"])
    if (ledger.get("state") != "predictions_frozen_before_confirmation" or ledger.get("optimizer_updates") != 0
            or ledger.get("confirmation_label_reads") != 0
            or any(ledger.get(key) != release[key]
                   for key in ("protocol_id", "evidence_kind", "target_geometry_sha256"))):
        raise ValueError("Confirmation release does not bind the frozen predictions and geometry")
    items = _points(ledger["centres"], training=False)
    draws, seed = _bootstrap_options(ledger["bootstrap"])
    pred = ledger["predictions"]
    _validate_predictions(pred, items)
    payload = _proof(root, release["confirmation"])
    _keys(payload, "items", "confirmation rows")
    records = payload["items"]
    if not isinstance(records, list) or len(records) != len(items):
        raise ValueError("Confirmation requires every frozen centre")
    for reference, record in zip(items, records):
        _keys(record, "id unit truth", "confirmation row")
        if (any(record[key] != reference[key] for key in ("id", "unit"))
                or type(record["truth"]) is not int or record["truth"] not in (0, 1)):
            raise ValueError("Confirmation changed the sealed centre order, unit or semantics")
    result = score_predictions(pred, records)
    truth = np.asarray([r["truth"] for r in records])
    by_device = {s: np.asarray(pred[s]["classes"]) for s in BANDS}
    units = np.asarray([r["unit"] for r in records])
    unit_effects = []
    for unit in dict.fromkeys(units):
        mask = units == unit
        counts = {s: int(np.count_nonzero(guess[mask] == truth[mask])) for s, guess in by_device.items()}
        n = int(mask.sum())
        unit_effects.append({"unit": str(unit), "cells": n, "correct": counts,
                             "OA_delta_pp": 100.0 * (counts["EMIT"] - counts["NEON"]) / n})
    effects = np.asarray([u["OA_delta_pp"] for u in unit_effects])
    interval = None
    if len(effects) >= 2:
        rng = np.random.default_rng(seed)
        resampled = np.array([effects[rng.integers(len(effects), size=len(effects))].mean() for _ in range(draws)])
        interval = np.quantile(resampled, [.025, .975], method="linear").tolist()
    result.update(
        protocol_id=release["protocol_id"], evidence_kind=release["evidence_kind"],
        prediction_sha256=release["prediction_sha256"], release_sha256=release_sha256,
        per_sensor_correct={s: int(np.count_nonzero(y == truth)) for s, y in by_device.items()},
        changed_predictions=int(np.count_nonzero(by_device["NEON"] != by_device["EMIT"])),
        geographic_units=unit_effects,
        unit_bootstrap={"unit_count": len(effects), "draws": draws if interval else 0, "seed": seed,
                        "percentile_95_pp": interval,
                        "scope": "conditional on registered observed units; no new-site coverage claim"},
        independent_confirmation_units=len(effects) if release["evidence_kind"] == "custody_release" else 0,
        custody_registration=custody,
        confirmation_label_reads=1, optimizer_updates=0,
    )
    return result


def _write_receipt(path, content):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                         newline="\n", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    first = modes.add_parser("freeze")
    second = modes.add_parser("score")
    for command in (first, second):
        command.add_argument("--root", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    first.add_argument("--manifest", required=True, type=Path)
    first.add_argument("--manifest-sha256", required=True)
    second.add_argument("--prediction", required=True, type=Path)
    second.add_argument("--release", required=True, type=Path)
    second.add_argument("--release-sha256", required=True)
    second.add_argument("--custody-signature", help="Detached Ed25519 signature in lowercase hexadecimal.")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Choose a new receipt path outside the checkout")
        if args.mode == "freeze":
            receipt = freeze(args.root, args.manifest, args.manifest_sha256)
        else:
            receipt = score(args.root, args.prediction, args.release, args.release_sha256,
                            custody_signature=args.custody_signature)
        content = json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
        _write_receipt(args.output, content)
        print(hashlib.sha256(content.encode("utf-8")).hexdigest())
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.exit(2, f"Frozen evaluation rejected: {error}\n")


if __name__ == "__main__":
    main()
