"""Read a frozen, label-free native GeoTIFF window for WP02 and paper two."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.transform import Affine
from rasterio.windows import Window, transform as window_transform


@dataclass(frozen=True)
class NativeWindow:
    sensor: str
    product: str
    scene_id: str
    acquired_utc: datetime
    crs: CRS
    transform: Affine
    reflectance: np.ndarray
    valid: np.ndarray
    wavelengths_nm: np.ndarray
    good_bands: np.ndarray
    fwhm_nm: np.ndarray | None
    native_ids: np.ndarray
    native_shape: tuple[int, int]
    receipt: dict


def _integers(value, size, name, minimum=0):
    if (not isinstance(value, (list, tuple)) or len(value) != size
            or any(type(item) is not int or item < minimum for item in value)):
        raise ValueError(f"{name} must contain {size} integers >= {minimum}")
    return tuple(value)


def _numbers(value, size, name):
    if (not isinstance(value, (list, tuple)) or len(value) != size
            or any(type(item) not in (float, int) for item in value)):
        raise ValueError(f"{name} must contain {size} numbers")
    try:
        numbers = np.asarray(value, dtype=np.float64)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} contains unrepresentable numbers") from error
    if not np.isfinite(numbers).all():
        raise ValueError(f"{name} must be finite")
    return numbers


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty")
    return value


def _nodata(value, name):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() == "nan":
        return float("nan")
    if type(value) in (float, int):
        try:
            if np.isfinite(float(value)):
                return value
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite value, null or 'nan'")


def _same_nodata(declared, embedded):
    return (declared == embedded
            or (declared is not None and np.isnan(declared) and np.isnan(embedded)))


@dataclass(frozen=True)
class _Grid:
    crs: CRS
    transform: Affine
    shape: tuple[int, int]

    @classmethod
    def from_spec(cls, spec):
        try:
            crs = CRS.from_user_input(_text(spec["crs"], "grid CRS"))
        except (RasterioError, ValueError, TypeError) as error:
            raise ValueError("Expected a valid frozen grid CRS") from error
        if not crs:
            raise ValueError("Expected a valid frozen grid CRS")
        transform = Affine(*_numbers(spec["transform"], 6, "grid transform"))
        if not np.isfinite(transform.determinant) or transform.determinant == 0:
            raise ValueError("Frozen grid transform is singular")
        shape = _integers(spec["shape"], 2, "grid shape", minimum=1)
        return cls(crs, transform, shape)

    def check(self, dataset):
        if (dataset.driver != "GTiff" or dataset.crs != self.crs
                or dataset.shape != self.shape):
            raise ValueError("GeoTIFF driver, CRS or footprint differs from the frozen grid")
        self.check_affine(dataset.transform, "GeoTIFF")

    def check_affine(self, transform, product):
        if not np.isfinite(tuple(transform)[:6]).all():
            raise ValueError(f"{product} affine has nonfinite coefficients")
        inverse = ~self.transform
        height, width = self.shape
        for col, row in ((0, 0), (width, 0), (0, height), (width, height)):
            got_col, got_row = inverse * (transform * (col, row))
            if (not np.isfinite((got_col, got_row)).all()
                    or max(abs(got_col - col), abs(got_row - row)) > 1e-6):
                raise ValueError(f"{product} affine differs from the frozen grid at a corner")


def _file_stamp(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _bound_member(root, spec, signatures, format_name):
    relative = Path(_text(spec["path"], "asset path"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Asset must be relative to the authorized root")
    path = (root / relative).resolve(strict=True)
    if root not in path.parents or not path.is_file():
        raise ValueError("Asset escapes the authorized root or is not a regular file")
    byte_count = _integers([spec["bytes"]], 1, "asset byte count", minimum=1)[0]
    wanted = _text(spec["sha256"], "asset SHA-256").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", wanted):
        raise ValueError("Asset SHA-256 must have 64 hexadecimal digits")
    stamp = _file_stamp(path)
    if stamp[2] != byte_count:
        raise ValueError(f"Asset byte count mismatch for {relative}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        magic = stream.read(len(signatures[0]))
        if magic not in signatures:
            raise ValueError(f"Asset has no {format_name} header: {relative}")
        digest.update(magic)
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != wanted or _file_stamp(path) != stamp:
        raise ValueError(f"Asset SHA-256 mismatch or source changed for {relative}")
    return path, stamp, {"path": path.relative_to(root).as_posix(),
                         "bytes": byte_count, "sha256": wanted}


def _read_asset(root, spec, grid, window, bands, declared_nodata):
    path, stamp, receipt = _bound_member(
        root, spec, (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"), "TIFF or BigTIFF")
    if len(set(bands)) != len(bands):
        raise ValueError("A GeoTIFF member cannot repeat a band")
    # An unpinned GDAL PAM .aux.xml, .msk or other neighboring file must not
    # change the effective CRS, scale or validity of a pinned window.
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO"):
            with rasterio.open(path) as dataset:
                grid.check(dataset)
                if any(band > dataset.count for band in bands):
                    raise ValueError("Frozen band outside GeoTIFF member")
                if set(Path(name).resolve() for name in dataset.files) != {path}:
                    raise ValueError("GeoTIFF has unpinned sidecars")
                dtypes = [dataset.dtypes[band - 1] for band in bands]
                if "dtype" in spec and any(dtype != spec["dtype"] for dtype in dtypes):
                    raise ValueError("GeoTIFF sample type differs from the frozen contract")
                for band, missing in zip(bands, declared_nodata):
                    embedded = dataset.nodatavals[band - 1]
                    if embedded is not None and not _same_nodata(missing, embedded):
                        raise ValueError("GeoTIFF NoData metadata differs from the frozen contract")
                data = dataset.read(list(bands), window=window, boundless=False)
                usable = dataset.read_masks(list(bands), window=window, boundless=False) != 0
                receipt.update(bands=list(bands), dtypes=dtypes, nodata=spec["nodata"],
                               block_shapes=[list(dataset.block_shapes[band - 1]) for band in bands])
                scales = [dataset.scales[band - 1] for band in bands]
                offsets = [dataset.offsets[band - 1] for band in bands]
                units = [dataset.units[band - 1] for band in bands]
    except RasterioError as error:
        raise ValueError(f"Invalid or unreadable GeoTIFF window for {receipt['path']}") from error
    if _file_stamp(path) != stamp:
        raise ValueError(f"Asset changed while reading {receipt['path']}")
    expected = (len(bands), int(window.height), int(window.width))
    if data.shape != expected or usable.shape != expected:
        raise ValueError("Short GeoTIFF data or mask read")
    for index, missing in enumerate(declared_nodata):
        if missing is not None and not np.isnan(missing):
            usable[index] &= data[index] != missing
    usable &= np.isfinite(data)
    return data, usable, scales, offsets, units, receipt


def _reflectance(root, specs, grid, window):
    if not isinstance(specs, list) or not specs:
        raise ValueError("At least one reflectance member is required")
    values, masks, receipts, used = [], [], [], set()
    dimensionless = {"1", "reflectance", "reflectancefactor", "dimensionless", "unitless", "fraction"}
    for spec in specs:
        count = len(spec["bands"])
        if not count:
            raise ValueError("Reflectance member has no selected bands")
        bands = _integers(spec["bands"], count, "reflectance bands", minimum=1)
        scale = _numbers(spec["scale"], count, "reflectance scale")
        offset = _numbers(spec["offset"], count, "reflectance offset")
        if np.any(scale <= 0) or len(spec["nodata"]) != count:
            raise ValueError("Each reflectance band needs positive scale and declared NoData")
        nodata = [_nodata(value, "reflectance NoData") for value in spec["nodata"]]
        data, valid, stored_scale, stored_offset, units, receipt = _read_asset(
            root, spec, grid, window, bands, nodata)
        if data.dtype.kind not in "iuf":
            raise ValueError("Reflectance member must contain real numeric samples")
        identity = {(receipt["path"], band) for band in bands}
        if used & identity:
            raise ValueError("Selected reflectance payload repeats a native band")
        used.update(identity)
        for index, unit in enumerate(units):
            clean = "".join(unit.split()).lower() if unit else ""
            if clean and clean not in dimensionless | {"dn", "digitalnumber", "%", "percent"}:
                raise ValueError("GeoTIFF band unit is not a reflectance encoding")
            if clean in {"%", "percent"} and (scale[index] != 0.01 or offset[index] != 0):
                raise ValueError("Percent reflectance requires an explicit percent-to-fraction scale")
        # GDAL exposes 1 and 0 even when these tags are absent. For such
        # exports, the frozen product metadata supplies calibration.
        for expected, embedded, default, name in (
            (scale, stored_scale, 1, "scale"), (offset, stored_offset, 0, "offset")
        ):
            if any(got != default and got != want for want, got in zip(expected, embedded)):
                raise ValueError(f"GeoTIFF reflectance {name} disagrees with the frozen encoding")
        converted = np.full(data.shape, np.nan, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            np.multiply(data, scale[:, None, None], out=converted, where=valid)
            np.add(converted, offset[:, None, None], out=converted, where=valid)
        valid &= np.isfinite(converted)
        receipt.update(scale=scale.tolist(), offset=offset.tolist(), embedded_units=units)
        values.append(converted)
        masks.append(valid)
        receipts.append(receipt)
    return np.concatenate(values), np.concatenate(masks), receipts


def _quality(root, specs, required, grid, window):
    if not isinstance(specs, list) or not specs:
        raise ValueError("At least one frozen QA member is required")
    if required is not None:
        if not isinstance(required, list) or not required:
            raise ValueError("Required QA layers must be a nonempty list")
        names = [_text(layer.get("name"), "QA layer name") for layer in specs]
        required = [_text(name, "required QA layer") for name in required]
        if len(set(names)) != len(names) or sorted(names) != sorted(required):
            raise ValueError("The complete frozen QA layer set was not supplied")
    joint = np.ones((int(window.height), int(window.width)), dtype=bool)
    receipts, used = [], set()
    for spec in specs:
        band = _integers([spec["band"]], 1, "QA band", minimum=1)
        missing = [_nodata(spec["nodata"], "QA NoData")]
        data, valid, _, _, _, receipt = _read_asset(root, spec, grid, window, band, missing)
        identity = receipt["path"], band[0]
        if identity in used:
            raise ValueError("A QA band cannot supply more than one independent layer")
        used.add(identity)
        if data.dtype.kind not in "iu":
            raise ValueError("QA must preserve exact integer flags or codes")
        values = data[0]
        limits = np.iinfo(values.dtype)
        if ("allowed_values" in spec) == ("invalid_bits" in spec):
            raise ValueError("Configure either QA allowed values or invalid bits")
        if "allowed_values" in spec:
            if not isinstance(spec["allowed_values"], list) or not spec["allowed_values"]:
                raise ValueError("QA allowed values must be a nonempty list")
            allowed = _integers(spec["allowed_values"], len(spec["allowed_values"]),
                                "QA allowed values", minimum=int(limits.min))
            if max(allowed) > limits.max:
                raise ValueError("QA allowed values exceed the integer encoding")
            selected = np.isin(values, np.asarray(allowed, dtype=values.dtype))
        else:
            bits = _integers([spec["invalid_bits"]], 1, "QA invalid bits", minimum=1)[0]
            if bits > limits.max:
                raise ValueError("QA invalid bits exceed the integer encoding")
            selected = (values >= 0) & ((values & np.array(bits, dtype=values.dtype)) == 0)
        passed = valid[0] & selected
        joint &= passed
        receipt["passing_cells"] = int(np.count_nonzero(passed))
        rule = "allowed_values" if "allowed_values" in spec else "invalid_bits"
        receipt[rule] = spec[rule]
        if "name" in spec:
            receipt["name"] = _text(spec["name"], "QA layer name")
        receipts.append(receipt)
    return joint, receipts


def _native_ids(root, spec, grid, window, shape):
    native_height, native_width = shape
    native_size = native_height * native_width
    if native_size > np.iinfo(np.int64).max:
        raise ValueError("Native scene dimensions overflow flat pixel IDs")
    if "native_ids" in spec:
        if "native_origin" in spec:
            raise ValueError("Explicit native IDs cannot also use an affine origin")
        asset = spec["native_ids"]
        band = _integers([asset["band"]], 1, "native ID band", minimum=1)
        nodata = [_nodata(asset["nodata"], "native ID NoData")]
        values, read_valid, _, _, _, receipt = _read_asset(
            root, asset, grid, window, band, nodata)
        if values.dtype.kind not in "iu":
            raise ValueError("Native identity raster must contain integer IDs")
        ids, present = values[0], read_valid[0]
        if np.any(present & ((ids < 0) | (ids >= native_size))):
            raise ValueError("Native pixel ID lies outside the frozen original shape")
        result = np.full(ids.shape, -1, dtype=np.int64)
        result[present] = ids[present]
        receipt["source"] = "explicit_native_index"
        return result, receipt
    if shape != grid.shape and "native_origin" not in spec:
        raise ValueError("A cropped affine asset needs its frozen native origin")
    base_row, base_col = _integers(spec.get("native_origin", (0, 0)), 2, "native origin")
    height, width = grid.shape
    if base_row + height > native_height or base_col + width > native_width:
        raise ValueError("Delivered affine grid extends outside the frozen native scene")
    row = base_row + int(window.row_off) + np.arange(int(window.height), dtype=np.int64)
    col = base_col + int(window.col_off) + np.arange(int(window.width), dtype=np.int64)
    return row[:, None] * native_width + col, {"source": "affine_product", "origin": [base_row, base_col]}


def read_tiff_window(root, spec):
    """Decode only the requested chip of hash-bound local assets with frozen QA.

    The asset grid is the original handed-off affine grid. If it is a
    geo-lookup projection of different source pixels, the publisher-supplied
    original flat IDs travel in a companion integer raster. They are not
    synthesized from the projected grid or deduplicated at this stage.
    """
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Asset root must be an authorized local directory")
    if not isinstance(spec, dict) or "quality" not in spec:
        raise ValueError("A frozen window specification with QA is required")
    sensor, product, scene_id = (_text(spec[key], key) for key in ("sensor", "product", "scene_id"))
    acquired = datetime.fromisoformat(_text(spec["acquired_utc"], "acquisition UTC").replace("Z", "+00:00"))
    if acquired.tzinfo is None or acquired.utcoffset() is None:
        raise ValueError("Acquisition time requires an explicit timezone")
    acquired = acquired.astimezone(timezone.utc)
    time_precision = spec.get("acquisition_precision", "instant")
    if time_precision not in {"day", "instant"}:
        raise ValueError("Acquisition precision must be day or instant")
    if spec["reflectance_unit"] != "1":
        raise ValueError("Physical output unit must be fractional reflectance ('1')")
    grid = _Grid.from_spec(spec["grid"])
    row, col, height, width = _integers(spec["window"], 4, "window")
    if not height or not width or row + height > grid.shape[0] or col + width > grid.shape[1]:
        raise ValueError("Window must lie wholly inside the frozen GeoTIFF grid")
    selected = sum(len(member["bands"]) for member in spec["reflectance"])
    if height * width * max(1, selected) > 64_000_000:
        raise ValueError("Native window exceeds the bounded decode capacity")
    window = Window(col, row, width, height)
    native_shape = _integers(spec.get("native_shape", grid.shape), 2, "native shape", minimum=1)

    quality, qa_receipts = _quality(root, spec["quality"], spec.get("required_quality_layers"), grid, window)
    reflectance, numeric, rfl_receipts = _reflectance(root, spec["reflectance"], grid, window)
    count = reflectance.shape[0]
    wavelengths = _numbers(spec["wavelengths_nm"], count, "wavelengths_nm")
    good = np.asarray(spec["good_bands"])
    if (np.any(wavelengths <= 0) or np.any(np.diff(wavelengths) <= 0)
            or good.dtype != bool or good.shape != (count,) or not good.any()):
        raise ValueError("Native spectrum requires increasing wavelengths and a complete good-band mask")
    fwhm = spec.get("fwhm_nm")
    if fwhm is not None:
        fwhm = _numbers(fwhm, count, "fwhm_nm")
        if np.any(fwhm <= 0):
            raise ValueError("FWHM values must be positive")
    if "reflectance_range" in spec:
        low, high = _numbers(spec["reflectance_range"], 2, "reflectance range")
        if low > high:
            raise ValueError("Reflectance range is reversed")
        numeric &= (reflectance >= low) & (reflectance <= high)
    ids, id_receipt = _native_ids(root, spec, grid, window, native_shape)

    all_good_bands = numeric[good].all(axis=0)
    valid = quality & all_good_bands & (ids >= 0)
    reflectance[~good] = np.nan
    reflectance[:, ~valid] = np.nan
    receipt = {
        "sensor": sensor,
        "product": product,
        "scene_id": scene_id,
        "acquired_utc": acquired.isoformat(),
        "acquisition_precision": time_precision,
        "crs": grid.crs.to_string(),
        "source_shape": list(native_shape),
        "window": [row, col, height, width],
        "window_transform": list(window_transform(window, grid.transform))[:6],
        "reflectance_unit": "1",
        "wavelengths_nm": wavelengths.tolist(),
        "good_bands": good.tolist(),
        "fwhm_nm": fwhm.tolist() if fwhm is not None else None,
        "reflectance_assets": rfl_receipts,
        "quality_assets": qa_receipts,
        "native_ids": id_receipt,
        "cells_read": int(valid.size),
        "quality_passing_cells": int(quality.sum()),
        "numeric_passing_cells": int(all_good_bands.sum()),
        "native_index_cells": int(np.count_nonzero(ids >= 0)),
        "usable_cells": int(valid.sum()),
    }
    return NativeWindow(sensor, product, scene_id, acquired, grid.crs,
                        window_transform(window, grid.transform), reflectance, valid,
                        wavelengths, good, fwhm, ids, native_shape, receipt)
