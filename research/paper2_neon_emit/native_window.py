"""Bounded readers for NEON AOP HDF5 and EMIT L2A V001 NetCDF4."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.transform import Affine

from .adapter import BANDS
from .tiff_window import (
    NativeWindow, _Grid, _bound_member, _file_stamp, _integers, _numbers, _text, read_tiff_window,
)

NEON_QA = ("Weather_Quality_Indicator", "Data_Selection_Index", "Acquisition_Date")
EMIT_FLAGS = (
    "Cloud flag", "Cirrus flag", "Water flag", "Spacecraft Flag", "Dilated Cloud Flag",
)
EMIT_QA = (*EMIT_FLAGS, "band_mask")
MAX_SAMPLES = 64_000_000


@contextmanager
def _member(root, reference):
    import h5py

    path, stamp, receipt = _bound_member(root, reference, (b"\x89HDF\r\n\x1a\n",), "HDF5")
    try:
        with h5py.File(path, "r") as dataset:
            yield dataset, receipt
    except OSError as error:
        raise ValueError(f"Invalid or unreadable HDF5 container for {receipt['path']}") from error
    try:
        changed = _file_stamp(path) != stamp
    except OSError as error:
        raise ValueError("Container changed during window decoding") from error
    if changed:
        raise ValueError("Container changed during window decoding")


def _item(group, path, *, array=True):
    import h5py

    for name in path.split("/"):
        if not isinstance(group, h5py.Group) or not isinstance(group.get(name, getlink=True), h5py.HardLink):
            raise ValueError(f"Missing or externally linked native member {path}")
        group = group[name]
    if array:
        if not isinstance(group, h5py.Dataset) or group.is_virtual or group.external:
            raise ValueError(f"Expected a self-contained native dataset at {path}")
    elif not isinstance(group, h5py.Group):
        raise ValueError(f"Expected a native group at {path}")
    return group


def _scalar(value):
    data = np.asarray(value)
    if data.size != 1:
        raise ValueError("Expected one native metadata value")
    result = data.reshape(-1)[0].item() if data.dtype.kind != "O" else data.reshape(-1)[0]
    if isinstance(result, bytes):
        return result.decode("utf-8").strip("\x00 ")
    if isinstance(result, str):
        return result.strip("\x00 ")
    return result


def _attribute(group, key):
    if key not in group.attrs:
        raise ValueError(f"Missing native metadata {key}")
    return _scalar(group.attrs[key])


def _utc(value):
    timestamp = datetime.fromisoformat(_text(value, "acquisition UTC").replace("Z", "+00:00"))
    if timestamp.utcoffset() is None:
        raise ValueError("Acquisition needs an explicit timezone")
    return timestamp.astimezone(timezone.utc)


def _rect(start, shape):
    return tuple(slice(offset, offset + size) for offset, size in zip(start, shape))


def _vector(group, name, count):
    dataset = _item(group, name)
    if dataset.shape not in {(count,), (count, 1), (1, count)} or dataset.dtype.kind not in "iuf":
        raise ValueError(f"Wrong shape or encoding for native vector {name}")
    return np.asarray(dataset[()]).reshape(count)


def _cube(dataset, start, shape, columns, spatial_shape, count):
    if dataset.shape != (*spatial_shape, count) or dataset.dtype.kind not in "iuf":
        raise ValueError("Native science cube shape or sample type differs from the product")
    if shape[0] * shape[1] * len(columns) > MAX_SAMPLES:
        raise ValueError("Native decode exceeds bounded sample capacity")
    rows, cols = _rect(start, shape)
    selection = slice(columns[0], columns[-1] + 1) if columns[-1] - columns[0] + 1 == len(columns) else list(columns)
    result = dataset[rows, cols, selection]
    if result.shape != (*shape, len(columns)):
        raise ValueError("Short native science read")
    return result


def _tile_grid(group, grid):
    coords = _item(group, "Metadata/Coordinate_System", array=False)
    try:
        epsg = int(_scalar(_item(coords, "EPSG Code")[()]))
        wkt = _text(_scalar(_item(coords, "Coordinate_System_String")[()]), "NEON CRS WKT")
        embedded_epsg = CRS.from_epsg(epsg)
        embedded_wkt = CRS.from_wkt(wkt)
    except (RasterioError, ValueError, TypeError) as error:
        raise ValueError("Invalid NEON embedded CRS metadata") from error
    if embedded_epsg != grid.crs or embedded_wkt != grid.crs:
        raise ValueError("NEON embedded CRS differs from the frozen grid")
    map_info = _text(_scalar(_item(coords, "Map_Info")[()]), "NEON Map_Info")
    fields = map_info.strip("{}").split(",")
    if len(fields) < 7 or any(field.strip().lower().startswith("rotation") for field in fields[7:]):
        raise ValueError("Unrecognized NEON tile Map_Info representation")
    ref_col, ref_row, x, y, dx, dy = map(float, fields[1:7])
    if (ref_col, ref_row) != (1, 1) or dx <= 0 or dy <= 0:
        raise ValueError("NEON tile needs a first-cell corner and positive spacings")
    grid.check_affine(Affine(dx, 0, x, 0, -dy, y), "NEON")


def _neon(root, spec, grid, start, shape, columns, timestamp):
    if (spec["sensor"], spec["product"]) != ("NEON", "DP3.30006.002"):
        raise ValueError("Expected NEON AOP bidirectional surface reflectance DP3.30006.002")
    if spec.get("acquisition_precision") != "day":
        raise ValueError("NEON per-pixel date provides day precision")
    layers = spec.get("required_quality_layers")
    if not isinstance(layers, list) or len(layers) != len(NEON_QA) or set(layers) != set(NEON_QA):
        raise ValueError("Complete NEON native weather, source-index and date layers are required")
    site = _text(spec["site"], "NEON site")
    if not re.fullmatch(r"[A-Z0-9]{4}", site):
        raise ValueError("Invalid NEON site code")
    count = BANDS["NEON"]
    with _member(root, spec["asset"]) as (dataset, receipt):
        basename = Path(receipt["path"]).stem
        if (basename != spec["scene_id"]
                or not re.fullmatch(rf"NEON_D\d{{2}}_{site}_DP3_\d+_\d+_bidirectional_reflectance", basename)):
            raise ValueError("NEON product filename does not match the frozen site and scene")
        group = _item(dataset, f"{site}/Reflectance", array=False)
        _tile_grid(group, grid)
        science = _item(group, "Reflectance_Data")
        scale = _attribute(science, "Scale_Factor")
        missing = _attribute(science, "Data_Ignore_Value")
        units = _attribute(science, "Units")
        if (science.dtype.kind not in "iu"
                or type(scale) not in (int, float) or type(spec["divisor"]) not in (int, float)
                or scale != spec["divisor"] or not np.isfinite(scale) or scale <= 0
                or type(missing) not in (int, float) or type(spec["nodata"]) not in (int, float)
                or missing != spec["nodata"] or not np.isfinite(missing)
                or not isinstance(units, str)
                or "".join(units.split()).lower() not in {"reflectance", "unitless", "dimensionless", "1"}):
            raise ValueError("NEON requires the pinned integer reflectance encoding and NoData")
        spectral = _item(group, "Metadata/Spectral_Data", array=False)
        wave = _vector(spectral, "Wavelength", count)
        fwhm = _vector(spectral, "FWHM", count)
        good = np.ones(count, dtype=bool)
        for i in (1, 2):
            key = f"Band_Window_{i}_Nanometers"
            if key not in group.attrs:
                raise ValueError(f"Missing native metadata {key}")
            raw_bad = np.asarray(group.attrs[key])
            if raw_bad.dtype.kind not in "iuf":
                raise ValueError("Malformed NEON bad-band interval")
            bad = raw_bad.astype(np.float64)
            if bad.shape != (2,) or not np.isfinite(bad).all() or not 0 < bad[0] < bad[1]:
                raise ValueError("Malformed NEON bad-band interval")
            good &= (wave < bad[0]) | (wave > bad[1])
        # NASA's NIWO worked example excludes the final ten noisy bands.
        good[-10:] = False
        ancillary = _item(group, "Metadata/Ancillary_Imagery", array=False)
        checks = []
        for name in NEON_QA:
            layer = _item(ancillary, name)
            if layer.dtype.kind not in "iu" or layer.shape != grid.shape:
                raise ValueError(f"Invalid NEON native QA shape or type for {name}")
            values = layer[_rect(start, shape)]
            if values.shape != shape:
                raise ValueError("Short NEON QA read")
            checks.append(values)
        weather, selection, dates = checks
        # Index 0 is fill, numbered flightline contributions are one-based.
        expected_date = int(timestamp.strftime("%Y%m%d"))
        quality = (weather == 1) & (selection > 0) & (dates == expected_date)
        samples = _cube(science, start, shape, columns, grid.shape, count)
    ids = ((start[0] + np.arange(shape[0], dtype=np.int64))[:, None] * grid.shape[1]
           + start[1] + np.arange(shape[1], dtype=np.int64))
    numeric = samples != missing
    with np.errstate(over="ignore", invalid="ignore"):
        values = samples.astype(np.float64) / scale
    return (values, numeric, quality, ids, grid.shape, wave, good, fwhm,
            {"reflectance_member": receipt, "divisor": scale, "nodata": missing,
             "native_index_source": "NEON tile row and column", "quality_layers": list(NEON_QA),
             "observed_acquisition_date_codes": np.unique(dates).tolist()})


def _emit_grid(file, grid, start, shape):
    try:
        embedded_crs = CRS.from_wkt(_text(_attribute(file, "spatial_ref"), "EMIT spatial_ref"))
    except (RasterioError, ValueError, TypeError) as error:
        raise ValueError("Invalid EMIT embedded CRS metadata") from error
    if embedded_crs != grid.crs:
        raise ValueError("EMIT embedded CRS differs from the frozen grid")
    if "geotransform" not in file.attrs:
        raise ValueError("Missing native metadata geotransform")
    geo = np.asarray(file.attrs["geotransform"])
    grid.check_affine(Affine.from_gdal(*_numbers(geo.tolist(), 6, "EMIT geotransform")), "EMIT")
    chips = []
    for key in ("glt_y", "glt_x"):
        dataset = _item(file, f"location/{key}")
        if dataset.shape != grid.shape or dataset.dtype.kind != "i":
            raise ValueError("EMIT GLT must preserve its signed integer output grid")
        chip = dataset[_rect(start, shape)]
        if chip.shape != shape:
            raise ValueError("Short EMIT GLT read")
        chips.append(chip.astype(np.int64))
    return chips


def _swath_dimensions(dataset, names):
    if dataset.ndim != len(names):
        raise ValueError("Wrong number of EMIT NetCDF dimensions")
    for axis, wanted in enumerate(names):
        scales = list(dataset.dims[axis].values())
        accepted = (wanted,) if isinstance(wanted, str) else wanted
        if (len(scales) != 1 or scales[0].name.rsplit("/", 1)[-1] not in accepted
                or len(scales[0]) != dataset.shape[axis]):
            raise ValueError(f"EMIT NetCDF dimension mismatch for {wanted}")


def _emit(root, spec, grid, start, shape, columns, timestamp):
    if (spec["sensor"], spec["product"]) != ("EMIT", "EMITL2ARFL.001"):
        raise ValueError("Expected EMIT L2A reflectance and masks V001")
    if spec.get("acquisition_precision", "instant") != "instant":
        raise ValueError("EMIT granule acquisition requires instant precision")
    layers = spec.get("required_quality_layers")
    if not isinstance(layers, list) or len(layers) != len(EMIT_QA) or set(layers) != set(EMIT_QA):
        raise ValueError("Complete EMIT native pixel flags and packed band mask are required")
    count = BANDS["EMIT"]
    native = _integers(spec["native_shape"], 2, "EMIT raw shape", minimum=1)
    if native[0] * native[1] > np.iinfo(np.int64).max:
        raise ValueError("EMIT raw ID capacity exceeded")
    with _member(root, spec["asset"]) as (science_file, rfl), _member(root, spec["mask"]) as (mask_file, qa):
        scene = _attribute(science_file, "granule_id")
        match = (re.fullmatch(r"EMIT_L2A_RFL_001_(\d{8}T\d{6})_(\d{7})_(\d{3})", scene)
                 if isinstance(scene, str) else None)
        if (not match or scene != spec["scene_id"] or timestamp.microsecond != 0
                or timestamp.strftime("%Y%m%dT%H%M%S") != match[1]
                or _attribute(mask_file, "granule_id") != scene.replace("_RFL_", "_MASK_", 1)):
            raise ValueError("EMIT reflectance and mask scene identities or acquisition differ")
        for file in (science_file, mask_file):
            if "_NCProperties" not in file.attrs:
                raise ValueError("EMIT asset does not declare NetCDF4 storage")
        yy, xx = _emit_grid(science_file, grid, start, shape)
        mask_yy, mask_xx = _emit_grid(mask_file, grid, start, shape)
        if not np.array_equal(yy, mask_yy) or not np.array_equal(xx, mask_xx):
            raise ValueError("EMIT reflectance and mask GLT chips differ")
        if np.any((yy > native[0]) | (xx > native[1])):
            raise ValueError("Positive EMIT GLT index is outside the original swath")
        present = (yy > 0) & (xx > 0)
        refs = yy[present] - 1, xx[present] - 1
        ids = np.full(shape, -1, dtype=np.int64)
        ids[present] = refs[0] * native[1] + refs[1]
        source = _item(science_file, "sensor_band_parameters", array=False)
        wave = _vector(source, "wavelengths", count)
        fwhm = _vector(source, "fwhm", count)
        flags = _vector(source, "good_wavelengths", count)
        if not np.isin(flags, [0, 1]).all():
            raise ValueError("EMIT native good-wavelength flags are not binary")
        good = flags == 1

        science = _item(science_file, "reflectance")
        mask = _item(mask_file, "mask")
        packed = _item(mask_file, "band_mask")
        _swath_dimensions(science, ("downtrack", "crosstrack", "bands"))
        _swath_dimensions(mask, ("downtrack", "crosstrack", ("bands", "mask_bands")))
        _swath_dimensions(packed, ("downtrack", "crosstrack", "packed_wavelength_bands"))
        band_names = _item(mask_file, "sensor_band_parameters/mask_bands")
        if band_names.shape != (len(EMIT_FLAGS) + 3,):
            raise ValueError("EMIT native mask name vector has the wrong shape")
        names = [_scalar(name) for name in band_names[:]]
        if names != [*EMIT_FLAGS, "AOD550", "H2O (g cm-2)", "Aggregate Flag"]:
            raise ValueError("EMIT V001 flag definitions differ from the native product")
        missing = _attribute(science, "_FillValue")
        if (science.shape != (*native, count) or science.dtype.kind != "f"
                or mask.shape != (*native, len(names)) or packed.shape != (*native, (count + 7) // 8)
                or packed.dtype != np.dtype("u1")
                or type(missing) not in (int, float) or type(spec["nodata"]) not in (int, float)
                or missing != spec["nodata"] or not np.isfinite(missing)
                or _attribute(science, "units") not in {"unitless", "1", "dimensionless"}
                or any(key in science.attrs for key in ("scale_factor", "add_offset"))):
            raise ValueError("EMIT V001 native radiometry, NoData or mask storage differs")

        values = np.full((*shape, len(columns)), np.nan)
        numeric = np.zeros(values.shape, dtype=bool)
        quality = np.zeros(shape, dtype=bool)
        raw_window = None
        if present.any():
            first = tuple(int(index.min()) for index in refs)
            extent = tuple(int(index.max()) + 1 - offset for index, offset in zip(refs, first))
            raw_window = [*first, *extent]
            relative = tuple(index - offset for index, offset in zip(refs, first))
            raw = _cube(science, first, extent, columns, native, count)[relative]
            flags_chip = _cube(mask, first, extent, tuple(range(len(EMIT_FLAGS))), native, len(names))
            quality[present] = (flags_chip[relative] == 0).all(axis=-1)
            bytes_to_read = tuple(sorted({index // 8 for index in columns}))
            stored = _cube(packed, first, extent, bytes_to_read, native, (count + 7) // 8)[relative]
            locations = [bytes_to_read.index(index // 8) for index in columns]
            bits = np.asarray([7 - index % 8 for index in columns], dtype=np.uint8)
            was_interpolated = ((stored[:, locations] >> bits) & 1) != 0
            values[present] = raw
            numeric[present] = (raw != missing) & ~was_interpolated
    return (values, numeric, quality, ids, native, wave, good, fwhm,
            {"reflectance_member": rfl, "mask_member": qa, "divisor": 1, "nodata": missing,
             "native_index_source": "positive one-based EMIT GLT into original swath",
             "quality_layers": list(EMIT_QA), "raw_window": raw_window,
             "duplicate_lookup_cells": int(present.sum() - len(np.unique(ids[present])))})


def _read_product(root, spec, reader):
    timestamp = _utc(spec["acquired_utc"])
    if spec["reflectance_unit"] != "1":
        raise ValueError("Native output must be fractional reflectance")
    grid = _Grid.from_spec(spec["grid"])
    row, col, height, width = _integers(spec["window"], 4, "native window")
    if not height or not width or row + height > grid.shape[0] or col + width > grid.shape[1]:
        raise ValueError("Native window is outside its embedded output grid")
    columns = spec["native_columns"]
    sensor = spec["sensor"]
    if sensor not in BANDS or not isinstance(columns, list) or not columns:
        raise ValueError("An ordered selection of original bands is required")
    columns = _integers(columns, len(columns), "original bands")
    if tuple(sorted(set(columns))) != columns or columns[-1] >= BANDS[sensor]:
        raise ValueError("Original bands must be distinct, increasing and in range")
    if height * width * len(columns) > MAX_SAMPLES:
        raise ValueError("Requested native window exceeds bounded sample capacity")
    values, numeric, quality, ids, original, wave, good, fwhm, metadata = reader(
        root, spec, grid, (row, col), (height, width), columns, timestamp)
    wave = np.asarray(wave, dtype=np.float64)
    fwhm = np.asarray(fwhm, dtype=np.float64)
    if (not np.isfinite(wave).all() or not np.isfinite(fwhm).all() or np.any(np.diff(wave) <= 0)
            or np.any(wave <= 0) or np.any(fwhm <= 0)):
        raise ValueError("Invalid embedded wavelength centres or FWHM")
    axis = list(columns)
    selected_good = good[axis]
    if not selected_good.any():
        raise ValueError("Window does not include any native good bands")
    numeric &= np.isfinite(values)
    if "reflectance_range" in spec:
        low, high = _numbers(spec["reflectance_range"], 2, "reflectance range")
        if low > high:
            raise ValueError("Reflectance range is reversed")
        numeric &= (values >= low) & (values <= high)
    all_good = numeric[..., selected_good].all(axis=-1)
    valid = quality & all_good & (ids >= 0)
    values[..., ~selected_good] = np.nan
    values[~valid] = np.nan
    crop = grid.transform * Affine.translation(col, row)
    precision = spec.get("acquisition_precision", "instant")
    receipt = {
        **metadata, "sensor": sensor, "product": spec["product"], "scene_id": spec["scene_id"],
        "format": spec["format"], "acquired_utc": timestamp.isoformat(), "acquisition_precision": precision,
        "crs": grid.crs.to_string(), "source_shape": list(original), "window": [row, col, height, width],
        "window_transform": list(crop)[:6], "reflectance_unit": "1",
        "wavelengths_nm": wave[axis].tolist(), "good_bands": selected_good.tolist(),
        "fwhm_nm": fwhm[axis].tolist(), "native_columns": axis,
        "full_wavelengths_nm": wave.tolist(), "full_good_bands": good.tolist(),
        "cells_read": int(valid.size), "quality_passing_cells": int(quality.sum()),
        "numeric_passing_cells": int(all_good.sum()), "native_index_cells": int((ids >= 0).sum()),
        "usable_cells": int(valid.sum()),
    }
    return NativeWindow(sensor, spec["product"], spec["scene_id"], timestamp, grid.crs, crop,
                        values.transpose(2, 0, 1), valid, wave[axis], selected_good, fwhm[axis],
                        ids, original, receipt)


def read_native_window(root, spec):
    """Decode a frozen native sensor specification through the shared entry point."""
    if not isinstance(spec, dict):
        raise ValueError("A frozen window specification object is required")
    kind = spec.get("format", "geotiff")
    if kind == "geotiff":
        return read_tiff_window(root, spec)
    readers = {"neon_hdf5": _neon, "emit_netcdf4": _emit}
    if kind not in readers:
        raise ValueError("Unrecognized frozen native format")
    return _read_product(Path(root).resolve(strict=True), spec, readers[kind])
