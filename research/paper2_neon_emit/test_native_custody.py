"""On-disk tests for native HDF5/NetCDF4 ingress, projected overlap, and custody scoring."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
import h5py
import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform as warp_transform
import shapely

from .adapter import BANDS, GRID_NM, spectral_indices
from .custody import SIGNED_CONTEXT, verify_release
from .frozen_pair import freeze, score
from .geometry_cli import run as geometry
from .native_window import EMIT_FLAGS, EMIT_QA, NEON_QA, read_native_window
from .paired_geometry import CommonGrid, _map_window, assess_pair
from .projected_overlap import AREA_TOLERANCE, map_projected
from .test_frozen_pair import FrozenPairFixture
from .tiff_window import NativeWindow


def _sha256_file(path):
    data = path.read_bytes()
    return {"path": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _write_neon_h5(
    path,
    *,
    site,
    crs_epsg,
    transform,
    reflectance_int16,
    wavelengths,
    fwhm,
    weather=None,
    selection=None,
    dates=None,
    date_code=20230724,
    scale=10000.0,
    nodata=-9999.0,
    units=b"Unitless",
    bad_windows=((1340.0, 1445.0), (1790.0, 1955.0)),
    map_info_override=None,
    wkt_override=None,
    wavelength_dtype=np.float32,
):
    """Create a self-contained synthetic NEON AOP DP3.30006.002 HDF5 tile."""
    height, width, count = reflectance_int16.shape
    assert count == BANDS["NEON"]
    crs = CRS.from_epsg(crs_epsg)
    wkt = crs.to_wkt() if wkt_override is None else wkt_override
    if map_info_override is None:
        map_info = (
            f"UTM, 1.000, 1.000, {transform.c:.6f}, {transform.f:.6f}, "
            f"{transform.a:.6f}, {-transform.e:.6f}, 13, North, WGS-84, units=Meters"
        )
    else:
        map_info = map_info_override
    if weather is None:
        weather = np.ones((height, width), dtype=np.uint8)
    if selection is None:
        selection = np.ones((height, width), dtype=np.int16)
    if dates is None:
        dates = np.full((height, width), date_code, dtype=np.int32)

    with h5py.File(path, "w") as h5:
        group = h5.create_group(f"{site}/Reflectance")
        for idx, bounds in enumerate(bad_windows, 1):
            if bounds is not None:
                group.attrs[f"Band_Window_{idx}_Nanometers"] = np.asarray(bounds, dtype=np.float64)
        ds = group.create_dataset("Reflectance_Data", data=reflectance_int16, dtype=np.int16)
        if scale is not None:
            ds.attrs["Scale_Factor"] = np.float64(scale)
        if nodata is not None:
            ds.attrs["Data_Ignore_Value"] = np.float64(nodata)
        if units is not None:
            ds.attrs["Units"] = np.bytes_(units) if isinstance(units, bytes) else units

        coords = group.create_group("Metadata/Coordinate_System")
        coords.create_dataset("EPSG Code", data=np.bytes_(str(crs_epsg).encode("ascii")))
        coords.create_dataset("Coordinate_System_String", data=np.bytes_(wkt.encode("utf-8")))
        coords.create_dataset("Map_Info", data=np.bytes_(map_info.encode("utf-8")))

        spectral = group.create_group("Metadata/Spectral_Data")
        spectral.create_dataset("Wavelength", data=np.asarray(wavelengths, dtype=wavelength_dtype))
        spectral.create_dataset("FWHM", data=np.asarray(fwhm, dtype=wavelength_dtype))

        ancillary = group.create_group("Metadata/Ancillary_Imagery")
        ancillary.create_dataset("Weather_Quality_Indicator", data=weather)
        ancillary.create_dataset("Data_Selection_Index", data=selection)
        ancillary.create_dataset("Acquisition_Date", data=dates)
    return _sha256_file(path)


def _attach_nc_dims(h5, dataset, dim_specs):
    for axis, (name, size) in enumerate(dim_specs):
        if name not in h5:
            scale_ds = h5.create_dataset(name, shape=(size,), dtype=np.float32)
            scale_ds.make_scale(name)
        else:
            scale_ds = h5[name]
        dataset.dims[axis].attach_scale(scale_ds)


def _write_emit_pair(
    rfl_path,
    mask_path,
    *,
    granule_id="EMIT_L2A_RFL_001_20230625T170814_2317611_005",
    mask_granule_id=None,
    crs_wkt=None,
    geotransform,
    glt_y,
    glt_x,
    swath_reflectance,
    wavelengths,
    fwhm,
    good_wavelengths=None,
    mask_flags=None,
    interpolated_bits=None,
    nodata=-9999.0,
    units="unitless",
    nc_properties=True,
    mask_band_names=None,
    rfl_dim_names=("downtrack", "crosstrack", "bands"),
    mask_dim_names=("downtrack", "crosstrack", "mask_bands"),
    packed_dim_names=("downtrack", "crosstrack", "packed_wavelength_bands"),
    mask_glt_override=None,
    extra_rfl_attrs=None,
):
    """Create a self-contained synthetic EMIT L2A V001 NetCDF4 reflectance + mask pair."""
    downtrack, crosstrack, count = swath_reflectance.shape
    assert count == BANDS["EMIT"]
    if crs_wkt is None:
        crs_wkt = CRS.from_epsg(4326).to_wkt()
    if mask_granule_id is None:
        mask_granule_id = granule_id.replace("_RFL_", "_MASK_", 1)
    if good_wavelengths is None:
        good_wavelengths = np.ones(count, dtype=np.int32)
    if mask_band_names is None:
        mask_band_names = [*EMIT_FLAGS, "AOD550", "H2O (g cm-2)", "Aggregate Flag"]
    if mask_flags is None:
        mask_flags = np.zeros((downtrack, crosstrack, len(mask_band_names)), dtype=np.float32)
    packed_bytes = (count + 7) // 8
    if interpolated_bits is None:
        packed = np.zeros((downtrack, crosstrack, packed_bytes), dtype=np.uint8)
    else:
        padded = np.zeros((downtrack, crosstrack, packed_bytes * 8), dtype=np.uint8)
        padded[..., :count] = interpolated_bits.astype(np.uint8)
        packed = np.packbits(padded, axis=-1, bitorder="big")

    with h5py.File(rfl_path, "w") as h5:
        if nc_properties:
            h5.attrs["_NCProperties"] = np.bytes_(b"version=2,netcdf=4.9.2,hdf5=1.14.6")
        h5.attrs["granule_id"] = np.bytes_(granule_id.encode("utf-8"))
        if crs_wkt is not None:
            h5.attrs["spatial_ref"] = np.bytes_(crs_wkt.encode("utf-8"))
        if geotransform is not None:
            h5.attrs["geotransform"] = np.asarray(geotransform, dtype=np.float64)
        loc = h5.create_group("location")
        loc.create_dataset("glt_y", data=np.asarray(glt_y, dtype=np.int32))
        loc.create_dataset("glt_x", data=np.asarray(glt_x, dtype=np.int32))
        sbp = h5.create_group("sensor_band_parameters")
        sbp.create_dataset("wavelengths", data=np.asarray(wavelengths, dtype=np.float32))
        sbp.create_dataset("fwhm", data=np.asarray(fwhm, dtype=np.float32))
        sbp.create_dataset("good_wavelengths", data=np.asarray(good_wavelengths, dtype=np.int32))
        rfl_ds = h5.create_dataset("reflectance", data=np.asarray(swath_reflectance, dtype=np.float32))
        rfl_ds.attrs["_FillValue"] = np.float32(nodata)
        rfl_ds.attrs["units"] = np.bytes_(units.encode("utf-8"))
        if extra_rfl_attrs:
            for key, value in extra_rfl_attrs.items():
                rfl_ds.attrs[key] = value
        _attach_nc_dims(
            h5, rfl_ds,
            ((rfl_dim_names[0], downtrack), (rfl_dim_names[1], crosstrack), (rfl_dim_names[2], count)),
        )

    m_glt_y, m_glt_x = (glt_y, glt_x) if mask_glt_override is None else mask_glt_override
    with h5py.File(mask_path, "w") as h5:
        if nc_properties:
            h5.attrs["_NCProperties"] = np.bytes_(b"version=2,netcdf=4.9.2,hdf5=1.14.6")
        h5.attrs["granule_id"] = np.bytes_(mask_granule_id.encode("utf-8"))
        if crs_wkt is not None:
            h5.attrs["spatial_ref"] = np.bytes_(crs_wkt.encode("utf-8"))
        if geotransform is not None:
            h5.attrs["geotransform"] = np.asarray(geotransform, dtype=np.float64)
        loc = h5.create_group("location")
        loc.create_dataset("glt_y", data=np.asarray(m_glt_y, dtype=np.int32))
        loc.create_dataset("glt_x", data=np.asarray(m_glt_x, dtype=np.int32))
        sbp = h5.create_group("sensor_band_parameters")
        sbp.create_dataset("mask_bands", data=np.asarray([n.encode("utf-8") for n in mask_band_names], dtype="S32"))
        mask_ds = h5.create_dataset("mask", data=np.asarray(mask_flags, dtype=np.float32))
        _attach_nc_dims(
            h5, mask_ds,
            ((mask_dim_names[0], downtrack), (mask_dim_names[1], crosstrack), (mask_dim_names[2], len(mask_band_names))),
        )
        packed_ds = h5.create_dataset("band_mask", data=packed)
        _attach_nc_dims(
            h5, packed_ds,
            ((packed_dim_names[0], downtrack), (packed_dim_names[1], crosstrack), (packed_dim_names[2], packed_bytes)),
        )
    return _sha256_file(rfl_path), _sha256_file(mask_path)


class CustodyReleaseTests(FrozenPairFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        external = TemporaryDirectory()
        self.addCleanup(external.cleanup)
        self.external_dir = Path(external.name)
        self.private_key = Ed25519PrivateKey.generate()
        self.public_bytes = self.private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.public_hex = self.public_bytes.hex()
        self.authority = "independent-custodian-v1"
        self.registration_id = "reg-niwo-2026-01"
        self.registry_path = self.external_dir / "custody-registry.json"
        self.write_registry([{
            "protocol_id": self.protocol_id,
            "authority": self.authority,
            "registration_id": self.registration_id,
            "ed25519_public_key": self.public_hex,
        }])

    def write_registry(self, registrations, path=None):
        target = self.registry_path if path is None else path
        target.write_text(json.dumps({"schema_version": 1, "registrations": registrations}), encoding="utf-8")
        return target

    def sign(self, release_sha256, *, key=None, context=SIGNED_CONTEXT):
        signer = self.private_key if key is None else key
        return signer.sign(context + bytes.fromhex(release_sha256)).hex()

    def make_custody_freeze_and_release(self):
        self.target["evidence_kind"] = "custody_release"
        self.plan["evidence_kind"] = "custody_release"
        self.seal_geometry()
        with self.forbid("confirmed.json"):
            ledger = self.run_freeze()
        release = self.release(ledger)
        payload = json.loads((self.root / release["path"]).read_bytes())
        payload["authority"] = self.authority
        release = self.write_json("custody-release.json", payload)
        return ledger, release

    def test_valid_custody_release_api_and_cli_scoring(self):
        _, release = self.make_custody_freeze_and_release()
        sig = self.sign(release["sha256"])
        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(self.registry_path)}):
            result = score(
                self.root, self.root / "predictions.json", self.root / release["path"],
                release["sha256"], custody_signature=sig,
            )
        self.assertEqual(result["independent_confirmation_units"], 2)
        self.assertEqual(result["confirmation_label_reads"], 1)
        self.assertEqual(result["custody_registration"], {
            "registration_id": self.registration_id,
            "authority": self.authority,
            "public_key_sha256": hashlib.sha256(self.public_bytes).hexdigest(),
        })
        json.dumps(result, allow_nan=False)

        output = self.external_dir / "custody-scores.json"
        env = {**os.environ, "PAPER2_CUSTODY_REGISTRY": str(self.registry_path)}
        completed = subprocess.run(
            [sys.executable, "-m", "research.paper2_neon_emit.frozen_pair", "score",
             "--root", str(self.root), "--prediction", str(self.root / "predictions.json"),
             "--release", str(self.root / release["path"]), "--release-sha256", release["sha256"],
             "--custody-signature", sig, "--output", str(output)],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        cli_result = json.loads(output.read_bytes())
        self.assertEqual(cli_result["independent_confirmation_units"], 2)
        self.assertEqual(cli_result["custody_registration"], result["custody_registration"])

    def test_missing_registry_or_signature_rejected_before_opening_labels(self):
        _, release = self.make_custody_freeze_and_release()
        sig = self.sign(release["sha256"])
        clean_env = {k: v for k, v in os.environ.items() if k != "PAPER2_CUSTODY_REGISTRY"}
        with patch.dict(os.environ, clean_env, clear=True), self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "operator registry"):
                score(self.root, self.root / "predictions.json", self.root / release["path"],
                      release["sha256"], custody_signature=sig)
        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(self.registry_path)}), self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "detached custodian signature"):
                score(self.root, self.root / "predictions.json", self.root / release["path"],
                      release["sha256"], custody_signature=None)

    def test_registry_inside_payload_or_symlinked_inside_rejected(self):
        _, release = self.make_custody_freeze_and_release()
        sig = self.sign(release["sha256"])
        inside = self.write_registry([{
            "protocol_id": self.protocol_id, "authority": self.authority,
            "registration_id": self.registration_id, "ed25519_public_key": self.public_hex,
        }], path=self.root / "inside-registry.json")
        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(inside)}), self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "outside the submitted payload"):
                score(self.root, self.root / "predictions.json", self.root / release["path"],
                      release["sha256"], custody_signature=sig)
        link_to_inside = self.external_dir / "link-in.json"
        link_to_inside.symlink_to(inside)
        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(link_to_inside)}), self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "outside the submitted payload"):
                score(self.root, self.root / "predictions.json", self.root / release["path"],
                      release["sha256"], custody_signature=sig)
        link_from_inside = self.root / "link-out.json"
        link_from_inside.symlink_to(self.registry_path)
        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(link_from_inside)}), self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "outside the submitted payload"):
                score(self.root, self.root / "predictions.json", self.root / release["path"],
                      release["sha256"], custody_signature=sig)

    def test_bad_signature_wrong_key_wrong_context_and_downgrade_rejected(self):
        ledger, release = self.make_custody_freeze_and_release()
        other_key = Ed25519PrivateKey.generate()
        bad_sigs = [
            self.sign(release["sha256"], key=other_key),
            self.sign(release["sha256"], context=b"wrong context\n"),
            self.sign(release["sha256"]).upper(),
            "00" * 63,
            self.sign("0" * 64),
        ]
        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(self.registry_path)}), self.forbid("confirmed.json"):
            for bad in bad_sigs:
                with self.assertRaises(ValueError):
                    score(self.root, self.root / "predictions.json", self.root / release["path"],
                          release["sha256"], custody_signature=bad)

        # Downgrade custody_release ledger to controlled_fixture in release.json.
        downgraded_payload = json.loads((self.root / release["path"]).read_bytes())
        downgraded_payload["evidence_kind"] = "controlled_fixture"
        downgraded = self.write_json("downgraded-release.json", downgraded_payload)
        with self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "does not bind"):
                score(self.root, self.root / "predictions.json", self.root / downgraded["path"],
                      downgraded["sha256"])

        # Passing custody_signature to a controlled_fixture release is rejected.
        self.target["evidence_kind"] = "controlled_fixture"
        self.plan["evidence_kind"] = "controlled_fixture"
        self.seal_geometry()
        fixture_release = self.release(self.run_freeze())
        with self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "Fixture receipts do not accept"):
                score(self.root, self.root / "predictions.json", self.root / fixture_release["path"],
                      fixture_release["sha256"], custody_signature=self.sign(fixture_release["sha256"]))

    def test_unauthorized_duplicate_and_malformed_registry_rejected(self):
        _, release = self.make_custody_freeze_and_release()
        sig = self.sign(release["sha256"])
        # Duplicate matching custodian
        dup_path = self.write_registry([
            {"protocol_id": self.protocol_id, "authority": self.authority,
             "registration_id": "r1", "ed25519_public_key": self.public_hex},
            {"protocol_id": self.protocol_id, "authority": self.authority,
             "registration_id": "r2", "ed25519_public_key": self.public_hex},
        ], path=self.external_dir / "dup.json")
        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(dup_path)}), self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "No unique authorized custodian"):
                score(self.root, self.root / "predictions.json", self.root / release["path"],
                      release["sha256"], custody_signature=sig)

        # Unregistered authority
        other_path = self.write_registry([
            {"protocol_id": self.protocol_id, "authority": "different-authority",
             "registration_id": "r1", "ed25519_public_key": self.public_hex},
        ], path=self.external_dir / "other.json")
        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(other_path)}), self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "No unique authorized custodian"):
                score(self.root, self.root / "predictions.json", self.root / release["path"],
                      release["sha256"], custody_signature=sig)

        # Malformed key in another entry of the registry
        bad_key_path = self.write_registry([
            {"protocol_id": self.protocol_id, "authority": self.authority,
             "registration_id": "r1", "ed25519_public_key": self.public_hex},
            {"protocol_id": "other", "authority": "other",
             "registration_id": "r2", "ed25519_public_key": "not-hex"},
        ], path=self.external_dir / "badkey.json")
        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(bad_key_path)}), self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "Invalid custody signing material"):
                score(self.root, self.root / "predictions.json", self.root / release["path"],
                      release["sha256"], custody_signature=sig)


class ProjectedOverlapTests(unittest.TestCase):
    def _make_window(self, crs, transform, data, valid=None, native_ids=None, sensor="NEON"):
        if data.ndim == 2:
            data = data[None, :, :]
        h, w = data.shape[1:]
        if valid is None:
            valid = np.ones((h, w), dtype=bool)
        if native_ids is None:
            native_ids = np.arange(h * w, dtype=np.int64).reshape(h, w)
        return NativeWindow(
            sensor=sensor, product="fixture", scene_id="scene-1",
            acquired_utc=None, crs=CRS.from_user_input(crs), transform=transform,
            reflectance=data.astype(np.float64), valid=valid,
            wavelengths_nm=np.array([650.0] * len(data)), good_bands=np.ones(len(data), dtype=bool),
            fwhm_nm=None, native_ids=native_ids, native_shape=(h, w), receipt={},
        )

    def test_rotated_affine_area_matches_independent_polygon_clipping(self):
        crs = "EPSG:32633"
        target_grid = CommonGrid(CRS.from_epsg(32633), from_origin(500000.0, 5500000.0, 10.0, 10.0), (4, 4))
        # Rotate a finer 5m grid by 30 degrees around a point covering the entire 40m x 40m target.
        src_transform = (
            Affine.translation(499970.0, 5500030.0)
            * Affine.rotation(30.0)
            * Affine.scale(5.0, -5.0)
        )
        rng = np.random.default_rng(2026)
        src_h, src_w = 24, 24
        src_data = rng.uniform(0.1, 0.9, size=(1, src_h, src_w))
        src_valid = np.ones((src_h, src_w), dtype=bool)
        # Invalidate one pixel near the middle of the target grid to test QA masking.
        inv_col, inv_row = ~src_transform * (target_grid.transform * (2.5, 2.5))
        bad_r, bad_c = int(np.floor(inv_row)), int(np.floor(inv_col))
        src_valid[bad_r, bad_c] = False

        view = self._make_window(crs, src_transform, src_data, valid=src_valid)
        rasters, eligible, ids, stats = _map_window(
            view, target_grid, [0], center_error_limit=0.5, role_groups=None, sampling="area",
        )
        self.assertEqual(stats["overlap_method"], "rotated_affine_footprints")
        np.testing.assert_allclose(stats["source_resolution_m"], [5.0, 5.0], atol=1e-12)
        self.assertFalse(eligible[2, 2])
        self.assertTrue(np.isnan(rasters[0, 2, 2]))

        # Independent analytic polygon intersection recalculation in local origin coordinates.
        ox, oy = target_grid.transform.c, target_grid.transform.f
        src_polys = []
        for r in range(src_h):
            for c in range(src_w):
                corners = []
                for dc, dr in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    cx, cy = src_transform * (c + dc, r + dr)
                    corners.append((cx - ox, cy - oy))
                src_polys.append((r, c, shapely.Polygon(corners)))

        for tr in range(4):
            for tc in range(4):
                x0, y1 = target_grid.transform * (tc, tr)
                x1, y0 = target_grid.transform * (tc + 1, tr + 1)
                tbox = shapely.box(x0 - ox, y0 - oy, x1 - ox, y1 - oy)
                area_total = 0.0
                area_valid = 0.0
                weighted = 0.0
                for r, c, poly in src_polys:
                    inter = tbox.intersection(poly).area / 100.0
                    if inter > 0:
                        area_total += inter
                        if src_valid[r, c]:
                            area_valid += inter
                            weighted += inter * src_data[0, r, c]
                expected_eligible = area_total >= 1 - AREA_TOLERANCE and area_valid >= 1 - AREA_TOLERANCE
                self.assertEqual(bool(eligible[tr, tc]), expected_eligible)
                if expected_eligible:
                    self.assertAlmostEqual(rasters[0, tr, tc], weighted, places=12)

    def test_90_degree_rotated_disjoint_roles_no_false_sliver_and_true_crossing_caught(self):
        crs = "EPSG:32633"
        target_grid = CommonGrid(CRS.from_epsg(32633), from_origin(500000.0, 5500000.0, 10.0, 10.0), (4, 4))
        # Exact 90-degree rotation of a 10m grid aligned to [500000..500040] x [5499960..5500000]:
        # cos(90 deg) ~ 6e-17 produces floating-point slivers on shared cell boundaries.
        rot90 = Affine.translation(500000.0, 5499960.0) * Affine.rotation(90.0) * Affine.scale(10.0, -10.0)
        view90 = self._make_window(crs, rot90, np.ones((1, 4, 4)) * 0.5)
        roles = np.array([[1, 1, 2, 2]] * 4, dtype=np.uint8)
        _, eligible, _, stats = map_projected(view90, target_grid, [0], 0.5, roles, "area")
        self.assertTrue(eligible.all())
        self.assertEqual(stats["shared_fit_confirm_native_ids"], 0)

        # Now shift by 5m in x so source cells genuinely straddle the fit/confirm boundary (col=2).
        rot90_shifted = Affine.translation(499995.0, 5499960.0) * Affine.rotation(90.0) * Affine.scale(10.0, -10.0)
        view_cross = self._make_window(crs, rot90_shifted, np.ones((1, 6, 6)) * 0.5)
        _, eligible_cross, _, stats_cross = map_projected(view_cross, target_grid, [0], 0.5, roles, "area")
        self.assertTrue(eligible_cross.all())
        self.assertGreater(stats_cross["shared_fit_confirm_native_ids"], 0)

    def test_cross_crs_utm13_and_wgs84_to_albers5070_independent_verification(self):
        # NIWO vicinity: EPSG:32613 -> EPSG:5070 60m grid
        x5070, y5070 = warp_transform("EPSG:32613", "EPSG:5070", [454500.0], [4431500.0])
        tx0 = np.floor(x5070[0] / 60.0) * 60.0
        ty0 = np.ceil(y5070[0] / 60.0) * 60.0
        target_grid = CommonGrid(CRS.from_epsg(5070), from_origin(tx0, ty0, 60.0, 60.0), (4, 4))

        # Build UTM 13N source covering target_grid with 30m cells.
        src_transform = from_origin(453500.0, 4432500.0, 30.0, 30.0)
        src_h, src_w = 60, 60
        rows, cols = np.indices((src_h, src_w))
        # Two-value step field in source columns so area-weighting is nontrivial.
        step = np.where(cols < 30, 0.25, 0.75)[None, :, :]
        const = np.full((1, src_h, src_w), 0.42)
        view = self._make_window("EPSG:32613", src_transform, np.concatenate([const, step], axis=0))
        rasters, eligible, _, stats = _map_window(view, target_grid, [0, 1], 0.5, None, sampling="area")
        self.assertEqual(stats["overlap_method"], "local_reprojected_densified_footprints")
        self.assertIsNone(stats["source_resolution_m"])
        np.testing.assert_allclose(stats["source_affine_step_in_crs_units"], [30.0, 30.0])
        self.assertTrue(eligible.all())
        # Constant field must reproduce to machine precision.
        np.testing.assert_allclose(rasters[0], 0.42, atol=1e-12)

        # Independent verification of one target cell (1, 1) on the step field.
        x0, y1 = target_grid.transform * (1, 1)
        x1, y0 = target_grid.transform * (2, 2)
        tbox = shapely.box(x0, y0, x1, y1)
        # Project target box corners back to UTM to narrow candidate pixels.
        ux, uy = warp_transform("EPSG:5070", "EPSG:32613", [x0, x1, x1, x0], [y1, y1, y0, y0])
        c_lo, r_hi = ~src_transform * (min(ux), min(uy))
        c_hi, r_lo = ~src_transform * (max(ux), max(uy))
        expected = 0.0
        for r in range(max(0, int(np.floor(r_lo)) - 2), min(src_h, int(np.ceil(r_hi)) + 2)):
            for c in range(max(0, int(np.floor(c_lo)) - 2), min(src_w, int(np.ceil(c_hi)) + 2)):
                px, py = [], []
                for dc, dr in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    cx, cy = src_transform * (c + dc, r + dr)
                    px.append(cx)
                    py.append(cy)
                ax, ay = warp_transform("EPSG:32613", "EPSG:5070", px, py)
                inter = tbox.intersection(shapely.Polygon(list(zip(ax, ay)))).area / 3600.0
                if inter > 0:
                    expected += inter * step[0, r, c]
        self.assertAlmostEqual(rasters[1, 1, 1], expected, places=7)

    def test_projected_overlap_rejects_oversized_and_high_curvature_chips(self):
        target_grid = CommonGrid(CRS.from_epsg(5070), from_origin(-800000.0, 1900000.0, 60.0, 60.0), (2, 2))
        # Oversized source chip (> 1_000_000 pixels)
        big_valid = np.ones((1001, 1001), dtype=bool)
        big_view = NativeWindow(
            sensor="NEON", product="p", scene_id="s", acquired_utc=None,
            crs=CRS.from_epsg(32613), transform=from_origin(454000.0, 4431000.0, 1.0, 1.0),
            reflectance=np.zeros((1, 1001, 1001)), valid=big_valid,
            wavelengths_nm=np.array([650.0]), good_bands=np.array([True]),
            fwhm_nm=None, native_ids=np.zeros((1001, 1001), dtype=np.int64),
            native_shape=(1001, 1001), receipt={},
        )
        with self.assertRaisesRegex(ValueError, "smaller bounded chip"):
            map_projected(big_view, target_grid, [0], 0.5, None, "area")

        # Giant 20-degree EPSG:4326 cells projected to EPSG:5070 exceed curvature tolerance.
        curved_view = self._make_window(
            "EPSG:4326", from_origin(-115.0, 50.0, 20.0, 20.0), np.ones((1, 2, 2)) * 0.5,
        )
        with self.assertRaisesRegex(ValueError, "curvature"):
            map_projected(curved_view, target_grid, [0], 0.5, None, "area")


class NativeProductIngressTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        ext = TemporaryDirectory()
        self.addCleanup(ext.cleanup)
        self.ext = Path(ext.name)

        self.neon_wave = 380.0 + 5.0 * np.arange(BANDS["NEON"], dtype=np.float64)
        self.neon_fwhm = np.full(BANDS["NEON"], 5.5, dtype=np.float64)
        self.emit_wave = 381.0 + 7.5 * np.arange(BANDS["EMIT"], dtype=np.float64)
        self.emit_fwhm = np.full(BANDS["EMIT"], 7.4, dtype=np.float64)
        neon_good = np.ones(BANDS["NEON"], dtype=bool)
        neon_good &= (self.neon_wave < 1340.0) | (self.neon_wave > 1445.0)
        neon_good &= (self.neon_wave < 1790.0) | (self.neon_wave > 1955.0)
        neon_good[-10:] = False
        self.neon_good = neon_good
        self.emit_good = np.ones(BANDS["EMIT"], dtype=bool)

        lo_n, hi_n, _ = spectral_indices("NEON", self.neon_wave, self.neon_good)
        lo_e, hi_e, _ = spectral_indices("EMIT", self.emit_wave, self.emit_good)
        self.neon_cols = np.union1d(lo_n, hi_n).tolist()
        self.emit_cols = np.union1d(lo_e, hi_e).tolist()

    def _spectral_profile(self, wavelengths, klass):
        # Identical value at 650 nm so geometric registration is class-invariant,
        # while the C8 shape descriptor cleanly separates class 0 and class 1.
        t = np.clip((wavelengths - 450.0) / 550.0, 0.0, 1.0)
        curve = (0.2 + 0.2 * t**2) if klass == 0 else (0.2 + 0.2 * (1.0 - (1.0 - t) ** 2))
        at_650 = (0.2 + 0.2 * ((650.0 - 450.0) / 550.0) ** 2) if klass == 0 else (
            0.2 + 0.2 * (1.0 - (1.0 - (650.0 - 450.0) / 550.0) ** 2)
        )
        return curve / at_650

    def _texture(self, x, y, x0, y0):
        u = (x - x0) / 60.0
        v = (y0 - y) / 60.0
        return (
            0.25
            + 0.06 * np.sin(0.55 * u + 0.35 * v)
            + 0.05 * np.cos(0.42 * u - 0.61 * v)
            + 0.04 * np.sin(0.9 * u - 0.2 * v) * np.cos(0.3 * u + 0.75 * v)
        )

    def test_neon_hdf5_ingress_qa_scaling_and_rejections(self):
        crs_epsg = 32613
        shape = (10, 12)
        transform = from_origin(454000.0, 4431000.0, 30.0, 30.0)
        cube = np.full((*shape, BANDS["NEON"]), 3500, dtype=np.int16)
        cube[2, 3, self.neon_cols[0]] = -9999  # NoData in selected good band
        weather = np.ones(shape, dtype=np.uint8)
        weather[2, 4] = 2  # Yellow weather -> fail
        selection = np.ones(shape, dtype=np.int16)
        selection[2, 5] = 0  # Fill flightline -> fail
        dates = np.full(shape, 20230724, dtype=np.int32)
        dates[2, 6] = 20230815  # Different flightline date -> fail

        scene = "NEON_D13_NIWO_DP3_454000_4431000_bidirectional_reflectance"
        path = self.root / f"{scene}.h5"
        asset = _write_neon_h5(
            path, site="NIWO", crs_epsg=crs_epsg, transform=transform,
            reflectance_int16=cube, wavelengths=self.neon_wave, fwhm=self.neon_fwhm,
            weather=weather, selection=selection, dates=dates,
        )
        spec = {
            "format": "neon_hdf5", "sensor": "NEON", "product": "DP3.30006.002",
            "site": "NIWO", "scene_id": scene, "acquired_utc": "2023-07-24T00:00:00Z",
            "acquisition_precision": "day", "reflectance_unit": "1",
            "grid": {"crs": f"EPSG:{crs_epsg}", "transform": list(transform)[:6], "shape": list(shape)},
            "window": [1, 1, 8, 10], "native_columns": self.neon_cols,
            "divisor": 10000, "nodata": -9999,
            "required_quality_layers": list(NEON_QA), "asset": asset,
        }
        window = read_native_window(self.root, spec)
        self.assertEqual(window.reflectance.shape, (len(self.neon_cols), 8, 10))
        self.assertEqual(window.wavelengths_nm.dtype, np.float64)
        self.assertEqual(window.fwhm_nm.dtype, np.float64)
        self.assertEqual(window.receipt["cells_read"], 80)
        self.assertEqual(window.receipt["quality_passing_cells"], 77)
        self.assertEqual(window.receipt["numeric_passing_cells"], 79)
        self.assertEqual(window.receipt["usable_cells"], 76)
        self.assertEqual(window.receipt["observed_acquisition_date_codes"], [20230724, 20230815])
        # Window offset (1,1) maps global (2,3..6) to local (1,2..5).
        for local_c in (2, 3, 4, 5):
            self.assertFalse(window.valid[1, local_c])
            self.assertTrue(np.isnan(window.reflectance[:, 1, local_c]).all())
        self.assertTrue(window.valid[0, 0])
        np.testing.assert_allclose(window.reflectance[:, 0, 0], 0.35, atol=1e-12)
        json.dumps(window.receipt, allow_nan=False)

        # Negative rejections: duplicate QA layers, wrong precision, missing Band_Window, SoftLink, rotated Map_Info
        with self.assertRaisesRegex(ValueError, "Complete NEON"):
            read_native_window(self.root, {**spec, "required_quality_layers": [*NEON_QA, NEON_QA[0]]})
        with self.assertRaisesRegex(ValueError, "day precision"):
            read_native_window(self.root, {**spec, "acquisition_precision": "instant"})
        with self.assertRaisesRegex(ValueError, "encoding and NoData"):
            read_native_window(self.root, {**spec, "divisor": True})

        missing_bw = self.root / f"{scene}_bw.h5"
        bw_asset = _write_neon_h5(
            missing_bw, site="NIWO", crs_epsg=crs_epsg, transform=transform,
            reflectance_int16=cube, wavelengths=self.neon_wave, fwhm=self.neon_fwhm,
            bad_windows=(None, (1790.0, 1955.0)),
        )
        # Rename back to legal NEON filename in subdir to hit Band_Window check.
        sub = self.root / "bad_bw"
        sub.mkdir()
        moved = sub / f"{scene}.h5"
        missing_bw.rename(moved)
        with self.assertRaisesRegex(ValueError, "Missing native metadata Band_Window_1_Nanometers"):
            read_native_window(self.root, {**spec, "asset": {**bw_asset, "path": f"bad_bw/{scene}.h5"}})

        # SoftLink injection must be refused.
        sub_link = self.root / "bad_link"
        sub_link.mkdir()
        link_file = sub_link / f"{scene}.h5"
        _write_neon_h5(
            link_file, site="NIWO", crs_epsg=crs_epsg, transform=transform,
            reflectance_int16=cube, wavelengths=self.neon_wave, fwhm=self.neon_fwhm,
        )
        with h5py.File(link_file, "a") as h5:
            del h5["NIWO/Reflectance/Metadata/Ancillary_Imagery/Weather_Quality_Indicator"]
            h5["NIWO/Reflectance/Metadata/Ancillary_Imagery/Weather_Quality_Indicator"] = h5py.SoftLink(
                "/NIWO/Reflectance/Metadata/Ancillary_Imagery/Data_Selection_Index"
            )
        link_asset = {**_sha256_file(link_file), "path": f"bad_link/{scene}.h5"}
        with self.assertRaisesRegex(ValueError, "externally linked"):
            read_native_window(self.root, {**spec, "asset": link_asset})

        # Rotated Map_Info must be refused.
        sub_rot = self.root / "bad_rot"
        sub_rot.mkdir()
        rot_file = sub_rot / f"{scene}.h5"
        rot_asset = _write_neon_h5(
            rot_file, site="NIWO", crs_epsg=crs_epsg, transform=transform,
            reflectance_int16=cube, wavelengths=self.neon_wave, fwhm=self.neon_fwhm,
            map_info_override="UTM, 1.0, 1.0, 454000, 4431000, 30, 30, 13, North, WGS-84, rotation=15",
        )
        with self.assertRaisesRegex(ValueError, "Map_Info"):
            read_native_window(self.root, {**spec, "asset": {**rot_asset, "path": f"bad_rot/{scene}.h5"}})

        # Truncated HDF5 with valid header & matching SHA-256 must raise ValueError.
        trunc = self.root / "trunc"
        trunc.mkdir()
        trunc_file = trunc / f"{scene}.h5"
        trunc_file.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 64)
        trunc_asset = {**_sha256_file(trunc_file), "path": f"trunc/{scene}.h5"}
        with self.assertRaisesRegex(ValueError, "Invalid or unreadable HDF5"):
            read_native_window(self.root, {**spec, "asset": trunc_asset})

    def test_emit_netcdf4_ingress_glt_band_mask_and_rejections(self):
        granule = "EMIT_L2A_RFL_001_20230625T170814_2317611_005"
        out_shape = (6, 6)
        raw_shape = (8, 8)
        geotransform = (-105.55, 0.0005, 0.0, 40.04, 0.0, -0.0005)
        glt_y = np.arange(1, 7, dtype=np.int32)[:, None] * np.ones((1, 6), dtype=np.int32)
        glt_x = np.ones((6, 1), dtype=np.int32) * np.arange(1, 7, dtype=np.int32)[None, :]
        # Cell (0,0) has 0-fill GLT; cell (0,2) duplicates raw pixel (1,2) from cell (0,1).
        glt_y[0, 0] = 0
        glt_x[0, 0] = 0
        glt_y[0, 2] = glt_y[0, 1]
        glt_x[0, 2] = glt_x[0, 1]

        swath = np.full((*raw_shape, BANDS["EMIT"]), 0.25, dtype=np.float32)
        # Raw (2, 2) -> output (1, 1): fill value in first selected column
        swath[1, 1, self.emit_cols[0]] = -9999.0
        # Raw (2, 3) -> output (1, 2): cloud flag set
        mask_flags = np.zeros((*raw_shape, 8), dtype=np.float32)
        mask_flags[1, 2, 0] = 1.0
        # Raw (2, 4) -> output (1, 3): band_mask interpolated bit set on a selected column
        interp = np.zeros((*raw_shape, BANDS["EMIT"]), dtype=np.uint8)
        interp[1, 3, self.emit_cols[2]] = 1
        # Raw (2, 5) -> output (1, 4): band_mask bit set on an UNSELECTED column (must remain valid!)
        unselected = next(i for i in range(BANDS["EMIT"]) if i not in self.emit_cols)
        interp[1, 4, unselected] = 1

        rfl_path = self.root / f"{granule}.nc"
        mask_path = self.root / f"{granule.replace('_RFL_', '_MASK_', 1)}.nc"
        rfl_asset, mask_asset = _write_emit_pair(
            rfl_path, mask_path, granule_id=granule, geotransform=geotransform,
            glt_y=glt_y, glt_x=glt_x, swath_reflectance=swath,
            wavelengths=self.emit_wave, fwhm=self.emit_fwhm,
            mask_flags=mask_flags, interpolated_bits=interp,
        )
        affine = Affine.from_gdal(*geotransform)
        spec = {
            "format": "emit_netcdf4", "sensor": "EMIT", "product": "EMITL2ARFL.001",
            "scene_id": granule, "acquired_utc": "2023-06-25T17:08:14Z",
            "acquisition_precision": "instant", "reflectance_unit": "1",
            "grid": {"crs": "EPSG:4326", "transform": list(affine)[:6], "shape": list(out_shape)},
            "window": [0, 0, *out_shape], "native_shape": list(raw_shape),
            "native_columns": self.emit_cols, "nodata": -9999.0,
            "required_quality_layers": list(EMIT_QA), "asset": rfl_asset, "mask": mask_asset,
        }
        window = read_native_window(self.root, spec)
        self.assertEqual(window.reflectance.shape, (len(self.emit_cols), *out_shape))
        self.assertEqual(window.wavelengths_nm.dtype, np.float64)
        self.assertEqual(window.native_ids[0, 0], -1)
        self.assertEqual(window.native_ids[0, 1], window.native_ids[0, 2])
        self.assertEqual(window.receipt["duplicate_lookup_cells"], 1)
        self.assertFalse(window.valid[0, 0])  # GLT 0-fill
        self.assertFalse(window.valid[1, 1])  # _FillValue
        self.assertFalse(window.valid[1, 2])  # Cloud flag
        self.assertFalse(window.valid[1, 3])  # band_mask interpolated bit on selected band
        self.assertTrue(window.valid[1, 4])   # band_mask bit only on unselected band
        np.testing.assert_allclose(window.reflectance[:, 1, 4], 0.25, atol=1e-6)
        json.dumps(window.receipt, allow_nan=False)

        # Negative rejections: sub-second timestamp, missing _NCProperties, missing geotransform,
        # GLT mismatch between RFL & MASK, GLT out of swath bounds, wrong dimension scale, scale_factor attr.
        with self.assertRaisesRegex(ValueError, "identities or acquisition"):
            read_native_window(self.root, {**spec, "acquired_utc": "2023-06-25T17:08:14.500000Z"})

        bad_cases = [
            ("no_ncprops", {"nc_properties": False}, "NetCDF4 storage"),
            ("no_geo", {"geotransform": None}, "Missing native metadata geotransform"),
            ("glt_diff", {"mask_glt_override": (glt_y.copy(), np.where(glt_x > 0, 1, 0))}, "GLT chips differ"),
            ("glt_oob", {"glt_y": np.full(out_shape, raw_shape[0] + 1, dtype=np.int32)}, "outside the original swath"),
            ("bad_dim", {"rfl_dim_names": ("y", "x", "bands")}, "dimension mismatch"),
            ("bad_mask_names", {"mask_band_names": ["Wrong"] * 8}, "flag definitions differ"),
            ("scaled_rfl", {"extra_rfl_attrs": {"scale_factor": np.float32(0.0001)}}, "radiometry, NoData or mask"),
        ]
        for tag, overrides, pattern in bad_cases:
            r_p = self.root / f"{tag}_rfl.nc"
            m_p = self.root / f"{tag}_mask.nc"
            params = dict(
                granule_id=granule, geotransform=geotransform, glt_y=glt_y, glt_x=glt_x,
                swath_reflectance=swath, wavelengths=self.emit_wave, fwhm=self.emit_fwhm,
            )
            params.update(overrides)
            ra, ma = _write_emit_pair(r_p, m_p, **params)
            with self.assertRaisesRegex(ValueError, pattern):
                read_native_window(self.root, {**spec, "asset": ra, "mask": ma})

    def test_end_to_end_cross_crs_native_pair_geometry_freeze_and_custody_score(self):
        # Real NIWO / TEAK CRS geometry projected onto a common EPSG:5070 60m grid.
        tx_c, ty_c = warp_transform("EPSG:32613", "EPSG:5070", [454500.0], [4431500.0])
        tx0 = float(np.floor(tx_c[0] / 60.0) * 60.0)
        ty0 = float(np.ceil(ty_c[0] / 60.0) * 60.0)
        grid_shape = (24, 32)
        target_transform = from_origin(tx0, ty0, 60.0, 60.0)
        target_grid_spec = {"crs": "EPSG:5070", "transform": list(target_transform)[:6], "shape": list(grid_shape)}

        # Compute target grid bounding box in EPSG:32613 (NIWO NEON) and EPSG:4326 (NIWO EMIT).
        bx = [tx0, tx0 + grid_shape[1] * 60.0, tx0 + grid_shape[1] * 60.0, tx0]
        by = [ty0, ty0, ty0 - grid_shape[0] * 60.0, ty0 - grid_shape[0] * 60.0]
        ux, uy = warp_transform("EPSG:5070", "EPSG:32613", bx, by)
        neon_x0 = float(np.floor((min(ux) - 240.0) / 30.0) * 30.0)
        neon_y0 = float(np.ceil((max(uy) + 240.0) / 30.0) * 30.0)
        neon_w = int(np.ceil((max(ux) + 240.0 - neon_x0) / 30.0))
        neon_h = int(np.ceil((neon_y0 - (min(uy) - 240.0)) / 30.0))
        neon_tf = from_origin(neon_x0, neon_y0, 30.0, 30.0)

        lon, lat = warp_transform("EPSG:5070", "EPSG:4326", bx, by)
        dlon, dlat = 0.0005, 0.0005
        emit_x0 = float(np.floor((min(lon) - 4 * dlon) / dlon) * dlon)
        emit_y0 = float(np.ceil((max(lat) + 4 * dlat) / dlat) * dlat)
        emit_w = int(np.ceil((max(lon) + 4 * dlon - emit_x0) / dlon))
        emit_h = int(np.ceil((emit_y0 - (min(lat) - 4 * dlat)) / dlat))
        emit_geo = (emit_x0, dlon, 0.0, emit_y0, 0.0, -dlat)
        emit_tf = Affine.from_gdal(*emit_geo)

        centres = [(5, 5), (16, 5), (5, 22), (16, 22)]
        neon_classes = (0, 1, 0, 1)
        emit_classes = (0, 1, 1, 1)
        truth = (0, 1, 1, 0)

        def assign_classes(x_5070, y_5070, assignments):
            tc = (x_5070 - tx0) / 60.0
            tr = (ty0 - y_5070) / 60.0
            labels = np.zeros(x_5070.shape, dtype=np.int8)
            for (cr, cc), klass in assignments:
                in_patch = (tr >= cr - 4.0) & (tr <= cr + 5.0) & (tc >= cc - 4.0) & (tc <= cc + 5.0)
                labels[in_patch] = klass
            return labels

        # Build NIWO NEON HDF5
        nr, nc = np.indices((neon_h, neon_w))
        nx, ny = neon_tf * (nc + 0.5, nr + 0.5)
        nx5, ny5 = warp_transform("EPSG:32613", "EPSG:5070", nx.ravel(), ny.ravel())
        nx5 = np.asarray(nx5).reshape(neon_h, neon_w)
        ny5 = np.asarray(ny5).reshape(neon_h, neon_w)
        n_tex = self._texture(nx5, ny5, tx0, ty0)
        n_cls = assign_classes(nx5, ny5, list(zip(centres, neon_classes)))
        n_prof = np.stack([self._spectral_profile(self.neon_wave, 0), self._spectral_profile(self.neon_wave, 1)])
        neon_cube = np.rint(n_prof[n_cls] * n_tex[:, :, None] * 10000.0).astype(np.int16)

        niwo_scene = "NEON_D13_NIWO_DP3_454000_4431000_bidirectional_reflectance"
        niwo_neon_asset = _write_neon_h5(
            self.root / f"{niwo_scene}.h5", site="NIWO", crs_epsg=32613, transform=neon_tf,
            reflectance_int16=neon_cube, wavelengths=self.neon_wave, fwhm=self.neon_fwhm,
            date_code=20230626,
        )

        # Build NIWO EMIT NetCDF4 (1-to-1 GLT into swath)
        er, ec = np.indices((emit_h, emit_w))
        ex, ey = emit_tf * (ec + 0.5, er + 0.5)
        ex5, ey5 = warp_transform("EPSG:4326", "EPSG:5070", ex.ravel(), ey.ravel())
        ex5 = np.asarray(ex5).reshape(emit_h, emit_w)
        ey5 = np.asarray(ey5).reshape(emit_h, emit_w)
        e_tex = self._texture(ex5, ey5, tx0, ty0)
        e_cls = assign_classes(ex5, ey5, list(zip(centres, emit_classes)))
        e_prof = np.stack([self._spectral_profile(self.emit_wave, 0), self._spectral_profile(self.emit_wave, 1)])
        emit_swath = (e_prof[e_cls] * e_tex[:, :, None]).astype(np.float32)
        glt_y = (er + 1).astype(np.int32)
        glt_x = (ec + 1).astype(np.int32)

        emit_scene = "EMIT_L2A_RFL_001_20230625T170814_2317611_005"
        emit_rfl_asset, emit_mask_asset = _write_emit_pair(
            self.root / f"{emit_scene}.nc",
            self.root / f"{emit_scene.replace('_RFL_', '_MASK_', 1)}.nc",
            granule_id=emit_scene, geotransform=emit_geo, glt_y=glt_y, glt_x=glt_x,
            swath_reflectance=emit_swath, wavelengths=self.emit_wave, fwhm=self.emit_fwhm,
        )

        target_manifest = {
            "schema_version": 1, "protocol_id": "niwo-native-cross-crs-v1",
            "evidence_kind": "custody_release", "quality_scope": "provider_quality",
            "views": [
                {
                    "format": "neon_hdf5", "sensor": "NEON", "product": "DP3.30006.002",
                    "site": "NIWO", "scene_id": niwo_scene, "acquired_utc": "2023-06-26T00:00:00Z",
                    "acquisition_precision": "day", "reflectance_unit": "1",
                    "grid": {"crs": "EPSG:32613", "transform": list(neon_tf)[:6], "shape": [neon_h, neon_w]},
                    "window": [0, 0, neon_h, neon_w], "native_columns": self.neon_cols,
                    "divisor": 10000, "nodata": -9999,
                    "required_quality_layers": list(NEON_QA), "asset": niwo_neon_asset,
                },
                {
                    "format": "emit_netcdf4", "sensor": "EMIT", "product": "EMITL2ARFL.001",
                    "scene_id": emit_scene, "acquired_utc": "2023-06-25T17:08:14Z",
                    "acquisition_precision": "instant", "reflectance_unit": "1",
                    "grid": {"crs": "EPSG:4326", "transform": list(emit_tf)[:6], "shape": [emit_h, emit_w]},
                    "window": [0, 0, emit_h, emit_w], "native_shape": [emit_h, emit_w],
                    "native_columns": self.emit_cols, "nodata": -9999.0,
                    "required_quality_layers": list(EMIT_QA),
                    "asset": emit_rfl_asset, "mask": emit_mask_asset,
                },
            ],
            "comparison": {
                "grid": target_grid_spec, "max_day_gap": 2, "max_center_error_px": 0.5, "window_side": 7,
                "registration": {
                    "centers_nm": [650], "max_band_delta_nm": 4, "search_radius_px": 3,
                    "tolerance_px": 0, "minimum_overlap": 40, "minimum_score": 0.8, "peak_margin": 0.05,
                },
                "roles": [
                    {"unit": "niwo-west", "role": "confirm", "bounds": [0, 0, 24, 16]},
                    {"unit": "niwo-east", "role": "confirm", "bounds": [0, 16, 24, 32]},
                ],
            },
        }
        target_manifest_path = self.root / "target-manifest.json"
        target_manifest_path.write_text(json.dumps(target_manifest), encoding="utf-8")
        geo_receipt = geometry(target_manifest_path, self.root)
        self.assertEqual(geo_receipt["geometry"]["registration_and_input_prechecks"], "passed", geo_receipt["geometry"])
        self.assertEqual(geo_receipt["geometry"]["sensor_grids"][0]["overlap_method"], "local_reprojected_densified_footprints")
        self.assertEqual(geo_receipt["geometry"]["sensor_grids"][1]["overlap_method"], "local_reprojected_densified_footprints")
        self.assertEqual((geo_receipt["label_reads"], geo_receipt["query_reads"]), (0, 0))
        geo_path = self.root / "target-geometry.json"
        geo_path.write_text(json.dumps(geo_receipt, allow_nan=False), encoding="utf-8")

        # Build disjoint TEAK source NEON HDF5 (EPSG:32611 -> disjoint EPSG:5070 60m grid)
        sx_c, sy_c = warp_transform("EPSG:32611", "EPSG:5070", [315500.0], [4096500.0])
        sx0 = float(np.floor(sx_c[0] / 60.0) * 60.0)
        sy0 = float(np.ceil(sy_c[0] / 60.0) * 60.0)
        source_transform = from_origin(sx0, sy0, 60.0, 60.0)
        src_shape = (24, 24)
        sbx = [sx0, sx0 + src_shape[1] * 60.0, sx0 + src_shape[1] * 60.0, sx0]
        sby = [sy0, sy0, sy0 - src_shape[0] * 60.0, sy0 - src_shape[0] * 60.0]
        sux, suy = warp_transform("EPSG:5070", "EPSG:32611", sbx, sby)
        teak_x0 = float(np.floor((min(sux) - 240.0) / 30.0) * 30.0)
        teak_y0 = float(np.ceil((max(suy) + 240.0) / 30.0) * 30.0)
        teak_w = int(np.ceil((max(sux) + 240.0 - teak_x0) / 30.0))
        teak_h = int(np.ceil((teak_y0 - (min(suy) - 240.0)) / 30.0))
        teak_tf = from_origin(teak_x0, teak_y0, 30.0, 30.0)

        sr, sc = np.indices((teak_h, teak_w))
        sx, sy = teak_tf * (sc + 0.5, sr + 0.5)
        sx5, sy5 = warp_transform("EPSG:32611", "EPSG:5070", sx.ravel(), sy.ravel())
        sx5 = np.asarray(sx5).reshape(teak_h, teak_w)
        sy5 = np.asarray(sy5).reshape(teak_h, teak_w)
        s_tex = self._texture(sx5, sy5, sx0, sy0)
        src_centres = [(6, 6), (15, 6), (15, 15)]
        src_truth = (0, 1, 1)
        stc = (sx5 - sx0) / 60.0
        str_ = (sy0 - sy5) / 60.0
        s_cls = np.zeros(sx5.shape, dtype=np.int8)
        for (cr, cc), klass in zip(src_centres, src_truth):
            in_p = (str_ >= cr - 4.0) & (str_ <= cr + 5.0) & (stc >= cc - 4.0) & (stc <= cc + 5.0)
            s_cls[in_p] = klass
        teak_cube = np.rint(n_prof[s_cls] * s_tex[:, :, None] * 10000.0).astype(np.int16)

        teak_scene = "NEON_D17_TEAK_DP3_315000_4096000_bidirectional_reflectance"
        teak_asset = _write_neon_h5(
            self.root / f"{teak_scene}.h5", site="TEAK", crs_epsg=32611, transform=teak_tf,
            reflectance_int16=teak_cube, wavelengths=self.neon_wave, fwhm=self.neon_fwhm,
            date_code=20230710,
        )

        source_points = self.root / "teak-source-points.json"
        source_points.write_text(json.dumps({
            "items": [
                {"id": f"teak-{i}", "unit": "teak-fit", "row": r, "col": c, "truth": t}
                for i, ((r, c), t) in enumerate(zip(src_centres, src_truth))
            ]
        }), encoding="utf-8")

        eval_plan = {
            "schema_version": 1, "protocol_id": "niwo-native-cross-crs-v1",
            "evidence_kind": "custody_release",
            "target_manifest": {"path": "target-manifest.json",
                                "sha256": hashlib.sha256(target_manifest_path.read_bytes()).hexdigest()},
            "target_geometry": {"path": "target-geometry.json",
                                "sha256": hashlib.sha256(geo_path.read_bytes()).hexdigest()},
            "axes": {
                "NEON": {
                    "wavelengths_nm": geo_receipt["inputs"][0]["full_wavelengths_nm"],
                    "good_bands": geo_receipt["inputs"][0]["full_good_bands"],
                    "native_columns": self.neon_cols,
                },
                "EMIT": {
                    "wavelengths_nm": geo_receipt["inputs"][1]["full_wavelengths_nm"],
                    "good_bands": geo_receipt["inputs"][1]["full_good_bands"],
                    "native_columns": self.emit_cols,
                },
            },
            "source": {
                "view": {
                    "format": "neon_hdf5", "sensor": "NEON", "product": "DP3.30006.002",
                    "site": "TEAK", "scene_id": teak_scene, "acquired_utc": "2023-07-10T00:00:00Z",
                    "acquisition_precision": "day", "reflectance_unit": "1",
                    "grid": {"crs": "EPSG:32611", "transform": list(teak_tf)[:6], "shape": [teak_h, teak_w]},
                    "window": [0, 0, teak_h, teak_w], "native_columns": self.neon_cols,
                    "divisor": 10000, "nodata": -9999,
                    "required_quality_layers": list(NEON_QA), "asset": teak_asset,
                },
                "grid": {"crs": "EPSG:5070", "transform": list(source_transform)[:6], "shape": list(src_shape)},
                "roles": [{"unit": "teak-fit", "role": "fit", "bounds": [0, 0, *src_shape]}],
                "points": {"path": "teak-source-points.json",
                           "sha256": hashlib.sha256(source_points.read_bytes()).hexdigest()},
            },
            "target_centres": [
                {"id": f"niwo-{i}", "unit": ("niwo-west" if i < 2 else "niwo-east"), "row": r, "col": c}
                for i, (r, c) in enumerate(centres)
            ],
            "bootstrap": {"draws": 32, "seed": 2026},
        }
        plan_path = self.root / "eval-plan.json"
        plan_path.write_text(json.dumps(eval_plan), encoding="utf-8")
        plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()

        # Tampering axes against embedded full_wavelengths_nm must fail before source label read.
        bad_plan = json.loads(plan_path.read_bytes())
        bad_plan["axes"]["NEON"]["wavelengths_nm"][0] += 1.0
        bad_plan_path = self.root / "bad-eval-plan.json"
        bad_plan_path.write_text(json.dumps(bad_plan), encoding="utf-8")
        bad_sha = hashlib.sha256(bad_plan_path.read_bytes()).hexdigest()
        original_open = Path.open

        def forbid_source(path, *args, **kwargs):
            if path.name == "teak-source-points.json":
                raise AssertionError("Source points opened despite embedded axis mismatch")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", forbid_source):
            with self.assertRaisesRegex(ValueError, "embedded full native axis"):
                freeze(self.root, bad_plan_path, bad_sha)

        # Freeze valid native cross-CRS evaluation plan.
        ledger = freeze(self.root, plan_path, plan_sha)
        self.assertEqual(ledger["confirmation_label_reads"], 0)
        self.assertEqual(ledger["optimizer_updates"], 0)
        self.assertEqual(ledger["predictions"]["NEON"]["classes"], list(neon_classes))
        self.assertEqual(ledger["predictions"]["EMIT"]["classes"], list(emit_classes))
        pred_path = self.root / "predictions.json"
        pred_path.write_text(json.dumps(ledger, allow_nan=False), encoding="utf-8")
        pred_sha = hashlib.sha256(pred_path.read_bytes()).hexdigest()

        # Score under detached Ed25519 custody release.
        conf_path = self.root / "confirmed.json"
        conf_path.write_text(json.dumps({
            "items": [
                {"id": c["id"], "unit": c["unit"], "truth": t}
                for c, t in zip(ledger["centres"], truth)
            ]
        }), encoding="utf-8")
        priv = Ed25519PrivateKey.generate()
        pub_hex = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        reg_path = self.ext / "registry.json"
        reg_path.write_text(json.dumps({
            "schema_version": 1,
            "registrations": [{
                "protocol_id": "niwo-native-cross-crs-v1",
                "authority": "niwo-independent-custodian",
                "registration_id": "reg-cross-crs-01",
                "ed25519_public_key": pub_hex,
            }],
        }), encoding="utf-8")
        release_path = self.root / "release.json"
        release_path.write_text(json.dumps({
            "schema_version": 1, "protocol_id": "niwo-native-cross-crs-v1",
            "evidence_kind": "custody_release", "prediction_sha256": pred_sha,
            "target_geometry_sha256": hashlib.sha256(geo_path.read_bytes()).hexdigest(),
            "authority": "niwo-independent-custodian",
            "confirmation": {"path": "confirmed.json",
                             "sha256": hashlib.sha256(conf_path.read_bytes()).hexdigest()},
        }), encoding="utf-8")
        release_sha = hashlib.sha256(release_path.read_bytes()).hexdigest()
        sig = priv.sign(SIGNED_CONTEXT + bytes.fromhex(release_sha)).hex()

        with patch.dict(os.environ, {"PAPER2_CUSTODY_REGISTRY": str(reg_path)}):
            scored = score(self.root, pred_path, release_path, release_sha, custody_signature=sig)
        self.assertEqual(scored["independent_confirmation_units"], 2)
        self.assertEqual(scored["per_sensor_correct"], {"NEON": 2, "EMIT": 3})
        self.assertAlmostEqual(scored["cell_OA_delta_pp"], 25.0)
        self.assertAlmostEqual(scored["equal_unit_OA_delta_pp"], 25.0)
        self.assertEqual(scored["custody_registration"]["registration_id"], "reg-cross-crs-01")
        json.dumps(scored, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
