"""Independent on-disk fixtures for the WP02 paired-window command."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np
import rasterio
from rasterio.transform import from_origin

from .geometry_cli import run


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.crs = "EPSG:32633"
        self.transform = from_origin(500000, 5500000, 4, 4)
        self.shape = (24, 24)
        rng = np.random.default_rng(106)
        self.field = 0.15 + 0.65 * rng.random(self.shape)
        self.axis = list(range(450, 1001, 25))
        self.manifest = {
            "schema_version": 1, "protocol_id": "window-controls",
            "evidence_kind": "controlled_fixture", "quality_scope": "provider_quality",
            "views": [self.view("left", self.field), self.view("right", self.field)],
            "comparison": {
                "grid": {"crs": self.crs, "transform": list(self.transform)[:6], "shape": list(self.shape)},
                "max_day_gap": 1, "max_center_error_px": .5, "window_side": 7,
                "registration": {"centers_nm": [650], "max_band_delta_nm": 0,
                                 "search_radius_px": 3, "tolerance_px": 0,
                                 "minimum_overlap": 30, "minimum_score": .8, "peak_margin": .1},
                "roles": [{"unit": "one", "role": "fit", "bounds": [0, 0, 24, 12]},
                          {"unit": "two", "role": "confirm", "bounds": [0, 12, 24, 24]}],
            },
        }

    def info(self, name):
        data = (self.root / name).read_bytes()
        return {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def write(self, name, values, missing=None, unit=None):
        if values.ndim == 2:
            values = values[None]
        with rasterio.open(self.root / name, "w", driver="GTiff", crs=self.crs,
                           transform=self.transform, width=values.shape[2], height=values.shape[1],
                           count=len(values), dtype=values.dtype, nodata=missing,
                           tiled=True, blockxsize=16, blockysize=16) as image:
            image.write(values)
            if unit is not None:
                for band in range(1, len(values) + 1):
                    image.set_band_unit(band, unit)
        return self.info(name)

    def view(self, sensor, field, unit="1", flags=None):
        data = np.stack([field * (1 - index / 100) for index in range(len(self.axis))])
        reflectance = self.write(sensor + "-rfl.tif", data, missing=-9999, unit=unit)
        if flags is None:
            flags = np.ones(field.shape, dtype=np.uint8)
        quality = self.write(sensor + "-qa.tif", flags)
        return {"sensor": sensor, "product": "deterministic-fixture", "scene_id": sensor + "-1",
                "acquired_utc": "2026-01-01T00:00:00Z",
                "grid": {"crs": self.crs, "transform": list(self.transform)[:6], "shape": list(field.shape)},
                "window": [0, 0, *field.shape], "reflectance_unit": "1",
                "wavelengths_nm": self.axis, "good_bands": [True] * len(self.axis),
                "reflectance": [{**reflectance, "bands": list(range(1, len(self.axis) + 1)),
                                 "scale": [1] * len(self.axis), "offset": [0] * len(self.axis),
                                 "nodata": [-9999] * len(self.axis)}],
                "quality": [{**quality, "band": 1, "nodata": None,
                             "allowed_values": [1], "name": "cloud"}],
                "required_quality_layers": ["cloud"]}

    def manifest_path(self):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        return path

    def evaluate(self):
        return run(self.manifest_path(), self.root)["geometry"]

    def test_normal_entry_roles_and_reproducible_zero_label_receipt(self):
        args = [sys.executable, "-m", "research.paper2_neon_emit.geometry_cli",
                "--manifest", str(self.manifest_path()), "--root", str(self.root)]
        completed = subprocess.run(args, text=True, capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        envelope = json.loads(completed.stdout)
        g = envelope["geometry"]
        self.assertEqual((envelope["label_reads"], envelope["query_reads"]), (0, 0))
        self.assertEqual(g["acquisition_gap_days"], 0)
        self.assertEqual(g["registration"]["target_offset_row_col"], [0, 0])
        self.assertEqual(g["registration_and_input_prechecks"], "passed")
        self.assertEqual(g["common_cells_before_registration"], 576)
        self.assertEqual(g["complete_windows_before_roles"], 18 * 18)
        self.assertEqual(g["role_local_windows_before_deduplication"], 18 * 12)
        self.assertEqual(g["distinct_native_center_pairs"], 18 * 12)
        self.assertEqual(g["distinct_centres_by_role"], {"fit": 108, "confirm": 108, "geometry": 0})
        self.assertEqual(g["independent_confirmation_units"], 0)
        self.assertEqual(g, self.evaluate())

    def test_windowed_read_and_source_id_extent(self):
        for view in self.manifest["views"]:
            view["window"] = [2, 2, 20, 20]
        g = self.evaluate()
        self.assertEqual(g["common_cells_before_registration"], 400)
        self.assertEqual(g["complete_windows_before_roles"], 14**2)

    def test_shift_is_measured_and_never_silently_applied(self):
        moved = np.roll(self.field, shift=(2, -1), axis=(0, 1))
        self.manifest["views"][1] = self.view("move", moved)
        g = self.evaluate()
        self.assertEqual(g["registration"]["target_offset_row_col"], [2, -1])
        self.assertEqual(g["registration"]["status"], "offset_exceeds_tolerance")
        self.assertFalse(g["registration"]["applied_to_geometry"])
        self.assertIn("registration_unresolved_or_offset", g["blockers"])

    def test_duplicate_source_pixels_are_counted_then_removed(self):
        source_ids = np.arange(144, dtype=np.int32).reshape(12, 12)
        delivered = np.kron(source_ids, np.ones((2, 2), dtype=np.int32))
        member = self.write("id-source.tif", delivered, missing=-1)
        self.manifest["views"][1]["native_shape"] = [12, 12]
        self.manifest["views"][1]["native_ids"] = {**member, "band": 1, "nodata": -1}
        g = self.evaluate()
        # Independent enumeration of rounded original center identities.
        expected = {(r // 2, c // 2) for r in range(3, 21)
                    for c in list(range(3, 9)) + list(range(15, 21))}
        self.assertEqual(g["distinct_native_center_pairs"], len(expected))
        self.assertLess(len(expected), g["role_local_windows_before_deduplication"])

    def test_different_resolutions_and_acquisition_times(self):
        self.transform = from_origin(500000, 5500000, 8, 8)
        coarse_field = self.field.reshape(12, 2, 12, 2).mean(axis=(1, 3))
        self.manifest["views"][1] = self.view("coarse", coarse_field)
        self.manifest["views"][1]["acquired_utc"] = "2026-01-04T00:00:00Z"
        g = self.evaluate()
        self.assertEqual(g["common_cells_before_registration"], 576)
        self.assertEqual(g["acquisition_gap_days"], 3)
        self.assertEqual(g["sensor_grids"][1]["source_resolution_m"], [8, 8])
        self.assertLess(g["distinct_native_center_pairs"], 18 * 12)
        self.assertIn("acquisition_gap_exceeded", g["blockers"])

    def test_source_ids_shared_across_role_footprints_block_admission(self):
        ids = np.arange(576, dtype=np.int32).reshape(self.shape)
        # Both centres still have unique values locally; copies at the parent
        # edges expose one fit pixel inside a confirmation neighbourhood.
        ids[11, 12] = ids[11, 11]
        member = self.write("shared-role-id.tif", ids, missing=-1)
        self.manifest["views"][1]["native_ids"] = {**member, "band": 1, "nodata": -1}
        g = self.evaluate()
        self.assertEqual(g["sensor_grids"][1]["shared_fit_confirm_native_ids"], 1)
        self.assertIn("cross_role_native_support", g["blockers"])

    def test_day_precision_and_separate_source_site_are_supported(self):
        self.manifest["views"][0]["acquisition_precision"] = "day"
        self.manifest["comparison"]["roles"] = [
            {"unit": "target", "role": "confirm", "bounds": [0, 0, 24, 24]}]
        g = self.evaluate()
        self.assertIsNone(g["acquisition_gap_days"])
        self.assertEqual(g["acquisition_calendar_gap_days"], 0)
        self.assertEqual(g["distinct_centres_by_role"]["confirm"], 324)
        self.assertEqual(g["registration_and_input_prechecks"], "passed")

    def test_nonfinite_and_overflow_values_cannot_pollute_registration(self):
        altered = self.field.copy()
        altered[0, 0] = np.nan
        altered[1, 1] = np.inf
        altered[2, 2] = 1e308
        self.manifest["views"][1] = self.view("invalid", altered)
        self.manifest["views"][1]["reflectance"][0]["scale"] = [2] * len(self.axis)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            g = self.evaluate()
        self.assertEqual(g["common_cells_before_registration"], 573)
        self.assertEqual(g["registration"]["target_offset_row_col"], [0, 0])

    def test_nodata_only_cannot_be_admitted_as_full_quality(self):
        self.manifest["quality_scope"] = "declared_nodata_only"
        self.assertIn("provider_quality_incomplete", self.evaluate()["blockers"])
        self.manifest["quality_scope"] = "provider_quality"
        self.manifest["views"][1]["required_quality_layers"] = ["declared_nodata"]
        with self.assertRaisesRegex(ValueError, "explicit product quality layers"):
            self.evaluate()

    def test_quality_planes_are_required_and_grid_bound(self):
        self.manifest["views"][1]["required_quality_layers"].append("defect")
        with self.assertRaisesRegex(ValueError, "QA layer set"):
            self.evaluate()
        self.manifest["views"][1]["required_quality_layers"].pop()
        self.crs = "EPSG:32632"
        off_grid_mask = self.write("off-grid-qa.tif", np.ones(self.shape, dtype=np.uint8))
        self.manifest["views"][1]["quality"][0].update(off_grid_mask)
        with self.assertRaisesRegex(ValueError, "CRS"):
            self.evaluate()

    def test_wrong_header_short_read_and_varying_byte_phase(self):
        view = self.manifest["views"][1]
        original = copy.deepcopy(view["reflectance"][0])
        block = (self.root / original["path"]).read_bytes()
        (self.root / "damaged.tif").write_bytes(block[:len(block) // 2])
        view["reflectance"][0] = {**original, "path": "damaged.tif"}
        with self.assertRaisesRegex(ValueError, "byte count"):
            self.evaluate()
        view["reflectance"][0].update(self.info("damaged.tif"))
        with self.assertRaisesRegex(ValueError, "unreadable|Short GeoTIFF|Invalid"):
            self.evaluate()

        raw = np.arange(4096, dtype="<f4").tobytes()
        # Two dropped bytes manufacture nonconstant four-byte sample phase.
        changed = raw[:301] + raw[302:5000] + raw[5001:]
        (self.root / "phase.tif").write_bytes(changed)
        view["reflectance"][0] = {**original, **self.info("phase.tif")}
        with self.assertRaisesRegex(ValueError, "header"):
            self.evaluate()

    def test_wrong_units_cannot_enter_reflectance_coordinates(self):
        self.manifest["views"][1] = self.view("radiance", self.field, unit="W m-2 sr-1 nm-1")
        with self.assertRaisesRegex(ValueError, "band unit"):
            self.evaluate()

    def test_shifted_frozen_affine_is_rejected(self):
        self.manifest["views"][1]["grid"]["transform"][2] += 0.04
        with self.assertRaisesRegex(ValueError, "affine"):
            self.evaluate()

    def test_geometry_consumes_no_reference_or_query_asset(self):
        self.manifest["labels"] = "unopened-labels.tif"
        self.manifest["views"][0]["quality"][0]["path"] = "unopened-quality.tif"
        with self.assertRaisesRegex(ValueError, "geometry-only manifest"):
            self.evaluate()


if __name__ == "__main__":
    unittest.main()
