"""Controlled on-disk tests of the frozen C8 paired scoring entry points."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from .frozen_pair import freeze, score
from .geometry_cli import run as geometry


class FrozenPairFixture:
    axis = tuple(range(450, 1001, 25))
    shape = (32, 40)
    crs = "EPSG:32633"
    locations = ((5, 5), (14, 5), (23, 5), (6, 30), (18, 30))
    guesses = {"NEON": (0, 1, 1, 0, 0), "EMIT": (0, 0, 1, 1, 1)}
    truth = (0, 0, 1, 1, 0)
    draws, seed = 48, 1989

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target_transform = from_origin(500000, 5500000, 4, 4)
        self.source_transform = from_origin(501600, 5500000, 4, 4)
        self.texture = .18 + .23 * np.random.default_rng(8019).random(self.shape)
        wave = np.linspace(0, 1, len(self.axis))
        rising = np.stack((.2 + .2 * wave**2, .2 + .2 * (1 - (1 - wave)**2)))
        # All classes have exactly the same image at the geometric anchor.
        # The other columns provide distinct C8 spectral-shape descriptors.
        self.profiles = rising / rising[:, self.axis.index(650), None]
        views = [
            self.view(sensor, "target-" + sensor, self.target_transform,
                      list(zip(self.locations, self.guesses[sensor])))
            for sensor in ("NEON", "EMIT")
        ]
        self.protocol_id = "frozen-control"
        self.target = {
            "schema_version": 1, "protocol_id": self.protocol_id,
            "evidence_kind": "controlled_fixture", "quality_scope": "provider_quality",
            "views": views,
            "comparison": {
                "grid": self.grid(self.target_transform), "max_day_gap": 1,
                "max_center_error_px": 0, "window_side": 7,
                "registration": {
                    "centers_nm": [650], "max_band_delta_nm": 0, "search_radius_px": 3,
                    "tolerance_px": 0, "minimum_overlap": 30,
                    "minimum_score": .95, "peak_margin": .1,
                },
                "roles": [
                    {"unit": "target-west", "role": "confirm", "bounds": [0, 0, 32, 24]},
                    {"unit": "target-east", "role": "confirm", "bounds": [0, 24, 32, 40]},
                ],
            },
        }
        source_rows = [
            {"id": f"fit-{i}", "unit": "source-unit", "row": row, "col": col, "truth": klass}
            for i, ((row, col), klass) in enumerate(zip(self.locations[:3], (0, 1, 1)))
        ]
        self.plan = {
            "schema_version": 1, "protocol_id": self.protocol_id, "evidence_kind": "controlled_fixture",
            "axes": {sensor: self.full_axis(count) for sensor, count in (("NEON", 426), ("EMIT", 285))},
            "source": {
                "view": self.view("NEON", "source", self.source_transform,
                                  list(zip(self.locations[:3], (0, 1, 1)))),
                "grid": self.grid(self.source_transform),
                "roles": [{"unit": "source-unit", "role": "fit", "bounds": [0, 0, 32, 40]}],
                "points": self.write_json("source-points.json", {"items": source_rows}),
            },
            "target_centres": [
                {"id": f"cell-{i}", "unit": ("target-west" if i < 3 else "target-east"),
                 "row": row, "col": col}
                for i, (row, col) in enumerate(self.locations)
            ],
            "bootstrap": {"draws": self.draws, "seed": self.seed},
        }
        self.seal_geometry()

    def full_axis(self, count):
        return {
            "wavelengths_nm": list(self.axis) + np.linspace(1002, 2500, count - len(self.axis)).tolist(),
            "good_bands": [True] * count,
            "native_columns": list(range(len(self.axis))),
        }

    def grid(self, transform):
        return {"crs": self.crs, "transform": list(transform)[:6], "shape": list(self.shape)}

    def write_tiff(self, name, array, transform, nodata=None, *, fractional=False):
        path = self.root / name
        pixels = array if array.ndim == 3 else array[None, :, :]
        with rasterio.open(path, "w", driver="GTiff", crs=self.crs, transform=transform,
                           width=pixels.shape[2], height=pixels.shape[1], count=len(pixels),
                           dtype=pixels.dtype, nodata=nodata, tiled=True, blockxsize=16,
                           blockysize=16) as ds:
            ds.write(pixels)
            if fractional:
                for index in range(1, len(pixels) + 1):
                    ds.set_band_unit(index, "1")
        return {**self.asset(path), "bytes": path.stat().st_size}

    def view(self, sensor, scene, transform, assignments):
        classes = np.zeros(self.shape, dtype=np.int8)
        for (row, col), klass in assignments:
            classes[row - 3:row + 4, col - 3:col + 4] = klass
        values = np.moveaxis(self.profiles[classes] * self.texture[:, :, None], -1, 0)
        rfl = self.write_tiff(scene + "-rfl.tif", values, transform, -9999, fractional=True)
        qa = self.write_tiff(scene + "-qa.tif", np.ones(self.shape, dtype=np.uint8), transform)
        count = len(self.axis)
        return {
            "sensor": sensor, "scene_id": scene, "product": "known-shapes-fixture",
            "acquired_utc": "2026-01-01T00:00:00Z",
            "grid": self.grid(transform), "window": [0, 0, *self.shape], "reflectance_unit": "1",
            "reflectance": [{**rfl, "bands": list(range(1, count + 1)), "nodata": [-9999] * count,
                             "scale": [1] * count, "offset": [0] * count}],
            "quality": [{**qa, "band": 1, "allowed_values": [1], "nodata": None, "name": "cloud"}],
            "required_quality_layers": ["cloud"],
            "wavelengths_nm": list(self.axis), "good_bands": [True] * count,
        }

    def asset(self, path):
        return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def write_json(self, name, payload):
        path = self.root / name
        path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        return self.asset(path)

    def seal_geometry(self):
        self.plan["target_manifest"] = self.write_json("geometry-manifest.json", self.target)
        report = geometry(self.root / "geometry-manifest.json", self.root)
        self.assertEqual(report["geometry"]["registration_and_input_prechecks"], "passed")
        self.plan["target_geometry"] = self.write_json("geometry-receipt.json", report)

    def run_freeze(self):
        contract = self.write_json("evaluation.json", self.plan)
        return freeze(self.root, self.root / contract["path"], contract["sha256"])

    def release(self, ledger):
        frozen = self.write_json("predictions.json", ledger)
        confirmation = [
            {"id": centre["id"], "unit": centre["unit"], "truth": klass}
            for centre, klass in zip(ledger["centres"], self.truth)
        ]
        labels = self.write_json("confirmed.json", {"items": confirmation})
        receipt = self.write_json("release.json", {
            "schema_version": 1, "protocol_id": ledger["protocol_id"],
            "evidence_kind": ledger["evidence_kind"],
            "prediction_sha256": frozen["sha256"],
            "target_geometry_sha256": ledger["target_geometry_sha256"],
            "authority": "independent-controlled-reference",
            "confirmation": labels,
        })
        return receipt

    def run_score(self, release):
        return score(self.root, self.root / "predictions.json", self.root / release["path"],
                     release["sha256"])

    def forbid(self, *names):
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if path.name in names:
                raise AssertionError(f"Unreleased label was opened: {path.name}")
            return original_open(path, *args, **kwargs)

        return patch.object(Path, "open", guarded_open)


class FrozenPairTests(FrozenPairFixture, unittest.TestCase):
    def test_frozen_predictions_then_independent_unit_scoring(self):
        with self.forbid("confirmed.json"):
            ledger = self.run_freeze()
        self.assertFalse((self.root / "confirmed.json").exists())
        self.assertEqual(ledger["confirmation_label_reads"], 0)
        self.assertEqual(ledger["optimizer_updates"], 0)
        self.assertEqual(ledger["source_class_denominators"], [1, 2])
        for sensor, expected in self.guesses.items():
            self.assertEqual(ledger["predictions"][sensor]["classes"], list(expected))
        result = self.run_score(self.release(ledger))
        expected_confusion = {"NEON": [[2, 1], [1, 1]], "EMIT": [[2, 1], [0, 2]]}
        outcomes = {"NEON": (.6, 7 / 12), "EMIT": (.8, 5 / 6)}
        for sensor, (oa, aa) in outcomes.items():
            metrics = result["summary"][sensor]
            self.assertAlmostEqual(metrics["OA"], oa)
            self.assertAlmostEqual(metrics["AA"], aa)
            self.assertEqual(metrics["class_denominators"], [3, 2])
            self.assertEqual(metrics["confusion"], expected_confusion[sensor])
        self.assertEqual(result["per_sensor_correct"], {"NEON": 3, "EMIT": 4})
        self.assertEqual(result["changed_predictions"], 3)
        self.assertEqual((result["EMIT_only_correct"], result["NEON_only_correct"]), (2, 1))
        self.assertEqual(result["eligible_cells"], 5)
        self.assertEqual(result["units_by_class"], [2, 2])
        self.assertEqual(result["spatial_units"], 2)
        self.assertAlmostEqual(result["cell_OA_delta_pp"], 20)
        np.testing.assert_allclose(result["class_OA_delta_pp"], [0, 50])
        self.assertAlmostEqual(result["equal_unit_OA_delta_pp"], 100 / 6)
        units = result["geographic_units"]
        self.assertEqual([unit["cells"] for unit in units], [3, 2])
        self.assertEqual([unit["correct"] for unit in units],
                         [{"NEON": 2, "EMIT": 3}, {"NEON": 1, "EMIT": 1}])
        np.testing.assert_allclose([unit["OA_delta_pp"] for unit in units], [100 / 3, 0])
        draw_counts = (np.random.default_rng(self.seed).integers(2, size=(self.draws, 2)) == 0).sum(axis=1)
        interval = np.percentile(draw_counts * 100 / 6, [2.5, 97.5])
        bootstrap = result["unit_bootstrap"]
        self.assertEqual((bootstrap["unit_count"], bootstrap["draws"], bootstrap["seed"]),
                         (2, self.draws, self.seed))
        np.testing.assert_allclose(bootstrap["percentile_95_pp"], interval)
        self.assertEqual(result["confirmation_label_reads"], 1)
        self.assertEqual(result["independent_confirmation_units"], 0)

    def test_single_registered_unit_has_no_bootstrap_interval(self):
        self.target["comparison"]["roles"] = [
            {"unit": "one", "role": "confirm", "bounds": [0, 0, 32, 40]},
        ]
        for centre in self.plan["target_centres"]:
            centre["unit"] = "one"
        self.seal_geometry()
        result = self.run_score(self.release(self.run_freeze()))
        self.assertIsNone(result["unit_bootstrap"]["percentile_95_pp"])
        self.assertEqual(result["unit_bootstrap"]["unit_count"], 1)
        self.assertEqual(result["unit_bootstrap"]["draws"], 0)

    def test_qualification_checks_precede_any_label_reads(self):
        self.plan["evidence_kind"] = "public_observation"
        with self.forbid("source-points.json", "confirmed.json"):
            with self.assertRaisesRegex(ValueError, "registered fixture or custody"):
                self.run_freeze()

    def test_geometry_and_source_footprint_fail_before_any_label_read(self):
        path = self.root / self.plan["target_geometry"]["path"]
        honest = path.read_bytes()
        path.write_bytes(honest + b" ")
        with self.forbid("source-points.json", "confirmed.json"):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.run_freeze()
        path.write_bytes(honest)
        self.plan["source"]["grid"] = self.grid(self.target_transform)
        with self.forbid("source-points.json", "confirmed.json"):
            with self.assertRaisesRegex(ValueError, "disjoint footprints"):
                self.run_freeze()

    def test_source_acquisition_and_geographic_role_cannot_be_reused(self):
        source = self.plan["source"]
        prior = source["view"]["scene_id"]
        source["view"]["scene_id"] = self.target["views"][0]["scene_id"]
        with self.forbid("source-points.json", "confirmed.json"):
            with self.assertRaisesRegex(ValueError, "distinct NEON acquisition"):
                self.run_freeze()
        source["view"]["scene_id"] = prior
        source["roles"][0]["role"] = "confirm"
        with self.assertRaisesRegex(ValueError, "its named geographic role"):
            self.run_freeze()

    def test_target_neighbourhood_and_reprojected_original_id_never_reused(self):
        point = self.plan["target_centres"][0]
        original_role = point["unit"]
        point["unit"] = "target-east"
        with self.forbid("source-points.json", "confirmed.json"):
            with self.assertRaisesRegex(ValueError, "its named geographic role"):
                self.run_freeze()
        point["unit"] = original_role
        raw_ids = np.arange(np.prod(self.shape), dtype=np.int32).reshape(self.shape)
        raw_ids[self.locations[1]] = raw_ids[self.locations[0]]
        member = self.write_tiff("native-ids.tif", raw_ids, self.target_transform, -1)
        self.target["views"][1]["native_ids"] = {**member, "band": 1, "nodata": -1}
        self.seal_geometry()
        with self.forbid("source-points.json", "confirmed.json"):
            with self.assertRaisesRegex(ValueError, "deduplicated geometry"):
                self.run_freeze()

    def test_release_scope_digest_and_prediction_validation_precede_label_reads(self):
        ledger = self.run_freeze()
        release = self.release(ledger)
        with self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.run_score({**release, "sha256": "0" * 64})
        path = self.root / release["path"]
        authorization = json.loads(path.read_bytes())
        public = self.write_json("public-release.json", {**authorization,
                                                         "evidence_kind": "public_observation"})
        with self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "custody scope"):
                self.run_score(public)
        last_logit = ledger["predictions"]["EMIT"]["logits"].pop()
        mutated = self.write_json("predictions.json", ledger)
        with self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.run_score(release)
        bound_invalid = self.write_json("bound-invalid.json", {
            **authorization, "prediction_sha256": mutated["sha256"],
        })
        with self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "invalid frozen device predictions"):
                self.run_score(bound_invalid)
        ledger["predictions"]["EMIT"]["logits"].append(last_logit)
        ledger["predictions"]["EMIT"]["probabilities"][0] = 0.0
        mutated = self.write_json("predictions.json", ledger)
        bound_invalid = self.write_json("bound-inconsistent-probability.json", {
            **authorization, "prediction_sha256": mutated["sha256"],
        })
        with self.forbid("confirmed.json"):
            with self.assertRaisesRegex(ValueError, "invalid frozen device predictions"):
                self.run_score(bound_invalid)

    def test_confirmation_fails_if_it_does_not_bind_the_frozen_centre_order(self):
        release = self.release(self.run_freeze())
        authorization = json.loads((self.root / release["path"]).read_bytes())
        labels = json.loads((self.root / "confirmed.json").read_bytes())
        labels["items"].reverse()
        authorization["confirmation"] = self.write_json("confirmed-reordered.json", labels)
        reordered = self.write_json("release-reordered.json", authorization)
        with self.assertRaisesRegex(ValueError, "sealed centre order"):
            self.run_score(reordered)

    def test_normal_freeze_cli_receipt_identity_and_no_overwrite(self):
        contract = self.write_json("evaluation.json", self.plan)
        destination = self.root / "cli-frozen.json"
        argv = [sys.executable, "-m", "research.paper2_neon_emit.frozen_pair", "freeze",
                "--root", str(self.root), "--manifest", str(self.root / contract["path"]),
                "--manifest-sha256", contract["sha256"], "--output", str(destination)]
        completed = subprocess.run(argv, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        frozen = self.asset(destination)
        self.assertEqual(completed.stdout.strip(), frozen["sha256"])
        self.assertEqual(json.loads(destination.read_bytes())["confirmation_label_reads"], 0)
        denied = subprocess.run(argv, capture_output=True, text=True)
        self.assertEqual(denied.returncode, 2)
        self.assertEqual(self.asset(destination), frozen)
        release = self.release(json.loads(destination.read_bytes()))
        scored = self.root / "cli-scored.json"
        completed = subprocess.run(
            [sys.executable, "-m", "research.paper2_neon_emit.frozen_pair", "score",
             "--root", str(self.root), "--prediction", str(self.root / "predictions.json"),
             "--release", str(self.root / release["path"]), "--release-sha256", release["sha256"],
             "--output", str(scored)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), self.asset(scored)["sha256"])
        self.assertEqual(json.loads(scored.read_bytes())["independent_confirmation_units"], 0)


if __name__ == "__main__":
    unittest.main()
