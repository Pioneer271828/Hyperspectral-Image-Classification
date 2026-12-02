"""Synthetic engineering checks. They use no observation or label payload files."""
import unittest

import numpy as np

from adapter import common_label, describe, extract_windows, freeze_centroid, paired_scores, spectral_indices


class PairTests(unittest.TestCase):
    def setUp(self):
        self.neon = 380. + 5 * np.arange(426)
        self.emit = 381. + 7.5 * np.arange(285)

    def describe(self, sensor, centers, *, raw_scale=1, valid=None, bad=None):
        spectra = (centers - 380) / 2200
        x = np.broadcast_to(spectra[None, :, None, None], (1, len(centers), 7, 7)).copy()
        x *= raw_scale
        good = np.ones(len(centers), dtype=bool)
        if bad is not None:
            good[bad] = False
        if valid is None:
            valid = np.ones((1,7,7), dtype=bool)
        return describe(sensor, x, valid, centers, good, divisor=raw_scale, fill=-9999)

    def test_harmonized_descriptor(self):
        np.testing.assert_allclose(self.describe("NEON", self.neon, raw_scale=10000),
                                   self.describe("EMIT", self.emit), atol=1e-14, rtol=0)

    def test_sparse_original_columns_match_full_spectrum_descriptor(self):
        wave = self.emit
        good = np.ones(len(wave), dtype=bool)
        left, right, _ = spectral_indices("EMIT", wave, good)
        native = np.union1d(left, right)
        cube = np.broadcast_to(wave[None, :, None, None] / 2500, (2, len(wave), 7, 7))
        support = np.ones((2, 7, 7), dtype=bool)
        full = describe("EMIT", cube, support, wave, good, divisor=1, fill=-9999)
        sparse = describe("EMIT", cube[:, native], support, wave, good, divisor=1, fill=-9999,
                          native_columns=native)
        np.testing.assert_array_equal(full, sparse)
        truncated = native[:-1]
        with self.assertRaisesRegex(ValueError, "required native interpolation"):
            describe("EMIT", cube[:, truncated], support, wave, good, divisor=1, fill=-9999,
                     native_columns=truncated)

    def test_spectral_gaps_and_invalid_support_fail(self):
        with self.assertRaisesRegex(ValueError, "bad"):
            self.describe("NEON", self.neon, bad=14)  # exact 450 nm
        gap = self.emit.copy()
        gap[9:] += 20
        with self.assertRaisesRegex(ValueError, "oversized"):
            spectral_indices("EMIT", gap, np.ones(285, dtype=bool))
        with self.assertRaisesRegex(ValueError, "extrapolation"):
            spectral_indices("EMIT", self.emit + 100, np.ones(285, dtype=bool))
        usable = np.ones((1,7,7), dtype=bool)
        usable[0,6,6] = False
        with self.assertRaisesRegex(ValueError, "complete"):
            self.describe("EMIT", self.emit, valid=usable)

    def test_common_semantics_ignore_unmapped_and_mixed(self):
        self.assertEqual(common_label([41,42]), 0)
        self.assertEqual(common_label([71,52]), 1)
        for labels in ([], [42,0], [42,71], [81], [255]):
            self.assertIsNone(common_label(labels))

    def test_role_local_windows(self):
        cube = np.arange(285 * 9 * 9).reshape(285, 9, 9)
        qa = np.ones((9,9), dtype=bool)
        permitted = qa.copy()
        windows, usable = extract_windows(cube, qa, permitted, [(4,4)])
        np.testing.assert_array_equal(windows[0], cube[:,1:8,1:8])
        self.assertTrue(usable.all())
        permitted[1,7] = False
        with self.assertRaisesRegex(ValueError, "role or quality"):
            extract_windows(cube, qa, permitted, [(4,4)])
        with self.assertRaisesRegex(ValueError, "grid boundary"):
            extract_windows(cube, qa, permitted, [(2,4)])

    def test_centroid_and_grouped_paired_counts(self):
        vectors = np.zeros((2,8))
        vectors[1,0] = 1
        model = freeze_centroid(vectors, [0,1])
        ids = ["a", "b", "c", "d"]
        records = [dict(id=i, unit=u, truth=t)
                   for i,u,t in zip(ids, ("x","x","x","y"), (0,1,1,1))]
        views = {"NEON": dict(ids=ids, features=vectors[[0,1,1,0]]),
                 "EMIT": dict(ids=ids, features=vectors[[1,0,1,1]])}
        report = paired_scores(model, views, records)
        self.assertEqual(model["optimizer_updates"], 0)
        self.assertEqual(report["summary"]["EMIT"]["class_denominators"], [1,3])
        self.assertEqual(report["EMIT_only_correct"], 1)
        self.assertEqual(report["NEON_only_correct"], 2)
        self.assertEqual(report["cell_OA_delta_pp"], -25)
        self.assertAlmostEqual(report["equal_unit_OA_delta_pp"], 50/3)
        self.assertEqual(report["spatial_units"], 2)
        self.assertEqual(report["units_by_class"], [1,2])
        views["EMIT"]["ids"] = ids[::-1]
        with self.assertRaisesRegex(ValueError, "frozen order"):
            paired_scores(model, views, records)


if __name__ == "__main__":
    unittest.main()
