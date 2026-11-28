import unittest

from evaluation import wp07_development_calibration as calibration


class DevelopmentCalibrationTest(unittest.TestCase):
    def test_probability_bounds_bins_and_ties(self):
        panel = {
            "a": (1, [1.0, 0.0]),
            "b": (2, [0.8, 0.2]),
            "c": (2, [0.5, 0.5]),
            "d": (1, [0.0, 1.0]),
        }
        totals, matrix, _ = calibration.score_panel(panel, 2)
        self.assertEqual(matrix, [[1, 1], [2, 0]])
        self.assertEqual(totals["high_confidence_errors"], 2)
        self.assertEqual([totals["bins"][i]["n"] for i in (5, 8, 9)], [1, 1, 2])
        self.assertIsNone(totals["bins"][0]["oa"])
        self.assertAlmostEqual(totals["brier"], (2 + 1.28 + 0.5) / 4)
        for values in ([1.1, -0.1], [0.6, 0.5], [float("nan"), 0], [1.0]):
            with self.assertRaises(ValueError):
                calibration.score_panel({"a": (1, values)}, 2)

    def test_pair_requires_original_points_and_labels(self):
        reference = {"a": (1, [0.6, 0.4])}
        for modified in ({"b": reference["a"]}, {"a": (2, [0.6, 0.4])}):
            with self.assertRaisesRegex(ValueError, "Same-point pairing"):
                calibration.pair_scores(reference, modified, 2, {}, [], [])

    def test_distinct_points_sharing_the_same_vector_are_counted(self):
        totals, _, _ = calibration.score_panel({"a": (1, [0.92, 0.08]),
                                               "b": (2, [0.92, 0.08])}, 2)
        self.assertEqual((totals["n"], totals["correct"], totals["high_confidence_errors"]), (2, 1, 1))
        self.assertEqual(totals["by_class"]["2"]["high_confidence_errors"], 1)


if __name__ == "__main__":
    unittest.main()
