from copy import deepcopy
import unittest

from evaluation.wp12_classification_index import PAIR_AXES, count_metrics, strict_pair


class ComparisonIndexTests(unittest.TestCase):
    def test_admit_only_registered_exact_population_and_budget(self):
        reference = dict(protocol="fixed", split="bank", scene="paviaU", seed=64,
                         class_ids=[1, 2], role="devval", actual_updates=62,
                         selection="fixed_endpoint", head="fused", view="full",
                         precision="fp32", weight_family="registered_study",
                         weight="reference", arm="off", metrics=count_metrics([1, 2], [(3, 1), (2, 2)]))
        candidate = deepcopy(reference)
        candidate.update(weight="candidate", arm="residual", metrics=count_metrics([1, 2], [(3, 2), (2, 1)]))
        allowed = {("residual", "off")}
        diff = strict_pair(candidate, reference, allowed)
        self.assertEqual(diff["oa_delta"], 0)
        self.assertAlmostEqual(diff["classes"][0]["recall_delta"], 1/3)
        self.assertAlmostEqual(diff["classes"][1]["recall_delta"], -1/2)
        for axis in PAIR_AXES + ("weight",):
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                strict_pair({**candidate, axis: None}, reference, allowed)
        with self.assertRaises(ValueError):
            strict_pair(candidate, reference, {("off", "residual")})
        with self.assertRaisesRegex(ValueError, "class denominators"):
            strict_pair({**candidate, "metrics": count_metrics([1, 2], [(2, 1), (3, 2)])}, reference, allowed)

    def test_preserve_zero_denominators_in_known_rejection(self):
        axis = list(range(1, 10))
        counts = [(3, 2), (3, 3), (3, 1), (0, 0), (1, 0), (2, 1), (0, 0), (3, 3), (3, 2)]
        row = count_metrics(axis, counts)
        self.assertIsNone(row["aa"])
        self.assertAlmostEqual(row["aa_supported"], (2/3+1+1/3+0+1/2+1+2/3)/7)
        self.assertEqual([entry["class_id"] for entry in row["classes"] if entry["recall"] is None], [4, 7])
        self.assertEqual(row["classes"][4]["recall"], 0)
