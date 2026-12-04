"""Pin the distinction between elapsed steps, exact observations and exposure."""

import unittest

from scripts.review_wp01_order_identifiability import compare_prefixes, identity, spearman


def visit(anchor, bands):
    fields = {"tile_id": "tile", "anchor": anchor, "support_ids": [anchor]}
    return identity(fields, bands, "metadata"), float(anchor), 1.0, [3] * 9


class OrderEvidenceTests(unittest.TestCase):
    def test_prefix_convergence_requires_the_joint_event_counter(self):
        a, b, c = visit(1, [6, 8]), visit(2, [6]), visit(1, [6])
        report = compare_prefixes([a, b, c, c], [b, a, c, c])
        self.assertTrue(report["same_joint_multiset_at_end"])
        self.assertEqual([v["step"] for v in report["strict_equal_bag_different_order"]], [2, 3, 4])
        self.assertEqual(report["same_joint_event_same_step"], 2)
        self.assertEqual(report["unique_same_step_joint_keys"], 1)

        report = compare_prefixes([a, b], [c, visit(2, [6, 8])])
        self.assertFalse(report["same_joint_multiset_at_end"])
        self.assertEqual(report["strict_equal_bag_different_order"], [])
        self.assertEqual(report["same_sample_different_band_step"], 2)

    def test_band_count_and_shared_chronology_are_insufficient(self):
        a, b = visit(1, [6, 8]), visit(1, [8, 6])
        report = compare_prefixes([a], [b])
        self.assertEqual(report["same_joint_event_same_step"], 0)
        self.assertFalse(report["same_joint_multiset_at_end"])
        self.assertEqual(compare_prefixes([a], [a])["strict_equal_bag_different_order"], [])
        with self.assertRaises(ValueError):
            compare_prefixes([a], [a, b])

    def test_rank_ties_and_constant_input(self):
        self.assertEqual(spearman([0, 0, 1], [4, 4, 2]), -1.0)
        self.assertIsNone(spearman([4, 4], [0, 1]))


if __name__ == "__main__":
    unittest.main()
