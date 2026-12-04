"""Protect against swapping the input block or its released points in a pair."""
from copy import deepcopy
import unittest

from evaluation.wp12_wp07_frozen_conditions import summarize_view
from evaluation.wp12_wp07_quality_cost import HEADS


def block(ordinal, correct, changes=0, support=(2, 1)):
    return dict(ordinal=ordinal,
                heads={head: dict(support=list(support), correct=correct, n=sum(support),
                                  nll_sum=3.0, max_output_delta=.05 if changes else 0,
                                  changed_points=changes) for head in HEADS})


class FrozenSelectorEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.before = [block(0, [1, 0]), block(3, [1, 1])]
        self.after = [block(0, [1, 1], 1), block(3, [0, 1], 1)]

    def test_net_zero_oa_still_records_decision_and_class_changes(self):
        row, support, correct, original = summarize_view(self.after, self.before, 2)["fused"]
        self.assertEqual((row["oa_delta_pp"], row["changed_points"]), (0, 2))
        self.assertEqual((support, correct, original), ([4, 2], [1, 2], [2, 1]))

    def test_reject_duplicate_or_reordered_blocks(self):
        for invalid in (self.after[::-1], [self.after[0], self.after[0]]):
            with self.assertRaisesRegex(ValueError, "same registered development blocks"):
                summarize_view(invalid, self.before, 2)

    def test_reject_same_total_with_swapped_class_support(self):
        invalid = deepcopy(self.after)
        invalid[0]["heads"]["fused"]["support"] = [1, 2]
        with self.assertRaisesRegex(ValueError, "integer class coverage"):
            summarize_view(invalid, self.before, 2)
