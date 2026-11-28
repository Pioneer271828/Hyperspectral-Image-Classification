"""Regression checks against copies of the actual separately authenticated histories."""

from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
import unittest

from model.research_config import digest
from scripts import review_wp01_k5v5_trajectory as review


@unittest.skipUnless(os.environ.get("WP01_TRAJECTORY_ARCHIVE"), "Requires the accepted WP01 real archive")
class ArchiveTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        archive = Path(os.environ["WP01_TRAJECTORY_ARCHIVE"])
        cls.reg, cls.audit = review.archive_receipts(archive)
        cls.plans, cls.policy, cls.bands, cls.pixels, cls.controls = review.frozen_inputs(cls.reg, cls.audit)
        cls.labels = {row["index"]: row["label"] for row in cls.reg["support"]}
        cls.support = [count for _, count in sorted(Counter(cls.reg["validation"]["labels"]).items())]
        cls.cases = {item["case"]: item for item in review.CASES}

    def replay(self, name, entry=None):
        design = self.cases[name]
        history = self.audit["cases"][name] if entry is None else entry
        return review.replay_case(design, history, self.plans[str(design["seed"])], self.policy,
                                  self.bands, self.pixels, self.labels, self.support)

    def corrupted(self, name, edit):
        entry = deepcopy(self.audit["cases"][name])
        edit(entry["history"])
        entry["history_sha256"] = digest(entry["history"])
        return entry

    def test_matched_sample_effects_and_refusal_for_all_three_seeds(self):
        replayed = {name: self.replay(name) for name in self.cases}
        pairs, blocked = review.compare_exposures(replayed, require_equal=False)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(blocked, list(review.SEEDS))
        self.assertTrue(all(len(a) == len(b) == 178 for a, b in pairs.values()))
        with self.assertRaisesRegex(ValueError, "Equal-exposure factorial refused"):
            review.compare_exposures(replayed, require_equal=True)

    def test_digest_resealed_missing_event_refused(self):
        name = "s64-none"
        entry = self.corrupted(name, lambda rows: rows.pop(6))
        with self.assertRaisesRegex(ValueError, "Missing events"):
            self.replay(name, entry)

    def test_digest_resealed_reordered_events_refused(self):
        name = "s512-s_only"

        def reorder(rows):
            rows[0], rows[1] = rows[1], rows[0]

        with self.assertRaisesRegex(ValueError, "reordered training sample"):
            self.replay(name, self.corrupted(name, reorder))

    def test_wrong_bands_despite_equal_count_refused(self):
        name = "s64-o_only"
        entry = self.corrupted(name, lambda rows: rows[0]["forward_evidence"]["band_ids"].reverse())
        with self.assertRaisesRegex(ValueError, "Executed original band IDs"):
            self.replay(name, entry)

    def test_historical_arm_from_other_seed_refused(self):
        name = "s64-s_only"
        entry = deepcopy(self.audit["cases"][name])
        entry["original_case"] = "s512-easy_to_hard"
        with self.assertRaisesRegex(ValueError, "unauthenticated historical control"):
            review.authenticate_case(self.cases[name], entry, self.controls, self.reg["commit"])

    def test_foreign_selection_protocol_refused(self):
        reg = dict(self.reg, selection="select_best_by_query")
        with self.assertRaisesRegex(ValueError, "selection protocol"):
            review.frozen_inputs(reg, self.audit)

    def test_wrong_selected_step_refused(self):
        name = "s2048-s_only"
        entry = deepcopy(self.audit["cases"][name])
        entry["endpoints"]["selected"]["step"] = 178
        with self.assertRaisesRegex(ValueError, "first-minimum selection"):
            self.replay(name, entry)

    def test_confusion_with_wrong_class_denominator_refused(self):
        name = "s64-s_plus_o"
        entry = self.corrupted(name, lambda rows: rows[4]["validation"]["support"].reverse())
        entry["history"][4]["validation"]["support"][0] = 4
        entry["history_sha256"] = digest(entry["history"])
        with self.assertRaisesRegex(ValueError, "Development confusion"):
            self.replay(name, entry)


if __name__ == "__main__":
    unittest.main()
