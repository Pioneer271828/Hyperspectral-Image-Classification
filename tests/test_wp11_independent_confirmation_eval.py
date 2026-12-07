"""Unit tests for WP11 independent physical confirmation evaluation (wrong-exit, three-head protection, calibration)."""
import unittest

import numpy as np

from scripts.evaluate_wp11_independent_confirmation import calibrate_on_tiles, evaluate_routing


def _make_tile(tid, labels, light_probs, fused_probs, graph_probs=None, cnn_probs=None):
    return dict(
        id=f"tile-{tid}",
        tile_id=tid,
        role="confirmation",
        box=[0, 2, 0, 2],
        labels=np.asarray(labels, dtype=np.int64),
        light=np.asarray(light_probs, dtype=np.float32),
        full=dict(
            fused=np.asarray(fused_probs, dtype=np.float32),
            graph=np.asarray(fused_probs if graph_probs is None else graph_probs, dtype=np.float32),
            cnn=np.asarray(fused_probs if cnn_probs is None else cnn_probs, dtype=np.float32),
        ),
    )


class WP11IndependentConfirmationEvalTests(unittest.TestCase):
    def test_wrong_exit_small_class_and_three_head_protection(self):
        t1 = _make_tile(
            1,
            labels=[1, 1, 3, 0],
            light_probs=[[0.9, 0.05, 0.05], [0.85, 0.1, 0.05], [0.7, 0.2, 0.1], [0.4, 0.3, 0.3]],
            fused_probs=[[0.9, 0.05, 0.05], [0.9, 0.05, 0.05], [0.1, 0.1, 0.8], [0.4, 0.3, 0.3]],
        )
        t2 = _make_tile(
            2,
            labels=[2, 2, 0, 0],
            light_probs=[[0.05, 0.9, 0.05], [0.05, 0.9, 0.05], [0.3, 0.4, 0.3], [0.3, 0.4, 0.3]],
            fused_probs=[[0.05, 0.9, 0.05], [0.05, 0.9, 0.05], [0.3, 0.4, 0.3], [0.3, 0.4, 0.3]],
        )

        ev_fast = evaluate_routing([t1, t2], ["tile-1", "tile-2"], classes=3, small_class_threshold=2)
        self.assertEqual(ev_fast["small_classes"], [3])
        self.assertEqual(ev_fast["accepted_tiles"], 2)
        self.assertEqual(ev_fast["wrong_exit_points"], 1)
        self.assertEqual(ev_fast["full_correct_wrong_exit"], 1)
        self.assertEqual(ev_fast["small_class_summary"]["wrong_exit_points"], 1)
        self.assertEqual(ev_fast["small_class_summary"]["full_correct_wrong_exit"], 1)
        self.assertAlmostEqual(ev_fast["small_class_summary"]["worst_small_class_recall_delta_vs_fused"], -1.0)
        self.assertAlmostEqual(ev_fast["three_head_protection"]["fused"]["delta_oa"], -0.2)

        ev_safe = evaluate_routing([t1, t2], ["tile-2"], classes=3, small_class_threshold=2)
        self.assertEqual(ev_safe["accepted_tiles"], 1)
        self.assertEqual(ev_safe["wrong_exit_points"], 0)
        self.assertEqual(ev_safe["fallback_fast_errors"], 1)
        self.assertEqual(ev_safe["fallback_corrected"], 1)
        self.assertEqual(ev_safe["small_class_summary"]["wrong_exit_points"], 0)
        self.assertAlmostEqual(ev_safe["three_head_protection"]["fused"]["delta_oa"], 0.0)

    def test_calibrate_on_tiles_falls_back_to_keep_full_when_unsafe(self):
        t1 = _make_tile(
            1,
            labels=[1, 2, 0, 0],
            light_probs=[[0.01, 0.99], [0.99, 0.01], [0.99, 0.01], [0.99, 0.01]],
            fused_probs=[[0.99, 0.01], [0.01, 0.99], [0.99, 0.01], [0.99, 0.01]],
        )
        cal = calibrate_on_tiles([t1], classes=2, criterion="margin", thresholds=[0.1, 0.5, 0.9])
        self.assertEqual(cal["selected_kind"], "full")
        self.assertIsNone(cal["selected_threshold"])


if __name__ == "__main__":
    unittest.main()
