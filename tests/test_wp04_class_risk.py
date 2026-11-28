from dataclasses import replace
import unittest

from evaluation.wp04_class_risk import Counts, net_cells, preselection_signals, replay_gate_by_validation, switch_bounds


RULE = dict(small_class_max_train_labels=25, each_small_class_recall_floor=-0.02, each_dataset_aa_floor=-0.005)
WINDOW = dict(tail_length=2, signal_consecutive_events=2, common_seed_support=2, min_validation_points=1)


def snapshot(matrix, seed=64, step=3, role="val"):
    return Counts("paviaU", seed, role, "fixed", step, "fused", (1, 2), matrix)


class ClassRiskTests(unittest.TestCase):
    def test_factorial_signed_net_does_not_identify_point_switches(self):
        a = snapshot([[5, 1], [2, 3]])
        b = snapshot([[4, 2], [0, 5]])
        c = snapshot([[5, 1], [1, 4]])
        d = snapshot([[3, 3], [0, 5]])
        result = net_cells([a,b,c,d], [1,-1,-1,1])
        self.assertEqual(result["classes"][0]["predictions_net"], [-1,1])
        self.assertEqual(result["classes"][1]["predictions_net"], [1,-1])
        self.assertEqual(switch_bounds(5,3,6), {"lost":[2,3], "recovered":[0,1]})

    def test_guard_refuses_mismatched_identity(self):
        start = snapshot([[2,1], [1,3]])
        for altered in (replace(start, seed=512), replace(start, role="train"), replace(start, head="graph"),
                        replace(start, axis=(2,1)), replace(start, split="other"),
                        replace(start, matrix=((2,2),(1,2))), replace(start, step=33)):
            with self.assertRaises(ValueError):
                net_cells([start,altered], [1,-1])
        self.assertEqual(net_cells([start,replace(start,step=33)], [1,-1], selected=True)["correct_net"], 0)

    def test_legacy_counts_missing_class_and_incomplete_seed_preserved(self):
        pairs = [(snapshot([[2,1],[0,0]],seed), snapshot([[3,0],[0,0]],seed)) for seed in (64,512,2048)]
        evaluation = replay_gate_by_validation(pairs, RULE, (64,512,2048), {"paviaU":[50,5]})
        self.assertIsNone(evaluation["classes"][1]["passing"])
        self.assertIsNone(evaluation["aa_pass"])
        self.assertEqual(evaluation["status"], "not_evaluable")
        missing = replay_gate_by_validation(pairs[:2],RULE,(64,512,2048),{"paviaU":[50,5]})
        self.assertEqual(missing["missing_seeds"],[2048])
        with self.assertRaises(ValueError):
            replay_gate_by_validation([(replace(a,role="train"),b) for a,b in pairs],
                                      RULE,(64,512,2048),{"paviaU":[50,5]})

    def test_preselection_window_nonconstant_denominators_and_gaps(self):
        one = dict(n=1,net=-1,delta_pp=-100.)
        two = dict(n=2,net=-1,delta_pp=-50.)
        missing = dict(n=0,net=0,delta_pp=None)
        signals = preselection_signals({64:{3:one,33:two,63:missing},512:{3:one,33:two},2048:{3:one,63:two}},
                                       [3,33,63,93],{64:93,512:63,2048:93},WINDOW)
        self.assertEqual(signals["earliest"],33)
        self.assertEqual(signals["flagged_complete_windows"],1)
        self.assertEqual(signals["tail"][512]["mean_delta_pp"],-75)
        self.assertIsNone(signals["tail"][64]["mean_delta_pp"])
        self.assertIsNone(signals["tail"][2048]["mean_delta_pp"])
