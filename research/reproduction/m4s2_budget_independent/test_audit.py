"""Contract and exact arithmetic tests for the independent M4-S2 entry point."""

import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit import (
    EvidenceError, HONGHU, LAUNCH, PREPARED, SCENES, SEEDS, check_campaign_claims,
    compare, contrast, counts, crosscheck_source_csv, load_candidate, read_json,
)


PRODUCER = "1" * 40
FAKE_HASH = "a" * 64


def fixture():
    baseline, rows, replay_cases = {}, [], {}
    train_counts = {}
    for seed in SEEDS:
        case = {"seed": seed, "source_sha256": FAKE_HASH, "fixed_raw_sha256": FAKE_HASH,
                "fixed_calibrated_sha256": FAKE_HASH, "committed_training_sha256": FAKE_HASH,
                "decision_packet_sha256": FAKE_HASH, "training_updates_in_analysis": 0,
                "source_forwards": 3, "target_repeat_forwards": 6}
        task_counts = dict.fromkeys(SCENES, 100)
        case["train_readout"] = {
            "first_step": 1504, "stop_step": 1803, "first_maximum": 1593,
            "task_counts": task_counts, "invocations": 1,
            "validation": [{"step": step, "macro_oa": 0.95, "val_loss": 0.2} for step in range(1533, 1804, 30)],
        }
        source_counts, matrices = {}, {}
        for key in ("step1503", "step1803", "source_stability", "stability"):
            case[key] = {}
        for scene, (size, train_total, val_total) in SCENES.items():
            source_counts[scene], matrices[scene] = {}, {}
            for key in ("step1503", "step1803", "source_stability", "stability"):
                case[key][scene] = {}
            for role, total in (("train", train_total), ("val", val_total)):
                supports = tuple([1] * (size - 1) + [total - size + 1])
                matrix = [[value if i == j else 0 for j in range(size)] for i, value in enumerate(supports)]
                source_counts[scene][role] = (supports, supports)
                matrices[scene][role] = matrix
                claim = {"support": list(supports), "confusion": matrix,
                         "oa": 100, "aa": 100, "recall": [100] * size}
                for key in ("step1503", "step1803"):
                    case[key][scene][role] = copy.deepcopy(claim)
                for key in ("source_stability", "stability"):
                    case[key][scene][role] = {"points": total, "decision_changes": 0, "recall_delta_pp": [0] * size}
                if role == "train":
                    train_counts[scene] = list(supports)
        rows.append(case)
        baseline[seed] = {
            "counts": source_counts, "matrices": matrices, "raw1503_sha256": FAKE_HASH,
            "schedule_prefix_sha256": FAKE_HASH, "extension_task_counts": dict(task_counts),
        }
        equality = dict.fromkeys(("model", "optimizer", "scheduler", "rng"), True)
        replay_cases[str(seed)] = {"packet_sha256": FAKE_HASH, "receipt": {
            "seed": seed, "step_range": [1473, 1503], "updates": 30,
            "structural_pass": True, "finite_state": True, "archived_early_sha256": FAKE_HASH,
            "historical_target_sha256": FAKE_HASH, "schedule_sha256": FAKE_HASH,
            "task_order": [[step, "paviaU"] for step in range(1474, 1504)],
            "state_exact": equality, "rng_equal": {"python": True},
            "model_difference": {"unequal_discrete": 0}, "optimizer_difference": {"unequal_discrete": 0},
            "decisions": copy.deepcopy(case["source_stability"]), "decision_changes": 0,
        }}
    shared = {"code": PRODUCER, "launch": LAUNCH, "prepared": PREPARED, "test_labels_read": 0, "query_labels_read": 0}
    candidate = {
        **shared, "rows": rows, "train_counts": train_counts, "optimizer_steps_per_arm": [1503, 1803],
        "inference_forwards_per_scene_per_arm": 1, "historical_replay_updates": 90, "extension_updates": 900,
        "eval_environment": {"threads": 2, "deterministic": True, "cudnn_tf32": True, "matmul_tf32": False},
    }
    replay = {**shared, "replay_updates": 90, "seeds": list(SEEDS), "cases": replay_cases}
    return baseline, candidate, replay


class CandidateEvidence(unittest.TestCase):
    def setUp(self):
        self.baseline, self.candidate, self.replay = fixture()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def write(self, filename, value):
        path = self.directory / filename
        data = json.dumps(value).encode()
        path.write_bytes(data)
        return path, hashlib.sha256(data).hexdigest()

    def load(self):
        replay_path, replay_pin = self.write("replay-review.json", self.replay)
        self.candidate.setdefault("review_sha256", replay_pin)
        candidate_path, pin = self.write("fixed-endpoints.json", self.candidate)
        return load_candidate(candidate_path, pin, replay_path, replay_pin, PRODUCER, self.baseline)

    def test_zero_gain_does_not_admit_and_different_rolling_best_is_allowed(self):
        candidate, _, _ = self.load()
        summary, scenes, classes, class_means = compare(self.baseline, candidate)
        self.assertFalse(summary["admitted"])
        self.assertEqual(summary["macro_oa"]["delta_mean_exact_pp"], "0")
        self.assertEqual(summary["checks"]["improving_seeds"]["seeds"], [])
        self.assertEqual((len(scenes), len(classes), len(class_means)), (9, 120, 40))

    def test_substituting_the_rolling_best_step_is_rejected(self):
        self.candidate["optimizer_steps_per_arm"][1] = 1593
        with self.assertRaisesRegex(EvidenceError, "fixed"):
            self.load()

    def test_mixing_historical_replay_into_new_budget_is_rejected(self):
        self.candidate["extension_updates"] = 990
        with self.assertRaisesRegex(EvidenceError, "extension_updates"):
            self.load()

    def test_same_budget_with_a_different_frozen_task_multiset_is_rejected(self):
        tasks = self.candidate["rows"][0]["train_readout"]["task_counts"]
        tasks["paviaU"] += 1
        tasks["xuzhou"] -= 1
        with self.assertRaisesRegex(EvidenceError, "task counts"):
            self.load()

    def test_repeated_candidate_decision_change_is_rejected(self):
        self.candidate["rows"][0]["stability"][HONGHU]["val"]["decision_changes"] = 1
        with self.assertRaisesRegex(EvidenceError, "repeated fixed decisions changed"):
            self.load()

    def test_historical_replay_float_drift_is_recorded_separately(self):
        review = self.replay["cases"]["64"]["receipt"]
        review["state_exact"]["model"] = False
        review["decisions"][HONGHU]["val"]["decision_changes"] = 1
        review["decision_changes"] = 1
        _, _, result = self.load()
        self.assertEqual(result[64]["validation_decision_changes"][HONGHU], 1)
        self.assertFalse(result[64]["state_exact"]["model"])

    def test_pinned_native_role_and_class_denominators(self):
        with self.subTest("role"):
            self.candidate["rows"][0]["step1803"][HONGHU]["query"] = 1
            with self.assertRaisesRegex(EvidenceError, "role coverage"):
                self.load()
        del self.candidate["rows"][0]["step1803"][HONGHU]["query"]
        with self.subTest("denominators"):
            evidence = self.candidate["rows"][0]["step1803"][HONGHU]["val"]
            evidence["confusion"][0][0] += 1
            evidence["support"][0] += 1
            evidence["confusion"][-1][-1] -= 1
            evidence["support"][-1] -= 1
            with self.assertRaisesRegex(EvidenceError, "class denominators"):
                self.load()

    def test_candidate_cannot_change_prepared_hash_or_historical_endpoint(self):
        with self.subTest("prepared"):
            self.candidate["prepared"] = FAKE_HASH
            with self.assertRaisesRegex(EvidenceError, "prepared manifest"):
                self.load()
        self.candidate["prepared"] = PREPARED
        with self.subTest("historical source"):
            self.candidate["rows"][0]["source_sha256"] = "b" * 64
            with self.assertRaisesRegex(EvidenceError, "incorrect original 1503 state"):
                self.load()

    def test_readout_metrics_are_never_taken_on_trust(self):
        self.candidate["rows"][0]["step1803"]["paviaU"]["val"]["oa"] = 99
        with self.assertRaisesRegex(EvidenceError, "published value differs"):
            self.load()

    def test_duplicate_seed_and_missing_seed_are_rejected(self):
        self.candidate["rows"][1] = self.candidate["rows"][0]
        with self.assertRaisesRegex(EvidenceError, "three ordered model seeds"):
            self.load()

    def test_original_byte_pin_and_duplicate_json_key(self):
        path, pin = self.write("artifact.json", {"seed": 64})
        duplicate = b'{"seed":64, "seed":64}'
        path.write_bytes(duplicate)
        with self.assertRaisesRegex(EvidenceError, "SHA-256 mismatch"):
            read_json(path, pin)
        with self.assertRaisesRegex(EvidenceError, "duplicate JSON key"):
            read_json(path, hashlib.sha256(duplicate).hexdigest())


class Recount(unittest.TestCase):
    def test_matrix_rejects_boolean_cells_and_zero_denominator(self):
        for matrix, supports, error in (([[True]], [1], "non-integer"), ([[0]], [0], "row totals")):
            with self.subTest(matrix=matrix), self.assertRaisesRegex(EvidenceError, error):
                counts({"confusion": matrix, "support": supports}, 1, "synthetic")

    def test_exact_inclusive_protections_and_strict_zero(self):
        for threshold in (Fraction(-1, 2), Fraction(-2)):
            self.assertTrue(contrast([0], [threshold], threshold)["passed"])
            self.assertFalse(contrast([0], [threshold - Fraction(1, 10**12)], threshold)["passed"])
        self.assertFalse(contrast([0], [Fraction(0)], 0, strict=True)["passed"])
        self.assertTrue(contrast([0], [Fraction(1, 10**12)], 0, strict=True)["passed"])

    def test_honghu_gain_offsets_and_rare_class_failure_are_visible(self):
        baseline, candidate = {}, {}
        for seed in SEEDS:
            baseline[seed] = {"counts": {}}
            candidate[seed] = {}
            for scene, (size, _, _) in SCENES.items():
                n = (100,) * size
                before = (80,) * size
                train = (25, 26) + (30,) * (size - 2)
                baseline[seed]["counts"][scene] = {"train": (train, train), "val": (n, before)}
                after = list(before)
                if scene == HONGHU:
                    after[:3] = [77, 77, 90]
                else:
                    after[2] = 78
                candidate[seed][scene] = (n, tuple(after))
        summary, _, _, class_means = compare(baseline, candidate)
        self.assertFalse(summary["admitted"])
        self.assertTrue(summary["macro_oa_contributions"]["mean"]["honghu_gain_fully_offset"])
        self.assertAlmostEqual(summary["scene_means"][HONGHU]["oa"]["delta_mean"], 4 / 22)
        self.assertEqual(summary["checks"]["improving_seeds"]["seeds"], [])
        protected = [r for r in summary["checks"]["rare_class_recall"] if r["scene"] == HONGHU]
        self.assertEqual([(r["class_id"], r["passed"]) for r in protected], [(1, False)])
        self.assertEqual([r["delta_correct_across_seed_runs"] for r in class_means if r["scene"] == HONGHU][:3],
                         [-9, -9, 30])

    def test_favorable_macro_with_two_seeds_but_not_protected_is_rejected(self):
        baseline, candidate = {}, {}
        for seed in SEEDS:
            baseline[seed] = {"counts": {}}
            candidate[seed] = {}
            for scene, (size, _, _) in SCENES.items():
                n = (50,) * size
                train = (25,) + (40,) * (size - 1)
                b = (20,) * size
                a = (18, 35) + b[2:] if scene == HONGHU and seed != 2048 else b
                baseline[seed]["counts"][scene] = {"train": (train, train), "val": (n, b)}
                candidate[seed][scene] = (n, a)
        summary, _, _, _ = compare(baseline, candidate)
        self.assertFalse(summary["admitted"])
        self.assertTrue(summary["checks"]["macro_mean_gain"]["passed"])
        self.assertEqual(summary["checks"]["improving_seeds"]["seeds"], [64, 512])
        self.assertEqual([r["delta_exact_pp"] for r in summary["checks"]["rare_class_recall"] if not r["passed"]],
                         ["-8/3"])

    def test_false_producer_admission_is_detected_without_changing_exact_result(self):
        baseline, _, _ = fixture()
        candidate = {seed: {scene: case["counts"][scene]["val"] for scene in SCENES}
                     for seed, case in baseline.items()}
        summary, scenes, classes, _ = compare(baseline, candidate)
        decision = {
            "seed_macro_oa": {"step1503": [100] * 3, "step1803": [100] * 3},
            "paired_delta_pp": [0] * 3, "mean_delta_pp": 0, "sample_sd_pp": 0,
            "per_scene_deltas_pp": {scene: {"oa": [0] * 3, "aa": [0] * 3, "recall": [[0] * size] * 3}
                                    for scene, (size, _, _) in SCENES.items()},
            "gates": {"positive_mean": True, "positive_seeds": False, f"{HONGHU}/oa": True,
                      **{f"{scene}/aa": True for scene in SCENES},
                      **{f"{r['scene']}/class-{r['class_id']}": True for r in summary["checks"]["rare_class_recall"]}},
            "admitted": True,
        }
        self.assertEqual(check_campaign_claims(decision, summary, scenes, classes),
                         {"disagreeing_gates": ["positive_mean"], "admission_matches": False})

    def test_historical_candidate_rows_cannot_replace_the_original_cross_table(self):
        baseline, _, _ = fixture()
        data = ("seed,scene,role,arm,class_id,n,correct,recall\n"
                "64,paviaU,val,candidate,1,1,1,100\n").encode()
        with self.assertRaisesRegex(EvidenceError, "missing 240 source rows"):
            crosscheck_source_csv(data, baseline)


if __name__ == "__main__":
    unittest.main()
