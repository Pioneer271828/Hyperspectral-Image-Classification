"""Use the released bounded fixtures to check all arms through the normal stages."""

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts import run_wp01_joint_order as cli
from model.research_config import digest
from research_runtime import ROOT, code_snapshot
from transfer import matched_route_admission as admission, registered_development as dev
from transfer.curriculum_joint_order import OrderedObservation, new_run
from tests.test_curriculum_cli import prepared


class JointOrderTests(unittest.TestCase):
    def fixture(self, root, classes, *, updates=None):
        if classes == 22 and updates is None:
            updates = 48
        base = prepared(root, classes=classes, arm="off", updates=updates)
        request = dev._json_new(root/"request.json", dict(
            weights=base["source"], sidecar=base["metadata"], development=base["development"], exposure=base["exposure"],
        ))
        code = code_snapshot()
        pin = cli.register("synthetic", request, root/"registration", code)
        return pin, code

    def test_four_arms_at_three_class_counts_and_strict_completion(self):
        for classes in (3, 9, 22):
            with self.subTest(classes=classes), TemporaryDirectory() as folder:
                pin, code = self.fixture(Path(folder), classes)
                value = admission.read(pin)
                previous = None
                for case in value["cases"]:
                    cli.run_stage(pin, code, case, "full")
                    prefix = cli.run_stage(pin, code, case, "prefix")
                    if previous:
                        with self.assertRaisesRegex(ValueError, "Cross-arm"):
                            cli.run_stage(pin, code, case, "resume", previous)
                    command = [sys.executable, "-B", "-m", "scripts.run_wp01_joint_order",
                               "--expected-commit", code["commit"], "stage",
                               "--registration", pin["path"], pin["sha256"], "--case", case,
                               "--stage", "resume", "--prior", prefix["path"], prefix["sha256"]]
                    child = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=os.environ.copy())
                    self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                    resume = dev._pin(Path(value["root"])/"attempts"/case/"resume/status.json")
                    with patch.object(torch.optim.Adam, "step", side_effect=AssertionError("completed reentry updated")):
                        final = admission.read(cli.run_stage(pin, code, case, "completed", resume))
                    self.assertEqual(final["new_updates"], 0)
                    previous = prefix
                receipt = admission.read(cli.complete(pin, code))
                self.assertEqual(receipt["status"], "passed_exact_recovery")
                self.assertEqual(receipt["updates"], 8*value["budget"])
                self.assertEqual(len(receipt["cases"]), 4)
                for row in receipt["cases"].values():
                    for endpoint in row["endpoints"].values():
                        self.assertEqual(set(endpoint["heads"]), {"fused", "graph", "cnn"})
                        self.assertEqual(endpoint["heads"]["cnn"]["support"], [5]*classes)

    def test_short_22_class_pool_cannot_fake_an_observation_contrast(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "no nondegenerate observation order contrast"):
                self.fixture(Path(folder), 22, updates=24)

    def test_same_band_count_with_wrong_identity_refused(self):
        with TemporaryDirectory() as folder:
            pin, code = self.fixture(Path(folder), 3)
            _, _, inputs, _ = cli.registered(pin, code)
            original = inputs[4].to_dict()
            for mutation in ("reverse", "drop"):
                with self.subTest(mutation=mutation):
                    obs = deepcopy(original)
                    limited = next(item for item in obs["training"] if len(item["selected_band_ids"]) < len(obs["bands"]["band_ids"]))
                    if mutation == "reverse":
                        limited["selected_band_ids"].reverse()
                    else:
                        limited["selected_band_ids"].pop()
                    obs["policy_hash"] = digest({k: v for k, v in obs.items() if k != "policy_hash"})
                    with patch.object(inputs[4], "to_dict", return_value=obs):
                        with self.assertRaises(ValueError):
                            OrderedObservation(inputs[4], list(range(len(obs["training"]))))

    def test_missing_joint_event_and_wrong_ordering_rejected(self):
        from transfer.curriculum_joint_order import validate_orders
        full = [0, 1, 2, 3]
        sample = ["x", "y", "z", "z"]
        bands = ["a", "a", "a", "b"]
        orders = dict(none=full, s_only=[1, 0, 2, 3], o_only=[0, 1, 3, 2], s_plus_o=[1, 0, 3, 2])
        validate_orders(orders, full, sample, bands)
        missing = dict(orders, s_plus_o=[1, 0, 3, 3])
        with self.assertRaisesRegex(ValueError, "omitted or duplicated"):
            validate_orders(missing, full, sample, bands)
        leaks = dict(orders, s_plus_o=[2, 0, 3, 1])
        with self.assertRaisesRegex(ValueError, "other factor"):
            validate_orders(leaks, full, sample, bands)

    def test_first_equal_validation_minimum_retained(self):
        with TemporaryDirectory() as folder:
            pin, code = self.fixture(Path(folder), 3)
            _, _, inputs, trials = cli.registered(pin, code)
            source, scene, record, plans, _, _, _ = inputs
            seed, trial = trials["s64-s_plus_o"]
            run = new_run(source, scene, record, plans[seed], trial)
            evaluate = run._evaluate

            def tied(model):
                result = evaluate(model)
                result["nll"] = 1.0
                return result

            with patch.object(run, "_evaluate", side_effect=tied):
                run.advance(3)
            self.assertEqual(run.selected_step, 1)
            self.assertEqual([row["validation"]["nll"] for row in run.history], [1.0]*3)

    def test_real_launch_requires_separate_exact_authorization(self):
        with self.assertRaisesRegex(ValueError, "separate explicit launch"):
            cli.authorize_real(None, None, None, None)


if __name__ == "__main__":
    unittest.main()
