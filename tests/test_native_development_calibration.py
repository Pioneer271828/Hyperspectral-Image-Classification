"""Calibration through the WP07 evaluation, admission, and checkpoint paths."""

from copy import deepcopy
from dataclasses import replace
from math import fsum, log
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from model.research_config import canonical_json
from research_runtime import code_snapshot
from scripts import run_native_released_points as cli
from tests.native_released_bank_fixture import fixture
from tests.test_native_released_production import release_for
from transfer import native_development_calibration as calibration
from transfer import native_released_real as real, native_released_training as sparse
from transfer import native_scale_training as training, registered_development as dev
from transfer.native_scale_campaign import packet, read
from transfer.native_released_points import HEADS
from transfer.xuzhou_multiscale_audit import _exact


def _options(spec):
    return {"registered": spec, "producer": spec["producer"], "released": sparse}


class DevelopmentCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_registered_observer_matches_complete_scalar_probability_reference(self):
        spec = sparse.contract(9, 64, "joint", 4, "calibration-test", calibration=True)
        run = training.Run(**_options(spec))
        expected = {}

        def collect(event, actual, tensors, points):
            for head, tensor in zip(HEADS, tensors[:3], strict=True):
                panel = expected.setdefault((event["band"], head), [])
                for (_, label), cell in zip(points.points, points.cells, strict=True):
                    panel.append((label, tensor[cell].tolist()))

        with patch.object(run, "_forward", wraps=run._forward) as forwards:
            rich = run.evaluate(0, detailed=True, observe=collect)
        self.assertEqual(forwards.call_count, len(spec["validation"]))
        old = training.Run(**_options({k: v for k, v in spec.items() if k != "development_calibration"}))
        plain = old.evaluate(0, detailed=True)
        self.assertEqual(canonical_json(plain), canonical_json({k: v for k, v in rich.items() if k != "calibration"}))
        calibration.verify(rich, spec["validation"])
        differences = calibration.paired_deltas(rich["calibration"], rich["calibration"], "full")
        self.assertEqual(differences["fused"]["brier_delta"], 0.)
        control = sparse.contract(9, 64, "mean", 4, spec["producer"], calibration=True)
        comparison = training.Run(**_options(control)).evaluate(0)
        paired = calibration.paired_deltas(comparison["calibration"], rich["calibration"], "full")
        self.assertTrue(any(value["brier_delta"] != 0. for value in paired.values()))
        self.assertGreater(len({rich["calibration"]["panels"]["full"]["heads"][h]["brier_sum"] for h in HEADS}), 1)
        for (band, head), predictions in expected.items():
            observed = rich["calibration"]["panels"][band]["heads"][head]
            self.check_scalar(observed, predictions, 9)

    def check_scalar(self, observed, points, classes):
        nll, brier = [], []
        by_class = {k: [0] * classes for k in ("n", "correct", "errors", "high_confidence_errors")}
        bins = {k: [0] * 10 for k in ("n", "correct", "confidence_sum")}
        for label, p in points:
            truth = label - 1
            chosen = p.index(max(p))
            correct = chosen == truth
            conf = p[chosen]
            slot = next(i for i in range(10) if i / 10 <= conf < (i + 1) / 10 or i == 9)
            nll.append(-log(max(1e-8, p[truth])))
            brier.append(fsum((score - (i == truth))**2 for i, score in enumerate(p)))
            by_class["n"][truth] += 1
            by_class["correct"][truth] += correct
            by_class["errors"][truth] += not correct
            by_class["high_confidence_errors"][truth] += conf >= 0.8 and not correct
            bins["n"][slot] += 1
            bins["correct"][slot] += correct
            bins["confidence_sum"][slot] += conf
        self.assertEqual(observed["n"], len(points))
        self.assertAlmostEqual(observed["nll_sum"], fsum(nll), places=12)
        self.assertAlmostEqual(observed["brier_sum"], fsum(brier), places=12)
        self.assertEqual(observed["by_class"], by_class)
        for name in ("n", "correct"):
            self.assertEqual(observed["by_bin"][name], bins[name])
        np.testing.assert_allclose(observed["by_bin"]["confidence_sum"], bins["confidence_sum"], atol=1e-12, rtol=0)

    def test_band_edges_ties_and_conflicting_points(self):
        probability_rows = [[0.1] * 10, [0.8, 0.2, *([0.] * 8)], [1., *([0.] * 9)]]
        hist = np.zeros((3, 10), dtype=np.int64)
        hist[0, 0], hist[0, 1], hist[1, 1], hist[2, 0], hist[2, 1] = 1, 1, 2, 1, 1
        points = [(1, probability_rows[0]), (2, probability_rows[0]), (2, probability_rows[1]),
                  (2, probability_rows[1]), (1, probability_rows[2]), (2, probability_rows[2])]
        holder = calibration.HeadTotals(10)
        nll = fsum(-log(max(1e-8, p[label - 1])) for label, p in points)
        with patch.object(calibration, "CELL_BATCH", 1):
            holder.add(np.array(probability_rows), hist, {"count": len(points), "nll_sum": nll})
        self.check_scalar(holder.snapshot(), points, 10)
        self.assertEqual(holder.snapshot()["by_class"]["high_confidence_errors"][1], 3)
        self.assertEqual(holder.snapshot()["by_bin"]["n"], [0, 2, 0, 0, 0, 0, 0, 0, 2, 2])
        low = calibration.HeadTotals(11)
        low.add(np.full((1, 11), 1 / 11), np.eye(11, dtype=np.int64)[:1], {"count": 1, "nll_sum": log(11)})
        self.check_scalar(low.snapshot(), [(1, [1 / 11] * 11)], 11)
        self.assertEqual(low.snapshot()["by_bin"]["n"][0], 1)
        with self.assertRaisesRegex(ValueError, "normalized probabilities"):
            holder.add(np.zeros_like(probability_rows), hist, {"count": 6, "nll_sum": nll})

    def test_unapproved_missing_duplicate_and_reordered_inputs(self):
        spec = sparse.contract(9, 64, "joint", 4, "calibration-test", calibration=True)
        run = training.Run(**_options(spec))
        events = spec["validation"]
        ref = run.evaluate(0)
        with self.assertRaisesRegex(ValueError, "repeated or out of order"):
            calibration.Calibration(events).verify_next(events[1], *run._materialize(run._val, events[1])[::2])
        altered = deepcopy(ref["calibration"])
        altered["panels"]["full"]["roster"] = "different roster"
        altered["sha256"] = calibration.digest({k: v for k, v in altered.items() if k != "sha256"})
        with self.assertRaisesRegex(ValueError, "same ordered"):
            calibration.paired_deltas(ref["calibration"], altered, "full")
        with self.assertRaisesRegex(ValueError, "Duplicate registered"):
            calibration.Calibration([events[0], events[0]])
        with self.assertRaisesRegex(ValueError, "separately approved"):
            training.evaluate_validation(run.model, events, 0, Mock(), Mock(), calibration=True)
        actual, labels, points = run._materialize(run._val, events[0])
        for wrong in (None, replace(points, points=points.points[::-1]),
                      replace(points, points=(*points.points, points.points[-1])),
                      replace(points, points=tuple((p, 0) for p, _ in points.points))):
            no_forward = Mock()
            with self.assertRaises(ValueError):
                training.evaluate_validation(run.model, events, 0, lambda _: (actual, labels, wrong),
                                             no_forward, released=sparse, calibration=True)
            no_forward.assert_not_called()

    def test_atomic_prefix_resume_and_restart_after_failed_evaluation(self):
        spec = sparse.contract(9, 64, "joint", 4, "calibration-test", calibration=True)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            options = _options(spec)
            def execute(phase, previous=None, *, name=None):
                return training.execute(phase=phase, path=folder / (name or phase), prior=previous, **options)

            def load(name):
                return packet(dev._pin(folder / name), folder)

            execute("prefix")
            prior = load("prefix")
            original = calibration.Calibration.record_view

            def interrupted(accumulator, event, row):
                if accumulator._cursor == 1:
                    raise OSError("interrupted calibration event")
                return original(accumulator, event, row)

            with patch.object(calibration.Calibration, "record_view", interrupted):
                with self.assertRaisesRegex(OSError, "interrupted calibration"):
                    execute("resume", prior)
            self.assertFalse((folder / "resume").exists())
            self.assertTrue(_exact(prior, load("prefix")))
            with patch("transfer.development_bank.os.link", side_effect=OSError("interrupted publish")):
                with self.assertRaisesRegex(OSError, "interrupted publish"):
                    execute("resume", prior)
            self.assertEqual([p.name for p in folder.iterdir()], ["prefix"])
            self.assertEqual(execute("resume", prior)["updates"], 4)
            execute("full")
            self.assertEqual(execute("completed", load("resume"))["updates"], 0)
            self.assertTrue(_exact(load("full"), load("resume")))
            self.assertTrue(_exact(load("full"), load("completed")))
            with self.assertRaisesRegex(ValueError, "new destination"):
                execute("completed", load("resume"))
            corrupted = load("prefix")
            corrupted["validation"][0]["calibration"]["panels"]["full"]["heads"]["fused"]["brier_sum"] = 0.
            with self.assertRaisesRegex(ValueError, "checksum"):
                training.Run(**options).restore(corrupted, 2)

    def test_approved_production_entry_over_synthetic_banks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            code = code_snapshot()
            pins, intake = fixture(root, code, design=real.PAVIA_DESIGN)
            preflight = pins["paviaU"]
            case = read(preflight, root)["draft"]["cases"][7]
            states = {}
            for name, marker, phases in (
                ("default", None, ("prefix", "resume", "completed")),
                ("with-metrics", calibration.PROTOCOL, ("prefix", "resume", "completed")),
                ("bad-protocol", "query", ("prefix",)),
            ):
                path = root / name
                release = release_for(root, preflight, case, path, code, "split")
                if marker is not None:
                    release = dev._json_new(root / (name + "-opt-in.json"),
                                           {**read(release, root), "development_calibration": marker})
                command = ["--mode", "real-stage", "--runs", str(root), "--out", str(path),
                           "--expected-commit", code["commit"], "--preflight", preflight["path"], preflight["sha256"],
                           "--release", release["path"], release["sha256"], "--case", case["id"], "--phase"]
                if name == "bad-protocol":
                    forbidden_intake = Mock(side_effect=AssertionError("Bad release opened the bank"))
                    with self.assertRaisesRegex(ValueError, "approval does not bind"):
                        cli.main([*command, "prefix"], intake=forbidden_intake)
                    forbidden_intake.assert_not_called()
                    continue
                for phase in phases:
                    cli.main([*command, phase], intake=intake)
                complete = read(dev._pin(path / "completed.json"), root)
                self.assertEqual(complete["updates"], 0)
                states[name] = packet(complete["checkpoint"], root)
            old, rich = states["default"], states["with-metrics"]
            for step in rich["validation"]:
                observed = step.pop("calibration")
                self.assertTrue(all(panel["heads"]["fused"]["n"] == 9 for panel in observed["panels"].values()))
                self.assertEqual(sum(row["released"]["points"] == 0 for row in step["rows"]), 2)
            self.assertTrue(all(_exact(old[k], rich[k]) for k in old if k != "registration"))


if __name__ == "__main__":
    unittest.main()
