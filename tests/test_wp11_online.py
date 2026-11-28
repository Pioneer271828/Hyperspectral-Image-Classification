"""Online deployment contract tests without training or real observations."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from evaluation.wp11_online_fixture import fixture_request
from evaluation.wp11_deployment_synthetic import models
from inference.native_deployment import Runtime
from inference.wp11_online import open_stream
import inference.wp11_online as online


class OnlineTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        full, light = models(64, "xuzhou")
        self.runtime = Runtime(device="cpu", full=full, light=light)

    def stream(self, **overrides):
        options = dict(commit="synthetic", fixture="test", threshold=0., min_coverage=.8, heavy_budget=1)
        return open_stream(self.root, self.runtime, **{**options, **overrides})

    def test_eof_can_leave_the_budget_unused(self):
        with self.stream(heavy_budget=9) as stream:
            self.assertEqual(stream.summary()["completed_requests"], 0)
            result = stream.consume(0, fixture_request(24, "known"))
            self.assertEqual(result["route"], "light")
            summary = stream.summary()
            self.assertEqual(summary["counts"]["full_calls"], 0)
            self.assertEqual(summary["heavy_budget"], 9)

    def test_required_full_after_the_limit_is_charged_with_its_reason(self):
        with self.stream() as stream:
            first = stream.consume(0, fixture_request(31, "unknown"))
            second = stream.consume(1, fixture_request(32, "light-fault"), fault="light")
            self.assertEqual(first["overage"], 0)
            self.assertEqual(second["overage"], 1)
            self.assertEqual(second["counts"]["light_calls"], 1)
            self.assertEqual(second["counts"]["graph_builds"], 1)
            self.assertEqual(len(second["heads"]), 3)
            self.assertEqual(stream.summary()["overage_causes"], {"light_failure": 1})

    def test_a_declined_frozen_margin_also_has_an_overage_reason(self):
        with self.stream(heavy_budget=0, threshold=.5) as stream:
            with patch("inference.native_deployment.gate_score", return_value=.25):
                row = stream.consume(0, fixture_request(3, "known"))
            self.assertEqual(row["route_reason"], "below_frozen_margin")
            self.assertEqual(stream.summary()["overage_causes"], {"below_frozen_margin": 1})
            self.assertEqual(row["counts"]["gate_calls"], 1)

    def test_required_full_failure_publishes_error_without_a_prediction(self):
        compute = self.runtime._full

        def fail_after_forward(*args):
            compute(*args)
            raise RuntimeError("Synthetic failure after full execution")

        with self.stream(heavy_budget=0) as stream, patch.object(
                self.runtime, "_full", side_effect=fail_after_forward):
            row = stream.consume(0, fixture_request(1, "unknown"))
            self.assertEqual(row["status"], "required_full_failed")
            self.assertEqual(row["route_reason"], "metadata_or_coverage")
            self.assertEqual(row["counts"]["full_calls"], 1)
            self.assertEqual(row["counts"]["graph_builds"], 1)
            self.assertEqual(row["heads"], [])
            self.assertEqual(stream.summary()["published"], 0)
            self.assertEqual(stream.summary()["heavy_overage"], 1)

    def test_completed_reentry_and_contract_changes(self):
        request = fixture_request(1, "known")
        with self.stream() as stream:
            original = stream.consume(0, request)
        with self.stream() as stream, patch.object(self.runtime, "run", side_effect=AssertionError("recomputed")):
            replay = stream.consume(0, request)
            self.assertTrue(replay["replayed"])
            self.assertEqual(replay["heads"], original["heads"])
            self.assertEqual(stream.summary()["counts"]["light_calls"], 1)
            with self.assertRaisesRegex(ValueError, "identity changed"):
                stream.consume(0, fixture_request(4, "known"))
            with self.assertRaisesRegex(ValueError, "sequence gap"):
                stream.consume(2, fixture_request(2, "known"))
        with self.assertRaisesRegex(ValueError, "exact stream execution contract"):
            with self.stream(heavy_budget=2):
                self.fail("Mismatched policy opened")

    def test_interrupted_commit_is_not_counted_as_known_work(self):
        request = fixture_request(17, "unknown")
        publish = online._publish

        def stop_before_result(path, write):
            if path.name.endswith(".result.pt"):
                raise InterruptedError("Synthetic interruption after full work, before commit")
            publish(path, write)

        with self.stream() as stream, patch("inference.wp11_online._publish", side_effect=stop_before_result):
            with self.assertRaises(InterruptedError):
                stream.consume(0, request)
        with self.stream() as stream:
            self.assertEqual(stream.summary()["pending_attempts"], 1)
            self.assertEqual(stream.summary()["counts"]["full_calls"], 0)
            with self.assertRaisesRegex(ValueError, "exact pending"):
                stream.consume(0, request)
            with self.assertRaisesRegex(ValueError, "exact pending"):
                stream.consume(0, fixture_request(18, "unknown"), retry_pending=True)
            result = stream.consume(0, request, retry_pending=True)
            self.assertEqual(result["attempts"], 2)
            summary = stream.summary()
            self.assertEqual(summary["pending_attempts"], 0)
            self.assertEqual(summary["counts"]["full_calls"], 1)
            self.assertEqual(summary["uncertain_attempts"], 1)
            self.assertEqual(summary["unconfirmed_extra_upper_bounds"]["full_calls"], 1)

    def test_a_competing_writer_and_changed_prediction_are_refused(self):
        with self.stream() as stream:
            with self.assertRaisesRegex(ValueError, "active writer"):
                with self.stream():
                    self.fail("Concurrent writer opened")
            stream.consume(0, fixture_request(2, "known"))
        path = self.root / "000000000000.result.pt"
        packet = torch.load(path, weights_only=True)
        packet["predictions"][0][0, 0] += .125
        torch.save(packet, path)
        with self.assertRaisesRegex(ValueError, "prediction changed"):
            with self.stream():
                self.fail("Changed result reopened")
