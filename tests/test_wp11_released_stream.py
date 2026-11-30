"""Physical-call reservations for the released direct strategy."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from evaluation.wp11_online_fixture import fixture_request
from evaluation.wp11_deployment_synthetic import models
import inference.wp11_online as online
from inference.native_deployment import Runtime


class ReleasedBudgetTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        full, light = models(64, "xuzhou")
        self.runtime = Runtime(device="cpu", full=full, light=light)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def stream(self, cap):
        return online.open_stream(self.root, self.runtime, commit="synthetic", fixture="released-contract-test",
                                  threshold=None, min_coverage=.8, heavy_budget=cap,
                                  decision="hash_direct", seed=64, release="synthetic-release")

    def test_required_heavy_after_light_failure_is_explicitly_denied_at_zero(self):
        with self.stream(0) as stream:
            row = stream.consume(0, fixture_request(3, "light-fault"), fault="light")
            self.assertEqual(row["status"], "required_full_budget_blocked")
            self.assertEqual(row["route_reason"], "light_failure")
            self.assertEqual(row["heads"], [])
            self.assertEqual(row["counts"]["light_calls"], 1)
            self.assertEqual(row["counts"]["full_calls"], 0)
            self.assertEqual(row["counts"]["graph_builds"], 0)

    def test_interrupted_full_reservation_counts_against_hard_cap(self):
        request = fixture_request(17, "unknown")
        publish = online._publish

        def interrupted(path, write):
            if path.name.endswith(".result.pt"):
                raise InterruptedError("Uncertain full call after actual execution")
            publish(path, write)

        with self.stream(1) as stream, patch("inference.wp11_online._publish", side_effect=interrupted):
            with self.assertRaises(InterruptedError):
                stream.consume(0, request)
        with self.stream(1) as stream:
            row = stream.consume(0, request, retry_pending=True)
            summary = stream.summary()
            self.assertEqual(row["status"], "required_full_budget_blocked")
            self.assertEqual(row["counts"]["full_calls"], 0)
            self.assertEqual(summary["unconfirmed_extra_upper_bounds"]["full_calls"], 1)
            self.assertEqual(summary["heavy_overage"], 0)

    def test_exhausted_discretionary_choice_can_publish_only_the_light_endpoint(self):
        request = next(fixture_request(i, "known") for i in range(20)
                       if online.hash_prefers_full(64, f"fixture-{i}"))
        with self.stream(1) as stream:
            first = stream.consume(0, request)
            repeat = stream.consume(1, request)
            self.assertEqual(first["route"], "full")
            self.assertEqual(first["counts"]["light_calls"], 0)
            self.assertEqual(repeat["route"], "light")
            self.assertEqual(repeat["counts"]["full_calls"], 0)
            self.assertEqual(stream.summary()["counts"]["full_calls"], 1)

    def test_measurement_is_ephemeral_and_does_not_time_replayed_inference(self):
        request = fixture_request(3, "known")
        with self.stream(0) as stream:
            result = stream.consume(0, request, measure_cost=True)
            self.assertEqual(result["status"], "published")
            self.assertGreater(result["operation_cost"]["synchronized_model_and_graph_ms"], 0)
            self.assertEqual(result["operation_cost"]["graph_ms"], 0)
            replay = stream.consume(0, request, measure_cost=True)
            self.assertTrue(replay["replayed"])
            self.assertNotIn("operation_cost", replay)
        saved = torch.load(self.root / "000000000000.result.pt", weights_only=True)
        self.assertNotIn("operation_cost", saved["record"])
