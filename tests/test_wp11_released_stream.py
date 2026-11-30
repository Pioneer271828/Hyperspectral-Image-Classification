"""Physical-call reservations for the released direct strategy."""

from dataclasses import replace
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

    def support_stream(self, cap):
        return online.open_stream(self.root, self.runtime, commit="synthetic", fixture="released-contract-test",
                                  threshold=None, min_coverage=.8, heavy_budget=cap,
                                  decision=online.SPECTRAL_SUPPORT_DIRECT, release="synthetic-release")

    def test_spectral_support_uses_in_span_interval_loss(self):
        nominal = torch.arange(400, 409, dtype=torch.float32)
        request = fixture_request(0, "known")
        for waves, retained, span, prefers in (
                (nominal, 8, 8, False),
                (nominal[2:5], 2, 2, False),
                (nominal[::2], 4, 8, True),
                (nominal[::4], 2, 8, True),
                (nominal[:1], 0, 0, True)):
            decision = online.spectral_support(replace(request, waves=waves), nominal)
            self.assertEqual((decision["retained_intervals"], decision["nominal_intervals"], decision["prefer_full"]),
                             (retained, span, prefers))
        unknown = online.spectral_support(replace(request, known=False, waves=None), None)
        self.assertEqual(unknown["reason"], "unknown_support")
        with self.assertRaisesRegex(ValueError, "do not belong"):
            online.spectral_support(replace(request, waves=torch.tensor([400.5, 404.])), nominal)

    def test_support_hard_cap_and_replay_keep_physical_cost_separate(self):
        request = fixture_request(3, "known")
        waves = request.waves
        nominal = torch.cat((torch.stack((waves[:-1], (waves[:-1]+waves[1:]) / 2), dim=1).flatten(), waves[-1:]))
        with self.support_stream(1) as stream:
            first = stream.consume(0, request, nominal_waves=nominal, measure_cost=True)
            self.assertEqual((first["route"], first["counts"]["light_calls"]), ("full", 0))
            self.assertEqual(first["counts"]["graph_builds"], 1)
            self.assertTrue(first["input_support"]["prefer_full"])
            self.assertGreater(first["selector_ms"], 0)
        with self.support_stream(1) as stream:
            replay = stream.consume(0, request, measure_cost=True)
            self.assertTrue(replay["replayed"])
            self.assertNotIn("selector_ms", replay)
            second = stream.consume(1, request, nominal_waves=nominal)
            self.assertEqual((second["route"], second["counts"]["graph_builds"]), ("light", 0))
            self.assertTrue(second["input_support"]["prefer_full"])
            self.assertFalse(second["full_allowed_before_attempt"])

    def test_support_unknown_metadata_cannot_bypass_interrupted_reservation(self):
        request = fixture_request(17, "unknown")
        publish = online._publish

        def interrupted(path, write):
            if path.name.endswith(".result.pt"):
                raise InterruptedError("Uncertain full call after actual execution")
            publish(path, write)

        with self.support_stream(1) as stream, patch("inference.wp11_online._publish", side_effect=interrupted):
            with self.assertRaises(InterruptedError):
                stream.consume(0, request)
        with self.support_stream(1) as stream:
            row = stream.consume(0, request, retry_pending=True)
            self.assertEqual(row["input_support"]["reason"], "unknown_support")
            self.assertEqual(row["status"], "required_full_budget_blocked")
            self.assertEqual(row["counts"]["graph_builds"], 0)
            self.assertEqual(stream.summary()["unconfirmed_extra_upper_bounds"]["full_calls"], 1)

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
