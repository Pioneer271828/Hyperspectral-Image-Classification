"""Exercise the direct path, honest fallback and request-local decisions."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import torch

from evaluation.wp11_deployment_synthetic import models
from inference.native_deployment import Request, Runtime, output_hash
from inference.wp11_call_budget import matched_plan, workload


class DirectBudgetTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        full, light = models(64, "xuzhou")
        self.runtime = Runtime(device="cpu", full=full, light=light)
        waves = torch.linspace(450, 750, 12)
        self.requests = [
            Request(f"request-{i}", "xuzhou", "synthetic", "parent", "full",
                    torch.full((6, 7, 14), i / 10), waves, None, None, 9, 1., True)
            for i in range(4)
        ]

    def test_direct_skips_the_light_forward_for_each_preassigned_full_request(self):
        requests = self.requests
        chosen = {requests[1].key, requests[2].key}
        light = self.runtime._light
        seen = []

        def invoke(request, stats):
            seen.append(request.key)
            return light(request, stats)

        with patch.object(self.runtime, "_light", side_effect=invoke), patch(
                "inference.native_deployment.gate_score", side_effect=AssertionError("direct gate")):
            actual = self.runtime.run(requests, "direct", direct_light=chosen)
        self.assertEqual(set(seen), chosen)
        self.assertEqual(actual["counts"]["light_calls"], 2)
        self.assertEqual(actual["counts"]["full_calls"], 2)
        self.assertEqual(actual["counts"]["graph_builds"], 2)
        old_probe = self.runtime.run(requests, "random", random_fast=chosen)
        self.assertEqual(old_probe["counts"]["light_calls"], 4)
        self.assertEqual(output_hash(old_probe), output_hash(actual))

    def test_fallback_spends_an_extra_full_forward_and_returns_all_heavy_heads(self):
        first, second = self.requests[:2]
        fixed = self.runtime.run([first], "full")
        with patch.object(self.runtime.light.heads["xuzhou"], "forward",
                          side_effect=lambda x: torch.full((len(x), 9), float("nan"))):
            failed = self.runtime.run([first, second], "direct", direct_light=[first.key])
        self.assertEqual((failed["counts"]["light_calls"], failed["counts"]["full_calls"]), (1, 2))
        self.assertEqual(failed["counts"]["light_failures"], 1)
        self.assertEqual(failed["counts"]["graph_builds"], 2)
        self.assertEqual(failed["routes"][0]["reason"], "light_failure")
        for actual, expected in zip(failed["predictions"][0], fixed["predictions"][0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_plan_uses_only_request_ids_and_cohort_counts(self):
        quota = {workload(self.requests[0]): 2}
        original = matched_plan(self.requests, quota, 64)
        altered = [replace(r, x=torch.flip(r.x, dims=[0]) + 3) for r in self.requests]
        self.assertEqual(matched_plan(altered[::-1], quota, 64), original)
        self.assertEqual(len(original), 2)
        with self.assertRaisesRegex(ValueError, "belong"):
            self.runtime.run(self.requests, "direct", direct_light={"foreign"})
        mandatory = replace(self.requests[0], known=False)
        result = self.runtime.run([mandatory], "direct", direct_light=[mandatory.key])
        self.assertEqual(result["counts"]["coverage_fallbacks"], 1)
        self.assertEqual(result["counts"]["light_calls"], 0)
        self.assertEqual(result["counts"]["full_calls"], 1)

    def test_current_decision_precedes_any_future_light_forward(self):
        first, second = self.requests[:2]
        events = []
        original_light, original_full = self.runtime._light, self.runtime._full

        def run_light(request, stats):
            events.append(("light", request.key))
            return original_light(request, stats)

        def run_full(request, stats, timer):
            events.append(("full", request.key))
            return original_full(request, stats, timer)

        with patch.object(self.runtime, "_light", side_effect=run_light), patch.object(
                self.runtime, "_full", side_effect=run_full), patch(
                "inference.native_deployment.gate_score", side_effect=[.25, .8]):
            both = self.runtime.run([first, second], "adaptive", threshold=.5)
        self.assertEqual(events[:3], [("light", first.key), ("full", first.key), ("light", second.key)])
        with patch("inference.native_deployment.gate_score", return_value=.25):
            prefix = self.runtime.run([first], "adaptive", threshold=.5)
        tensor_pairs = zip(both["predictions"][0], prefix["predictions"][0], strict=True)
        for actual, expected in tensor_pairs:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(both["routes"][0], prefix["routes"][0])

    def test_cached_graph_reuse_is_explicit_and_never_used_for_light(self):
        cached = Runtime(device="cpu", full=self.runtime.full, light=self.runtime.light,
                         graph_policy="reuse_frozen")
        chosen = {self.requests[0].key}
        first = cached.run(self.requests[:2], "direct", direct_light=chosen)
        repeat = cached.run(self.requests[:2], "direct", direct_light=chosen)
        self.assertEqual((first["counts"]["graph_builds"], first["counts"]["graph_reuses"]), (1, 0))
        self.assertEqual((repeat["counts"]["graph_builds"], repeat["counts"]["graph_reuses"]), (0, 1))
        self.assertEqual(output_hash(first), output_hash(repeat))
