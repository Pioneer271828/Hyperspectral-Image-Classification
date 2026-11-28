"""CPU-only contracts and opt-in fixed-source terminal pruning checks."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from scripts.audit_wp10_fusion_dependency import DROP, fixture, residual_normalization_negative, terminal_numeric
from transfer.oss_a_fusion_dependency import compact_terminal_for_audit, pinned_depgraph, raw_trace


SOURCE = os.environ.get("WP10_FIXED_TORCH_PRUNING")


class FusionContractTests(TestCase):
    def test_duplicate_out_of_range_and_full_width_refused_before_external_library(self):
        model, _, q, a = fixture("batch_norm")
        for bad in ([2, 2], [64], list(range(64)), []):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Unique terminal channels"):
                compact_terminal_for_audit(model, q, a, (5, 6), bad, depgraph=None)

    def test_tied_head_parameter_sites_rejected_without_breaking_alias(self):
        model, _, q, a = fixture("domain_bn_residual")
        shared = model.heads["probe3"].weight
        model.cnn_heads["probe3"].weight = shared
        with self.assertRaisesRegex(ValueError, "tensor aliases"):
            compact_terminal_for_audit(model, q, a, (5, 6), DROP, depgraph=None)
        self.assertIs(model.cnn_heads["probe3"].weight, shared)

    def test_distinct_parameters_with_aliased_storage_are_refused(self):
        import torch
        model, _, q, a = fixture("batch_norm")
        shared = model.heads["probe3"].weight
        alias = torch.nn.Parameter(shared.detach())
        self.assertIsNot(alias, shared)
        model.cnn_heads["probe3"].weight = alias
        with self.assertRaisesRegex(ValueError, "tensor aliases"):
            compact_terminal_for_audit(model, q, a, (5, 6), DROP, depgraph=None)
        self.assertIs(model.cnn_heads["probe3"].weight, alias)

    def test_nonstock_normalizer_configuration_refused(self):
        model, _, q, a = fixture("batch_norm")
        model.backbone.CNN_Branch[1].norm.norm.eps = .02
        with self.assertRaisesRegex(ValueError, "Non-stock normalization"):
            compact_terminal_for_audit(model, q, a, (5, 6), DROP, depgraph=None)

    def test_missing_author_source_refused(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                pinned_depgraph(Path(root)/"absent")

    def test_width_compatible_cross_channel_normalization_is_numerically_incompatible(self):
        result = residual_normalization_negative()
        self.assertFalse(result["compatible"])
        self.assertGreater(result["output_gap"], .01)
        self.assertGreater(result["gradient_gap"], .01)


@skipUnless(SOURCE, "Requires the exact optional Torch-Pruning source")
class FixedAuthorOracleTests(TestCase):
    def test_numeric_through_full_model_all_normalizers(self):
        upstream = pinned_depgraph(SOURCE)
        for case in ("batch_norm", "domain_bn_residual", "group_norm_residual"):
            with self.subTest(case=case):
                result = terminal_numeric(case, upstream, "cpu")
                self.assertEqual(result["exactly_mapped_named_tensors"], 14)
                self.assertEqual(result["out_channels"], 61)
                self.assertEqual(result["graph_readout_shape"], [128, 61])
                self.assertEqual(result["shared_parameter_domains"], 3)
                self.assertEqual(result["decision_changes"], 0)
                self.assertTrue(result["exact_in_memory_reload"])
                self.assertFalse(result["candidate_accepted"])

    def test_whole_stock_trace_exceeds_group_and_misses_residual_dependencies(self):
        upstream = pinned_depgraph(SOURCE)
        model, inputs, q, a = fixture("domain_bn_residual")
        late = raw_trace(model, inputs[0], q, a, DROP, stage=1, depgraph=upstream)
        self.assertIn("backbone.CNN_denoise.1.conv", late["extra_targets"])
        middle = raw_trace(model, inputs[0], q, a, DROP, stage=0, depgraph=upstream)
        self.assertIn("backbone.HGNN_Branch.hgc1.weight", middle["missing_known_targets"])
        self.assertFalse(late["applied"])
        self.assertFalse(middle["applied"])
