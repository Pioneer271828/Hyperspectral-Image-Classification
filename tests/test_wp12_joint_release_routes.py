"""Integration of the independent archive and deployment entry points."""
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import ingest_wp12_evidence, run_wp11_execution


class JointReleaseRoutesTest(unittest.TestCase):
    def test_shared_wp12_entry_dispatches_both_routes_in_either_order(self):
        archive = ["--wp07-end-to-end-review", "--accuracy-manifest-sha256", "archive-pin"]
        deployment = ["--wp10-deployment-review", "--manifest-sha256", "deployment-pin"]
        old = ["--wp07-quality-cost-review", "--manifest-sha256", "old-pin"]
        with (patch("evaluation.wp12_wp07_reviewed_archives.main", return_value="archive") as review,
              patch("evaluation.wp12_wp10_deployment.main", return_value="deployment") as deploy,
              patch.object(ingest_wp12_evidence, "wp07_quality_cost_review", return_value="legacy") as legacy):
            for arguments, expected in ((archive, "archive"), (deployment, "deployment"), (old, "legacy"),
                                        (deployment, "deployment"), (archive, "archive")):
                self.assertEqual(ingest_wp12_evidence.main(arguments), expected)
            self.assertEqual(review.call_count, 2)
            self.assertEqual(deploy.call_count, 2)
            review.assert_called_with(archive)
            deploy.assert_called_with(deployment[1:])
            legacy.assert_called_once_with(old)

    def test_explicit_int8_flags_do_not_leak_into_default_deployment(self):
        pin = ["--cuda-int8-pointwise", "/scratch/qualified.json", "a" * 64,
               "--cuda-int8-pointwise-variant", "optimized"]
        base = ["--expected-commit", "b" * 40, "deploy-precision", "--inputs", "/scratch/capsule",
                "--input-sha256", "c" * 64, "--out", "/scratch/output"]
        code = {"commit": "b" * 40, "dirty": False}
        with (patch.object(run_wp11_execution, "code_snapshot", return_value=code),
              patch.object(run_wp11_execution, "training_container_kind", return_value=True),
              patch.object(run_wp11_execution.torch.cuda, "is_available", return_value=False),
              patch.object(run_wp11_execution.torch, "set_num_threads"),
              patch.object(run_wp11_execution, "external_directory", return_value=Path("/scratch/output")),
              patch("inference.wp10_precision_deployment.execute") as execute):
            run_wp11_execution.main([*base, *pin, "--arm", "qat-first", "--gpu", "GPU-test"])
            run_wp11_execution.main(base)
        explicit, default = [item.kwargs for item in execute.call_args_list]
        self.assertEqual((explicit["requested"], explicit["gpu"], explicit["cuda_pointwise_variant"]),
                         ("qat-first", "GPU-test", "optimized"))
        self.assertEqual(explicit["cuda_pointwise_proof"], pin[1:3])
        self.assertEqual((default["requested"], default["gpu"], default["cuda_pointwise_variant"]),
                         (None, None, "reference"))
        self.assertIsNone(default["cuda_pointwise_proof"])
