"""Both radius arms use the guarded original optimizer and strict resume entry."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from research_runtime import code_snapshot
from scripts import run_native_released_points as cli
from tests.native_released_bank_fixture import fixture
from tests.test_native_released_production import release_for
from transfer import native_released_real as real, native_scale_training as training
from transfer import registered_development as dev
from transfer.native_scale_campaign import packet, read
from transfer.xuzhou_multiscale_audit import _exact


class FixedRadiusRegistrationTest(unittest.TestCase):
    def test_original_entry_continuous_split_completed_and_cross_arm_rejection(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            code = code_snapshot()
            pins, intake = fixture(root, code, design=real.FIXED_RADIUS_DESIGN)
            pin = pins["xuzhou"]
            expected = read(pin, root)
            cases = [row for row in expected["draft"]["cases"] if row["model_seed"] == 64]
            self.assertEqual(len(cases), 2)
            final = {}
            for case in cases:
                arm = case["arm"]
                packets = []
                for route, phases in (("full", ("full", "completed")), ("split", ("prefix", "resume", "completed"))):
                    out = root / f"{arm}-{route}"
                    release = release_for(root, pin, case, out, code, route)
                    for phase in phases:
                        cli.main(["--mode", "real-stage", "--runs", str(root), "--out", str(out),
                                  "--expected-commit", code["commit"], "--preflight", pin["path"], pin["sha256"],
                                  "--release", release["path"], release["sha256"], "--case", case["id"],
                                  "--phase", phase], intake=intake)
                    result = read(dev._pin(out / "completed.json"), root)
                    spec = read(result["registration"], root)
                    self.assertEqual(spec["registered_graph_scale"], 16)
                    p = packet(result["checkpoint"], root)
                    self.assertEqual(result["updates"], 0)
                    self.assertEqual(p["cursor"], case["planned_updates"])
                    self.assertEqual(p["selected"]["step"], min(p["validation"], key=lambda r: r["fused_nll"])["step"])
                    packets.append(p)
                self.assertTrue(all(_exact(packets[0][key], packets[1][key])
                                    for key in packets[0] if key != "registration"))
                final[arm] = packets[1]
                if arm == "radius2":
                    with cli.arithmetic(root, None) as execution:
                        guard = real.RealReleasedRun(root, pin, case["id"], release, out, code, intake=intake)
                        run = training.Run(spec, code["commit"], execution=execution, released=guard)
                        with self.assertRaises(ValueError):
                            run.restore(final["radius1"], spec["steps"])


if __name__ == "__main__":
    unittest.main()
