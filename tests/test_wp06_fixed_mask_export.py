"""Unit tests for WP06 fixed-mask audit export and multi-seed delta aggregation."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.export_wp06_fixed_mask_audit import ARMS, HEADS, NORMS, export_campaign


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())


def _make_group(root: Path, scene: str, seed: int, classes: int, steps: int, imp_drop: int = 0):
    gdir = root / f"{scene}-{seed}"
    results = {}
    for norm in NORMS:
        results[norm] = {}
        for arm in ARMS:
            place = gdir / norm / arm
            c0 = _write_json(place / "compact-0000.json", {"step": 0})
            c1 = _write_json(place / f"compact-{steps:04d}.json", {"step": steps})
            _write_json(place / "completed.json", {"updates": 0, "checkpoint": c1, "cursor": steps})
            base_diag = [4] * classes
            if arm == "important":
                base_diag[0] = max(0, base_diag[0] - imp_drop)
            matrix = [[0] * classes for _ in range(classes)]
            for i in range(classes):
                matrix[i][i] = base_diag[i]
                matrix[i][(i + 1) % classes] = 5 - base_diag[i]
            heads = {}
            for h in HEADS:
                heads[h] = dict(
                    correct=sum(base_diag), n=5 * classes, counts=list(base_diag),
                    confusion=matrix, probabilities="0" * 64, nll=0.5,
                )
            diag_last = {
                h: {
                    "all": dict(support=[5] * classes, correct=list(base_diag), margin=[1.0] * classes),
                    "direct": dict(support=[3] * classes, correct=[min(3, x) for x in base_diag], margin=[0.5] * classes),
                }
                for h in HEADS
            }
            results[norm][arm] = dict(
                endpoints=dict(selected=dict(step=steps, heads=heads), last=dict(step=steps, heads=heads)),
                diagnostic_last=diag_last,
                updates=steps, reentry=0, a2_trace_sha256="a" * 64,
                checkpoint_bytes=100,
                storage_breakdown=dict(index_bytes=40, object_bytes=60, unique_objects=2),
                lineage=[c0, c1],
            )
    _write_json(gdir / "independent.json", dict(
        schema="wp06_released_fixed_a2_compact_proposal_v2",
        group=f"{scene}/{seed}", producer="f" * 40, engineering=False, query=False,
        journal_format="wp08_compact_checkpoint_v1", edge_budget=4, edge_disjoint=True,
        results=results, audit_wall_seconds=1.25,
    ))
    return gdir


class WP06FixedMaskExportTests(unittest.TestCase):
    def test_export_campaign_aggregates_scenes_and_consistent_loss(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dirs = [
                _make_group(tmp_path, "xuzhou", 64, 9, 155, imp_drop=2),
                _make_group(tmp_path, "xuzhou", 512, 9, 155, imp_drop=2),
                _make_group(tmp_path, "whu-honghu", 64, 22, 330, imp_drop=0),
            ]
            out = tmp_path / "exported"
            summary = export_campaign(dirs, out, expected_producer="f" * 40)
            self.assertEqual(summary["total_updates"], (155 * 2 + 330) * 10)
            self.assertEqual(summary["total_reentry_updates"], 0)
            self.assertTrue((out / "wp06_scene_summary.csv").is_file())
            self.assertTrue((out / "wp06_paired_deltas.csv").is_file())

            xz = [r for r in summary["scene_summary"]
                  if r["scene"] == "xuzhou" and r["normalization"] == "retained"
                  and r["mode"] == "last" and r["head"] == "fused"][0]
            self.assertTrue(xz["consistent_extra_loss_vs_controls"])
            self.assertLess(xz["delta_imp_minus_full_pp"], 0.0)

            hh = [r for r in summary["scene_summary"]
                  if r["scene"] == "whu-honghu" and r["normalization"] == "retained"
                  and r["mode"] == "last" and r["head"] == "fused"][0]
            self.assertFalse(hh["consistent_extra_loss_vs_controls"])
            self.assertAlmostEqual(hh["delta_imp_minus_full_pp"], 0.0)

    def test_export_campaign_rejects_tampered_lineage(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gdir = _make_group(tmp_path, "xuzhou", 64, 9, 155)
            (gdir / "retained" / "full" / "compact-0000.json").write_text('{"tampered": true}\n')
            with self.assertRaisesRegex(ValueError, "Lineage file changed"):
                export_campaign([gdir], tmp_path / "out")


if __name__ == "__main__":
    unittest.main()
