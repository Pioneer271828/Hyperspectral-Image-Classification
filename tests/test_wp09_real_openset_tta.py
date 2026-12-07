"""Unit and integration tests for WP09 real open-set holdout and TTA evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from evaluate_tta import HEADS, MODES, run_online
from evaluation.wp09_real_openset import (
    aggregate_openset_rows,
    build_openset_tile_split,
    evaluate_openset_checkpoint,
    fit_openset_statistics,
    train_openset_source,
    verify_openset_split,
)
from evaluation.wp09_real_tta_stream import (
    SHARED_CLASS_IDS,
    TASK_NAME,
    aggregate_tta_rows,
    build_tta_scene_split,
    evaluate_tta_checkpoint,
    fit_tta_statistics,
    make_tta_frame,
    remap_shared_labels,
    run_tta_stream_with_anchors,
    train_tta_source,
)
from loadData.spatial_tiles import tile_slice
from model.VCASAHGCN import MultiDatasetVCASAHGCN
from scripts.run_wp09_real_eval import _compute_order_sensitivity


def _make_synthetic_openset_cube(shape=(64, 64), bands=8, seed=11):
    """Create a 4-class + background-0 cube where class 4 is held out as unknown."""
    rng = np.random.default_rng(seed)
    h, w = shape
    gt = np.zeros((h, w), dtype=np.int64)
    # 4 tiles of size 16x16 across a 64x64 grid (16 tiles total); put classes 1,2,3 everywhere,
    # and confine unknown class 4 to tile row=3, col=3 (bottom-right) so pure-known tiles exist.
    for ty in range(0, h, 16):
        for tx in range(0, w, 16):
            if ty >= 48 and tx >= 48:
                gt[ty + 2 : ty + 14, tx + 2 : tx + 14] = 4
                gt[ty + 2 : ty + 6, tx + 2 : tx + 6] = 1
            else:
                gt[ty + 2 : ty + 6, tx + 2 : tx + 14] = 1
                gt[ty + 6 : ty + 10, tx + 2 : tx + 14] = 2
                gt[ty + 10 : ty + 13, tx + 2 : tx + 14] = 3
                # Leave bottom row [ty+13:ty+14] as 0 unlabeled background.
    cube = rng.normal(0.0, 0.05, (h, w, bands)).astype(np.float32) + 1.0
    signatures = {1: 0.2, 2: 1.5, 3: 3.0, 4: 8.5, 0: 0.9}
    for cls_id, mean_val in signatures.items():
        mask = gt == cls_id
        cube[mask] += np.float32(mean_val)
    wave = np.linspace(450.0, 900.0, bands, dtype=np.float32)
    return cube, gt, wave


def _make_synthetic_tta_scenes(seed=17):
    """Build three mini scenes mapped into shared taxonomy 1..4 with 0 background."""
    rng = np.random.default_rng(seed)
    packs = {}
    for idx, (ds, raw_map, bands) in enumerate(
        (
            ("paviaU", {4: 1, 6: 2, 1: 3, 2: 4}, 6),
            ("xuzhou", {6: 1, 1: 2, 4: 3, 5: 4}, 10),
            ("whu-honghu", {22: 1, 3: 2, 1: 3, 4: 4}, 8),
        )
    ):
        h, w = 48, 48
        raw_gt = np.zeros((h, w), dtype=np.int64)
        inv = {v: k for k, v in raw_map.items()}
        for ty in range(0, h, 16):
            for tx in range(0, w, 16):
                raw_gt[ty + 2 : ty + 5, tx + 2 : tx + 14] = inv[1]
                raw_gt[ty + 5 : ty + 8, tx + 2 : tx + 14] = inv[2]
                raw_gt[ty + 8 : ty + 11, tx + 2 : tx + 14] = inv[3]
                raw_gt[ty + 11 : ty + 14, tx + 2 : tx + 14] = inv[4]
        cube = rng.normal(0.0, 0.05, (h, w, bands)).astype(np.float32) + np.float32(1.0 + 0.3 * idx)
        shared = remap_shared_labels(raw_gt, ds)
        for cid, shift in ((1, 0.2), (2, 1.0), (3, 2.2), (4, 3.6)):
            cube[shared == cid] += np.float32(shift)
        wave = np.linspace(450.0, 900.0 + 200.0 * idx, bands, dtype=np.float32)
        split = build_tta_scene_split(ds, shared, tile_size=16, gap=2, split_seed=2026, max_stream_tiles=4)
        stats = fit_tta_statistics(cube, split)
        packs[ds] = {
            "cube": cube,
            "raw_labels": raw_gt,
            "shared_labels": shared,
            "wave": wave,
            "split": split,
            "stats": stats,
        }
    return packs


class WP09RealOpenSetTests(unittest.TestCase):
    def test_unknown_quarantine_and_zero_background_isolation(self):
        cube, gt, wave = _make_synthetic_openset_cube()
        split = build_openset_tile_split("paviaU", gt, [4], tile_size=16, gap=2, split_seed=2026)
        audit = verify_openset_split(gt, split)
        self.assertEqual(audit["unknown_classes"], [4])
        self.assertEqual(audit["counts"]["train"][4], 0)
        self.assertEqual(audit["counts"]["cal"][4], 0)
        self.assertGreater(audit["counts"]["eval"][4], 0)
        self.assertGreater(audit["eval_unlabeled_zero"], 0)

        stats_clean = fit_openset_statistics(cube, split)
        # Poison unknown pixels in eval tiles with extreme radiometric values.
        poisoned_cube = cube.copy()
        poisoned_cube[gt == 4] = 9999.0
        stats_poisoned = fit_openset_statistics(poisoned_cube, split)
        self.assertEqual(stats_clean["statistics_hash"], stats_poisoned["statistics_hash"])

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_a, rec_a = train_openset_source(
                cube,
                gt,
                wave,
                split,
                stats_clean,
                seed=64,
                device="cpu",
                out_dir=root / "clean",
                epochs=4,
                steps_per_epoch=2,
                val_interval=2,
            )
            ckpt_b, rec_b = train_openset_source(
                poisoned_cube,
                gt,
                wave,
                split,
                stats_poisoned,
                seed=64,
                device="cpu",
                out_dir=root / "poisoned",
                epochs=4,
                steps_per_epoch=2,
                val_interval=2,
            )
            state_a = torch.load(ckpt_a, map_location="cpu", weights_only=False)
            state_b = torch.load(ckpt_b, map_location="cpu", weights_only=False)
            self.assertEqual(set(state_a.keys()), set(state_b.keys()))
            for key in state_a:
                self.assertTrue(
                    torch.allclose(state_a[key].float(), state_b[key].float(), atol=1e-6, rtol=1e-5),
                    f"Weight mismatch on {key} exceeds OpenMP FP32 ULP tolerance",
                )
            self.assertEqual(rec_a["selected_step"], rec_b["selected_step"])
            self.assertAlmostEqual(rec_a["best_cal_oa"], rec_b["best_cal_oa"], places=6)

            eval_out = evaluate_openset_checkpoint(
                ckpt_a, cube, gt, wave, split, stats_clean, device="cpu", known_coverage=0.95
            )
            self.assertEqual(len(eval_out["rows"]), 9)
            for row in eval_out["rows"]:
                self.assertEqual(row["unlabeled_zero_excluded"], audit["eval_unlabeled_zero"])
                self.assertGreater(row["closed_oa_pct"], 0.0)
                self.assertTrue(np.isfinite(row["hos_pct"]))
                self.assertTrue(np.isfinite(row["auroc_pct"]))
                self.assertTrue(np.isfinite(row["fpr95_pct"]))

            # Verify 0 (unlabeled background) can never be declared as an unknown class.
            with self.assertRaisesRegex(ValueError, "nonempty positive foreground"):
                build_openset_tile_split("paviaU", gt, [0], tile_size=16, gap=2, split_seed=2026)

            summary = aggregate_openset_rows([{"seed": 64, **r} for r in eval_out["rows"]])
            self.assertEqual(len(summary), 9)


class WP09RealTTAStreamTests(unittest.TestCase):
    def test_tta_matches_run_online_and_measures_order_and_forgetting(self):
        packs = _make_synthetic_tta_scenes()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_path, receipt = train_tta_source(
                packs,
                seed=64,
                device="cpu",
                out_dir=root / "source",
                epochs=4,
                steps_per_epoch=2,
                val_interval=2,
                scale=50,
            )
            self.assertEqual(receipt["test_tiles_accessed"], 0)

            from model.checkpoint_io import load_model_checkpoint

            source = load_model_checkpoint(ckpt_path, "cpu").eval()
            stream = []
            anchors = {}
            for ds in ("paviaU", "xuzhou", "whu-honghu"):
                pack = packs[ds]
                split = pack["split"]
                tiles = split.plan["tiles"]
                anchors[ds] = [
                    (
                        f"{ds}_{tid}",
                        make_tta_frame(pack["cube"], pack["wave"], split, pack["stats"], tid),
                        np.asarray(pack["shared_labels"][tile_slice(tiles[tid])], dtype=np.int64).ravel(),
                    )
                    for tid in split.test_tile_ids
                ]
                for tid in split.stream_tile_ids:
                    frame = make_tta_frame(pack["cube"], pack["wave"], split, pack["stats"], tid)
                    truth = np.asarray(pack["shared_labels"][tile_slice(tiles[tid])], dtype=np.int64).ravel()
                    stream.append((ds, f"{ds}_{tid}", frame, truth))

            # Verify bitwise equivalence with evaluate_tta.run_online pre-update predictions.
            frozen_preds = None
            for mode in MODES:
                for reset in ("episodic", "continual"):
                    online_preds = []
                    run_online(
                        source,
                        [(sc, fid, fr) for sc, fid, fr, _ in stream],
                        task=TASK_NAME,
                        mode=mode,
                        reset=reset,
                        scale=50,
                        lr=0.05,
                        rank=4,
                        seed=64,
                        on_prediction=lambda sc, fid, probs, buf=online_preds: buf.append(probs) or len(buf),
                    )
                    anchor_preds = []
                    res = run_tta_stream_with_anchors(
                        source,
                        stream,
                        anchors,
                        task=TASK_NAME,
                        mode=mode,
                        reset=reset,
                        scale=50,
                        lr=0.05,
                        rank=4,
                        seed=64,
                        on_prediction=lambda sc, fid, probs, buf=anchor_preds: buf.append(probs),
                    )
                    self.assertEqual(len(online_preds), len(anchor_preds))
                    for p_on, p_anc in zip(online_preds, anchor_preds, strict=True):
                        for h_on, h_anc in zip(p_on, p_anc, strict=True):
                            np.testing.assert_array_equal(h_on, h_anc)
                    self.assertFalse(res["target_labels_accessed_during_adapt"])
                    self.assertTrue(res["source_weights_unchanged"])
                    if mode == "frozen":
                        if reset == "continual":
                            frozen_preds = anchor_preds
                        self.assertEqual(res["optimizer_updates"], 0)
                        self.assertEqual(res["statistics_updates"], 0)
                        self.assertEqual(res["anchors"]["fused"]["initial"], res["anchors"]["fused"]["final"])
                    elif reset == "continual":
                        if mode == "statistics":
                            self.assertEqual(res["statistics_updates"], len(stream))
                        else:
                            self.assertEqual(res["optimizer_updates"], len(stream))
                        self.assertFalse(np.array_equal(anchor_preds[-1][0], frozen_preds[-1][0]))

            # Verify target label injection into observation frame is rejected before adaptation.
            bad_stream = list(stream)
            sc0, fid0, fr0, y0 = bad_stream[0]
            bad_stream[0] = (sc0, fid0, {**fr0, "labels": y0}, y0)
            with self.assertRaisesRegex(ValueError, "label-free observation arrays"):
                run_tta_stream_with_anchors(
                    source, bad_stream, anchors, task=TASK_NAME, mode="affine", reset="continual"
                )

            # Verify full evaluation across all 4 arms x 2 resets x 2 orders.
            full_rows = []
            for seed in (64, 512):
                # Reuse trained model for seed 512 test coverage of aggregation/order deltas.
                full_rows.extend(
                    evaluate_tta_checkpoint(
                        ckpt_path,
                        packs,
                        seed=seed,
                        device="cpu",
                        lr=0.05,
                        rank=4,
                        scale=50,
                    )
                )

            frozen_rows = [r for r in full_rows if r["arm"] == "frozen"]
            for row in frozen_rows:
                self.assertEqual(row["delta_oa_vs_frozen_pp"], 0.0)
                self.assertEqual(row["worst_per_class_drop_online_pp"], 0.0)
                self.assertEqual(row["anchor_mean_forgetting_pp"], 0.0)
                self.assertEqual(row["anchor_worst_per_class_drop_pp"], 0.0)

            summary = aggregate_tta_rows(full_rows)
            order_sens = _compute_order_sensitivity(full_rows)
            self.assertEqual(len(summary), 3 * 2 * 2 * 4)
            self.assertEqual(len(order_sens), 3 * 2 * 4)
            frozen_sens = [r for r in order_sens if r["arm"] == "frozen"]
            for row in frozen_sens:
                self.assertEqual(row["abs_oa_fwd_vs_rev_pp_mean"], 0.0)
                self.assertEqual(row["abs_final_anchor_fwd_vs_rev_pp_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
