"""Unit tests for M4-S2 1803->2103 fixed-endpoint paired continuation & audit."""
import pytest

from joint_baseline import NAMES
from research.reproduction.m4s2_budget_2103.campaign import (
    START_EPOCHS,
    START_STEP,
    TARGET_EPOCHS,
    TARGET_STEP,
    class_prf_from_confusion,
    paired_decision,
)
from research.reproduction.m4s2_continuation.checkpoint import extension_schedule, make_extension


def _dummy_settings():
    return {
        "protocol": "m4_supervision",
        "epochs": 500,
        "steps_per_epoch": 3,
        "optimizer_steps": 1503,
        "validation_interval": 10,
        "seed": 64,
        "schedule_seed": 64,
        "dataset_order": list(NAMES),
        "config": {"training": {"epochs": 500}},
    }


def test_1803_to_2103_schedule_preserves_exact_prefix_and_cadence():
    old = _dummy_settings()
    s1803 = make_extension(old, START_EPOCHS)
    s2103 = make_extension(old, TARGET_EPOCHS)
    assert s1803["optimizer_steps"] == START_STEP
    assert s2103["optimizer_steps"] == TARGET_STEP
    prefix, tail, val_steps = extension_schedule(s1803, s2103)
    assert len(prefix) == START_STEP
    assert len(tail) == 300
    assert val_steps == list(range(1833, 2104, 30))


def test_class_prf_from_confusion_computes_exact_recall_precision_f1():
    cm = [
        [15, 1, 0],
        [0, 16, 1],
        [0, 0, 10],
    ]
    prf = class_prf_from_confusion(cm)
    assert prf[0]["recall_pct"] == pytest.approx(1500.0 / 16.0)
    assert prf[0]["precision_pct"] == pytest.approx(100.0)
    assert prf[0]["f1_pct"] == pytest.approx(2.0 * 100.0 * (1500.0 / 16.0) / (100.0 + 1500.0 / 16.0))
    assert prf[1]["tp"] == 16 and prf[1]["pred_count"] == 17


def test_paired_decision_1803_to_2103_admits_and_rejects_rare_guard():
    counts = {"paviaU": [50, 20], "xuzhou": [60, 25], "whu-honghu": [100, 11]}

    def make_rows(rare_drop=0.0):
        rows = []
        for seed, gain in ((64, 0.3), (512, 0.2), (2048, 0.4)):
            rows.append(
                {
                    "seed": seed,
                    "step1803": {
                        "paviaU": {"oa": 98.0, "aa": 97.0, "nll": 0.07, "recall": [98.0, 96.0]},
                        "xuzhou": {"oa": 99.0, "aa": 99.0, "nll": 0.04, "recall": [99.0, 99.0]},
                        "whu-honghu": {"oa": 95.5, "aa": 94.0, "nll": 0.18, "recall": [96.0, 83.3]},
                    },
                    "step2103": {
                        "paviaU": {"oa": 98.0 + gain, "aa": 97.1, "nll": 0.065, "recall": [98.2, 96.0]},
                        "xuzhou": {"oa": 99.0, "aa": 99.0, "nll": 0.038, "recall": [99.0, 99.0]},
                        "whu-honghu": {
                            "oa": 95.5 + gain,
                            "aa": 94.3,
                            "nll": 0.14,
                            "recall": [96.5, 83.3 - rare_drop],
                        },
                    },
                }
            )
        return rows

    ok = paired_decision(make_rows(rare_drop=0.0), counts)
    assert ok["admitted"] is True
    assert ok["mean_delta_pp"] > 0

    bad = paired_decision(make_rows(rare_drop=2.5), counts)
    assert bad["admitted"] is False
    assert bad["gates"]["whu-honghu/class-2"] is False
