"""Unit tests for Paper 1 Q1 tail cosine annealing, SWA averaging, lock logic, and test metrics."""
import pytest
import torch

from research.reproduction.paper1_q1_final.final_test_eval import full_metrics_from_probs
from research.reproduction.paper1_q1_final.spatial_benchmark import macro_f1_from_confusion
from research.reproduction.paper1_q1_final.tail_anneal import (
    average_raw_state_dicts,
    cosine_lr,
    select_validation_winner,
)


def test_cosine_lr_bounds_and_midpoint():
    assert cosine_lr(5e-5, 0, 150, 0.1) == pytest.approx(5e-5)
    assert cosine_lr(5e-5, 150, 150, 0.1) == pytest.approx(5e-6)
    assert cosine_lr(5e-5, 75, 150, 0.1) == pytest.approx(2.75e-5)


def test_average_raw_state_dicts_averages_floats_and_keeps_last_int():
    sd1 = {"w": torch.tensor([1.0, 3.0]), "n": torch.tensor(10)}
    sd2 = {"w": torch.tensor([3.0, 5.0]), "n": torch.tensor(20)}
    sd3 = {"w": torch.tensor([5.0, 7.0]), "n": torch.tensor(30)}
    avg = average_raw_state_dicts([sd1, sd2, sd3])
    assert torch.allclose(avg["w"], torch.tensor([3.0, 5.0]))
    assert int(avg["n"].item()) == 30


def test_select_validation_winner_respects_gates_and_breaks_ties():
    cands = [
        {"arm": "step2253_cosine", "admitted": True, "val_macro_oa": 97.90, "val_loss_mean": 0.080, "delta_vs_2103_pp": 0.12},
        {"arm": "step2253_swa", "admitted": True, "val_macro_oa": 97.95, "val_loss_mean": 0.079, "delta_vs_2103_pp": 0.17},
    ]
    win = select_validation_winner(97.78, cands)
    assert win["locked_arm"] == "step2253_swa"

    none_admitted = [dict(c, admitted=False) for c in cands]
    fallback = select_validation_winner(97.78, none_admitted)
    assert fallback["locked_arm"] == "step2103"


def test_full_metrics_and_macro_f1():
    probs = torch.tensor(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.6, 0.4],
        ]
    )
    truth = torch.tensor([0, 0, 1, 1])
    m = full_metrics_from_probs(probs, truth, 2)
    assert m["oa"] == pytest.approx(75.0)
    assert m["aa"] == pytest.approx(75.0)
    assert m["kappa"] == pytest.approx(50.0)
    assert m["macro_f1"] == pytest.approx(macro_f1_from_confusion([[2, 0], [1, 1]]))
