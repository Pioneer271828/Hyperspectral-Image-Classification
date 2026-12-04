"""Regression tests for the exact request-level protection bounds."""

import numpy as np

from evaluation.wp11_endpoint_oracle import endpoint_frontiers, independent_exact, within_budget


def test_model_specific_protection_can_use_incompatible_heavy_requests():
    light = np.array([[0, 1], [0, 1]])
    delta = np.array([[[1, 0], [0, 0]], [[0, 0], [1, 0]], [[0, 0], [0, 0]]])
    full = light + delta.sum(axis=0)
    common, individual = endpoint_frontiers(light, full, delta)
    assert common[1]["protected_assignments"] == 0
    assert [r[1]["protected_assignments"] for r in individual] == [1, 1]
    assert within_budget(common, 1)["minimum_heavy_for_protection"] == 2
    assert within_budget(common, 1)["max_correct"] == 3
    assert (common[1], [r[1] for r in individual]) == independent_exact(light, full, delta, 1)


def test_budget_is_an_upper_bound_and_filling_it_can_undo_a_correct_light_decision():
    light = np.array([[1, 1]])
    delta = np.array([[[-1, 0]], [[0, 1]]])
    full = light + delta.sum(axis=0)
    common, individual = endpoint_frontiers(light, full, delta)
    assert common[0]["max_correct"] == 2
    assert common[1]["max_protected_correct"] == 3
    assert common[2]["max_protected_correct"] == 2
    assert within_budget(common, 2)["max_protected_correct"] == 3
    assert (common[0], [r[0] for r in individual]) == independent_exact(light, full, delta, 0)
