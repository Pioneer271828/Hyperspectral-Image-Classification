import numpy as np
import pytest

from scripts.review_wp05_xuzhou_readout import coverage, decisions, score_cell


def test_margin_uses_the_actual_best_nontruth_class():
    scores = np.zeros((2, 9))
    scores[0, [4, 5]] = [0.6, 0.3]
    scores[1, [2, 5]] = [0.7, 0.1]
    predicted, competitor, margin = decisions(scores, np.array([5, 6]))
    assert predicted.tolist() == [5, 3]
    assert competitor.tolist() == [6, 3]
    assert np.allclose(margin, [0.3, -0.6])
    with pytest.raises(ValueError, match="label axis"):
        decisions(scores, np.array([5, 0]))


def test_cross_view_width_and_duplicate_support_rejected():
    y = np.arange(1, 10)
    with pytest.raises(ValueError, match="feature width"):
        score_cell(np.zeros((9, 64)), {"target": np.zeros((3, 63))}, y)
    with pytest.raises(ValueError, match="Repeated or foreign"):
        coverage({"all": tuple(range(9)), "bad": (0, 0)}, {}, y, np.zeros(9))


def test_identical_views_produce_identical_scores_from_the_same_fit():
    rng = np.random.default_rng(713)
    train, held = rng.normal(size=(9, 64)), rng.normal(size=(3, 64))
    scores, _, _ = score_cell(train, {"C": held, "D": held.copy()}, np.arange(1, 10))
    assert np.array_equal(scores["C"], scores["D"])
