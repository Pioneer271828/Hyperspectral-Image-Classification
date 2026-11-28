import pytest

from scripts.review_wp05_support_band import counts, matched_ridge


def test_class_counts_keep_integer_denominators():
    assert counts({"n": 5, "correct": 4}, {"n": 5, "correct": 1}) == {
        "n": 5, "before": 4, "after": 1, "delta": -3,
    }
    for invalid in ({"n": 4, "correct": 1}, {"n": 5, "correct": 6}, {"n": 5, "correct": 1.0}):
        with pytest.raises(ValueError, match="denominator"):
            counts({"n": 5, "correct": 4}, invalid)


def test_identical_honghu_k5_draws_are_counted_once():
    def frame(correct):
        return {head: {"focus": {str(c): {"n": 5, "correct": correct} for c in (15, 21)}}
                for head in ("cnn", "graph", "fused")}

    source = {"frozen": {"scene": "whu-honghu", "state": "frozen", "stage": 24, "protocol": {"width": 64},
                         "results": {
                             "point_order": "a" * 64, "draws": {"k5-d11": "all", "k5-d23": "all"},
                             "selections": {"all": {"support_sha256": "same"}},
                             "views": {"matched_dispersed": {"matched": {"all": frame(3)}},
                                       "central_gap": {"matched": {"all": frame(2)}}},
                         }}}
    out = matched_ridge(source)["whu-honghu"]
    assert out["unique_support_sets"] == {"k5": 1}
    assert len(out["rows"]) == 6
    assert all(row["n"] == 5 and row["delta"] == -1 for row in out["rows"])
