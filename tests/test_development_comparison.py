"""Check custody, geometry and metric eligibility independently."""
import pytest

from evaluation.development_comparison import allocator, paired_kind, score_prediction_pairs, verify_roster


def block(role, parent, box, parent_box, point):
    return dict(role=role, parent_tile=parent, box=box, parent_box=parent_box,
                samples=[(point, 1)], blocked=None)


def test_shared_parent_and_parent_buffer_are_different_obstructions():
    train = block("devtrain", 2, (0,4,0,4), (0,10,0,10), 1)
    valid = block("devval", 2, (6,10,6,10), (0,10,0,10), 2)
    rows = dict(devtrain=[train], devval=[valid])
    verify_roster(rows, 1)
    assert allocator(rows, (1,), 1, 1, "subblock", 2, 1)["status"] == "feasible"
    assert allocator(rows, (1,), 1, 1, "parent", 2, 1)["status"] == "infeasible"
    valid["parent_tile"] = 3
    assert allocator(rows, (1,), 1, 1, "parent", 2, 1)["status"] == "feasible"
    assert allocator(rows, (1,), 1, 1, "parent_buffer", 2, 1)["status"] == "infeasible"
    result = allocator(rows, (1,), 2, 1, "parent_buffer", 2, 1)
    assert result["status"] == "candidate_shortage" and result["shortage"][0]["category"] == 1
    with pytest.raises(ValueError, match="released role"):
        verify_roster(dict(devtrain=[valid], devval=[train]), 1)


def test_shared_validation_and_missing_small_class():
    assert not paired_kind({1}, {2}, {3}, {3}, same_layout=True)["independent_space"]
    with pytest.raises(ValueError, match="overlap"):
        paired_kind({1}, {3}, {3}, {4}, same_layout=True)
    records = {"a": {"p": (1,1), "q": (2,1)}, "b": {"p": (1,2), "q": (2,2)}}
    scored = score_prediction_pairs(records, 2, expected_counts=[1,1])
    assert scored["a"]["classes"][1] == {"category":2, "correct":0, "n":1}
    with pytest.raises(ValueError, match="independent spatial"):
        score_prediction_pairs(records, 2, expected_counts=[1,1], independent_space=True)
    for arm in records.values():
        del arm["q"]
    with pytest.raises(ValueError, match="removed or changed"):
        score_prediction_pairs(records, 2, expected_counts=[1,1])
