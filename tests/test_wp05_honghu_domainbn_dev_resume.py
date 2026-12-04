"""The continuation controller schedules only operations absent from the original run."""
import pytest

from scripts.resume_wp05_honghu_domainbn_dev_real import AUDIT_FILES, pending


STOPS = (29, 30, 31, 120)


def test_two_remaining_seed_2048_cases(tmp_path):
    assert pending(STOPS, 0, tmp_path) == [
        ("advance", 29), ("advance", 30), ("advance", 31), ("advance", 120),
        ("completed", None), ("audit", None),
    ]
    (tmp_path / "step30_front_bn.pt").touch()
    (tmp_path / "result.json").touch()
    assert pending(STOPS, 120, tmp_path) == [("completed", None), ("audit", None)]
    (tmp_path / "completed-resume.json").touch()
    (tmp_path / AUDIT_FILES[0]).touch()
    assert pending(STOPS, 120, tmp_path) == [("audit", None)]
    for name in AUDIT_FILES:
        (tmp_path / name).touch()
    assert pending(STOPS, 120, tmp_path) == []


def test_boundary_and_orphan_evidence(tmp_path):
    assert pending(STOPS, 30, tmp_path)[:2] == [("snapshot", None), ("advance", 31)]
    with pytest.raises(ValueError, match="Missing original step-30"):
        pending(STOPS, 31, tmp_path)
    with pytest.raises(ValueError, match="Unregistered"):
        pending(STOPS, 80, tmp_path)
    (tmp_path / "step30_front_bn.pt").touch()
    with pytest.raises(ValueError, match="Missing committed terminal"):
        pending(STOPS, 120, tmp_path)
    (tmp_path / "result.json").touch()
    with pytest.raises(ValueError, match="precedes its committed update"):
        pending(STOPS, 31, tmp_path)
    (tmp_path / AUDIT_FILES[0]).touch()
    with pytest.raises(ValueError, match="Audit precedes completed"):
        pending(STOPS, 120, tmp_path)
