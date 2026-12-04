"""Verify that the fixed scan transport cannot publish incomplete results."""

from pathlib import Path

import pytest

from scripts.run_wp10_fixed_session import accept, publish_scan, read_json


class ToyProducer:
    @staticmethod
    def run(path, arm):
        path.mkdir()
        (path / "receipt.json").write_text('{"complete": true}')
        if arm == "broken":
            raise ValueError("The original backend declined to publish")
        return {"selected": arm}


def test_session_checks_ordinal_before_work():
    assert accept('{"seq": 1}', 1) == 1
    for row in ('{"seq": 0}', '{"seq": true}', '{"seq": 1, "tiles": [1]}', '[]'):
        with pytest.raises(ValueError):
            accept(row, 1)


def test_session_publishes_once_and_removes_interrupted_partial_output(tmp_path: Path):
    with pytest.raises(ValueError):
        publish_scan(ToyProducer(), "broken", tmp_path, 0)
    assert list(tmp_path.iterdir()) == []
    row = publish_scan(ToyProducer(), "reference", tmp_path, 0)
    assert row["selected"] == "reference"
    assert read_json(tmp_path / "scan-000000" / "receipt.json") == {"complete": True}
    with pytest.raises(FileExistsError):
        publish_scan(ToyProducer(), "reference", tmp_path, 0)


def test_session_rechecks_configuration_after_staging_and_preserves_prior_commit(tmp_path: Path):
    publish_scan(ToyProducer(), "reference", tmp_path, 0)
    observations = iter((True, False))

    def unchanged():
        if not next(observations):
            raise ValueError("deployment configuration changed")

    with pytest.raises(ValueError, match="configuration changed"):
        publish_scan(ToyProducer(), "reference", tmp_path, 1, verify=unchanged)
    assert [path.name for path in tmp_path.iterdir()] == ["scan-000000"]


def test_session_rejects_a_dangling_publication_symlink(tmp_path: Path):
    final = tmp_path / "scan-000000"
    final.symlink_to("absent", target_is_directory=True)
    with pytest.raises(FileExistsError):
        publish_scan(ToyProducer(), "reference", tmp_path, 0)
    assert final.is_symlink()
