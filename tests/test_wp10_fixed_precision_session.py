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
