"""Corrupted but well-formed tables cannot serve as receipts for the development study."""
import csv

import pytest

from scripts.verify_wp05_honghu_domainbn_dev_real import TABLES, table_check


@pytest.mark.parametrize(("filename", "fields", "row"), [
    (TABLES[0], ("seed", "arm", "step", "head"), {"seed": 64, "arm": "running", "step": 90, "head": "cnn",
                                                 "dominant_pred_class": 6}),
    (TABLES[1], ("seed", "condition", "head"), {"seed": 64, "condition": "low_half", "head": "graph",
                                                "control_dom_count": 6}),
    (TABLES[2], ("seed", "head", "class_id"), {"seed": 64, "head": "fused", "class_id": 2, "treatment_correct": 4}),
    (TABLES[3], ("seed", "arm", "kind", "tensor"), {"seed": 64, "arm": "running", "kind": "affine",
                                                    "tensor": "first.weight", "changed_elements": 6}),
])
def test_table_rejects_same_size_edits_and_duplicate_keys(tmp_path, filename, fields, row):
    expected = [row, dict(row, seed=65)]
    path = tmp_path / filename

    def write(rows):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)

    write(reversed(expected))
    assert table_check(path, fields, expected) == 2
    size = path.stat().st_size
    field = next(k for k in row if k not in fields)
    write([{**row, field: row[field] + 1}, expected[1]])
    assert path.stat().st_size == size
    with pytest.raises(ValueError, match="Value mismatch"):
        table_check(path, fields, expected)
    write([row, row])
    assert path.stat().st_size == size
    with pytest.raises(ValueError, match="duplicate row"):
        table_check(path, fields, expected)
    write([row])
    with pytest.raises(ValueError, match="Missing rows"):
        table_check(path, fields, expected)
