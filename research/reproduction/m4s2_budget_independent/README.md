# #550 / #551 · Independent fixed-budget development audit

The entry point uses the Python standard library. Its inputs are the four frozen
#550 JSON receipts, the signed-by-digest #548 class table, and the original
#551 aggregate JSON receipts. It does not import or execute the training,
endpoint-evaluation or production verification implementations.

## Replay

Run from a clean checkout at the audited commit. Set the candidate and replay
receipt hashes using the original-byte pins obtained from the execution
handoff. The replay pin must also be the value reviewed for starting extension.

```bash
src=research/reproduction/m4s2_budget_independent
python -B -m unittest discover -s "$src" -p 'test_audit.py' -v
python -B "$src/audit.py" \
  --qualification "$qualification" \
  --historical-class-csv "$historical_class_table"
python -B "$src/audit.py" \
  --qualification "$qualification" \
  --historical-class-csv "$historical_class_table" \
  --candidate "$export/fixed-endpoints.json" --candidate-sha256 "$endpoint_pin" \
  --replay-review "$export/replay-review.json" --replay-review-sha256 "$review_pin" \
  --producer-commit "$producer_commit" --output "$new_output"
```

The reference-only invocation compares 240 #548 source rows with the #550
training and validation matrices. The fixed endpoint invocation independently
recounts 120 paired validation classes from integer confusion matrices. It
checks the producer's reported metrics only after deriving them from counts.
The result includes 9 paired scene rows, 120 seed/scene/class rows, 40 cross-seed
class rows and the full gate and macro decomposition JSON. Class IDs retain the
frozen scene-specific order. Each seed gets equal weight and each scene gets
one third of the within-seed macro OA. Thresholds are exact fractions on the
percentage-point scale. The reported SDs are sample SDs across three model
seeds sharing one split.

Exit 0 means evidence and published statistics agree. Read the JSON field
`admitted` to determine whether the registered candidate gates passed. Exit 2
means incomplete or invalid evidence. Exit 3 preserves the independent result
and flags a disagreement in the published admission or gate decisions.

The historical role hashes come from the #550 receipts. #551 binds its export
to the same prepared manifest pin, and the verifier checks class row totals
and the full source matrices against #550. The result reports durable
optimizer updates separately from historical replay, repeated analysis
forwards and deployment cost. A null reentry or uncommitted-update field
means the native JSON receipts carry no independent invocation evidence for
that quantity. The historical replay review discloses numerical drift, and
the extension starts from the original archived 1503 state.

Protocol and execution records can be found in
[#550](https://github.com/Pioneer271828/Hyperspectral-Image-Classification/issues/550)
and [#551](https://github.com/Pioneer271828/Hyperspectral-Image-Classification/issues/551).
