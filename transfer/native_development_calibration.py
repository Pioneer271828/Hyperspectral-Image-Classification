"""Bounded sufficient statistics for the registered sparse devval views."""

from itertools import pairwise
from hashlib import sha256

import numpy as np

from model.research_config import digest
from transfer.native_released_points import HEADS, ReleasedPoints


PROTOCOL = "wp07_devval_calibration_v1"
EDGES = tuple(i / 10 for i in range(11))
HIGH_CONFIDENCE = 0.8
CELL_BATCH = 256
VIEW_KEYS = ("tile", "band", "factor", "profile")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _identity(row):
    return tuple(row[key] for key in VIEW_KEYS)


def _view_digest(event, row):
    return digest((_identity(event), row["observation"], row["labels"],
                   tuple(row["released"][key] for key in ("source", "point_set", "mapping"))))


def _update_roster(stream, event, row):
    stream.update(bytes.fromhex(_view_digest(event, row)))


class HeadTotals:
    def __init__(self, classes):
        self.support = np.zeros(classes, dtype=np.int64)
        self.correct = np.zeros(classes, dtype=np.int64)
        self.high_errors = np.zeros(classes, dtype=np.int64)
        self.bin_counts = np.zeros(10, dtype=np.int64)
        self.bin_correct = np.zeros(10, dtype=np.int64)
        self.bin_confidence = np.zeros(10, dtype=np.float64)
        self.nll = 0.
        self.brier = 0.

    def add(self, arr, histogram, legacy):
        _require(arr.shape == histogram.shape, "Calibration head or class axis differs")
        starting_count = int(self.support.sum())
        for start in range(0, len(histogram), CELL_BATCH):
            block = histogram[start:start + CELL_BATCH]
            selected = block.sum(axis=1) > 0
            if not selected.any():
                continue
            hist = block[selected]
            prob = np.asarray(arr[start:start + CELL_BATCH][selected], dtype=np.float64)
            _require(np.isfinite(prob).all() and ((0 <= prob) & (prob <= 1)).all()
                     and (np.abs(prob.sum(axis=1) - 1.) <= 2e-6).all(),
                     "Calibration requires the original normalized probabilities")
            index = np.arange(len(prob))
            pred = prob.argmax(axis=1)
            confidence = prob[index, pred]
            bins = np.minimum(np.searchsorted(EDGES, confidence, side="right") - 1, 9)
            hits = hist[index, pred]
            support = hist.sum(axis=1)
            self.support += hist.sum(axis=0)
            np.add.at(self.correct, pred, hits)
            np.add.at(self.bin_counts, bins, support)
            np.add.at(self.bin_correct, bins, hits)
            np.add.at(self.bin_confidence, bins, confidence * support)
            risky = confidence >= HIGH_CONFIDENCE
            self.high_errors += hist[risky].sum(axis=0)
            np.add.at(self.high_errors, pred[risky], -hits[risky])
            # Sum the squared error to each one-hot class, weighted by original points.
            baseline = np.square(prob).sum(axis=1, keepdims=True)
            squared = np.maximum(0., baseline + 1. - 2. * prob)
            self.brier += float((hist * squared).sum())
        _require(int(self.support.sum()) - starting_count == legacy["count"],
                 "Calibration diverges from the released NLL denominator")
        self.nll += legacy["nll_sum"]

    def snapshot(self):
        return dict(n=int(self.support.sum()), nll_sum=self.nll, brier_sum=self.brier,
                    by_class=dict(n=self.support.tolist(), correct=self.correct.tolist(),
                                  errors=(self.support - self.correct).tolist(),
                                  high_confidence_errors=self.high_errors.tolist()),
                    by_bin=dict(n=self.bin_counts.tolist(), correct=self.bin_correct.tolist(),
                                confidence_sum=self.bin_confidence.tolist()))


class Calibration:
    """One evaluation event. Only the registered band aggregates leave memory."""

    def __init__(self, events):
        ordered = [_identity(event) for event in events]
        _require(len(ordered) == len(set(ordered))
                 and len({(tile, band) for tile, band, _, _ in ordered}) == len(ordered),
                 "Duplicate registered calibration view")
        self._ordered = ordered
        self._cursor = 0
        self._views = {}
        self._totals = {}

    def verify_next(self, event, actual, target):
        _require(self._cursor < len(self._ordered) and _identity(event) == self._ordered[self._cursor],
                 "Calibration view is repeated or out of order")
        receipt = actual.receipt
        _require(receipt["role"] == "devval" and isinstance(target, ReleasedPoints)
                 and receipt["source"]["tile"] == event["tile"] and receipt["factor"] == event["factor"],
                 "Calibration requires its authorized released devval views")
        _require(all(a[0] < b[0] for a, b in pairwise(target.points))
                 and all(type(label) is int and 1 <= label <= target.histogram.shape[1] for _, label in target.points)
                 and int(target.histogram.sum()) == len(target.points),
                 "Calibration labels or ordered original points differ")

    def observe(self, band, target, name, probabilities, score):
        if band not in self._totals:
            self._totals[band] = {name: HeadTotals(target.histogram.shape[1]) for name in HEADS}
            self._views[band] = sha256()
        self._totals[band][name].add(probabilities, target.histogram, score)

    def record_view(self, event, row):
        _update_roster(self._views[event["band"]], event, row)
        self._cursor += 1

    def finish(self, step):
        _require(self._cursor == len(self._ordered), "Incomplete registered calibration event")
        panels = {band: dict(roster=self._views[band].hexdigest(),
                             heads={name: totals.snapshot() for name, totals in heads.items()})
                  for band, heads in self._totals.items()}
        value = dict(protocol=PROTOCOL, role="devval", step=step, panels=panels)
        return {**value, "sha256": digest(value)}


def verify(completed, expected):
    """Check a checkpoint's ordered roster and original score linkage before restore."""
    rows = completed["rows"]
    _require(len(rows) == len(expected) and all(all(row[key] == value for key, value in event.items())
             for event, row in zip(expected, rows, strict=True)), "Recovered calibration view order differs")
    value = completed.get("calibration")
    _require(isinstance(value, dict), "Recovered calibration event is missing")
    data = {k: v for k, v in value.items() if k != "sha256"}
    _require(value.get("sha256") == digest(data)
             and (data.get("protocol"), data.get("role"), data.get("step")) == (PROTOCOL, "devval", completed["step"]),
             "Recovered calibration checksum or event differs")
    groups = {}
    for event, row in zip(expected, rows, strict=True):
        groups.setdefault(event["band"], []).append((event, row))
    _require(groups.keys() == value["panels"].keys(), "Recovered calibration bands differ")
    for band, view_rows in groups.items():
        panel = value["panels"][band]
        roster = sha256()
        for event, row in view_rows:
            _update_roster(roster, event, row)
        _require(panel["roster"] == roster.hexdigest() and set(panel["heads"]) == set(HEADS),
                 "Recovered calibration roster or heads differ")
        for head, totals in panel["heads"].items():
            legacy = [row["scores"][head] for _, row in view_rows]
            _require(totals["n"] == sum(r["count"] for r in legacy)
                     and totals["nll_sum"] == sum(r["nll_sum"] for r in legacy)
                     and totals["n"] == sum(totals["by_bin"]["n"]) == sum(totals["by_class"]["n"])
                     and sum(totals["by_bin"]["correct"]) == sum(totals["by_class"]["correct"]),
                     "Recovered calibration counters differ")


def paired_deltas(reference, candidate, band):
    """Return aggregate score differences for the exact same ordered devval points."""
    _require(all(c["protocol"] == PROTOCOL and c["role"] == "devval" and c["step"] == reference["step"]
                 and c.get("sha256") == digest({k: v for k, v in c.items() if k != "sha256"})
                 for c in (reference, candidate)), "Calibration pair differs in role, step or checksum")
    old, new = (c["panels"][band] for c in (reference, candidate))
    _require(old["roster"] == new["roster"] and set(old["heads"]) == set(new["heads"]) == set(HEADS),
             "Calibration pair requires the same ordered released observations")
    deltas = {}
    for head in HEADS:
        a, b = old["heads"][head], new["heads"][head]
        n = a["n"]
        _require(n > 0 and b["n"] == n and a["by_class"]["n"] == b["by_class"]["n"],
                 "Calibration pair has different or missing class denominators")
        deltas[head] = dict(n=n, correct_delta=sum(b["by_class"]["correct"]) - sum(a["by_class"]["correct"]),
                            nll_delta=(b["nll_sum"] - a["nll_sum"]) / n,
                            brier_delta=(b["brier_sum"] - a["brier_sum"]) / n,
                            high_confidence_errors_delta=sum(b["by_class"]["high_confidence_errors"])
                            - sum(a["by_class"]["high_confidence_errors"]))
    return deltas
