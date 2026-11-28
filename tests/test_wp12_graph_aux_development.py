"""Exercise the real WP04 trainer and WP12 CLI on held-aside synthetic crops."""

from collections import Counter
from copy import deepcopy
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from evaluation.wp12_graph_aux_development import paired_table
from evaluation.wp12_graph_aux_freeze import relative_case
from evaluation.wp12_graph_aux_windows import ROLE, reconstruct
from joint_baseline import NAMES
from joint_graph_aux_study import ARMS, COUNTS, SEEDS, execute, load_train, study
from research_runtime import code_snapshot, hash_file, tensor_hash, write_json
from scripts.run_wp12_graph_aux_development import main


def read(path):
    return json.loads(path.read_bytes())


def roles(item, scene_index):
    classes = item["class_num"]
    n = item["height"] * item["width"]
    generator = torch.Generator().manual_seed(81 + scene_index)
    points = torch.randperm(n, generator=generator)
    for i, (role, copies) in enumerate((("train", 5), ("val", 2))):
        indices = points[i * 5 * classes:(i * 5 + copies) * classes]
        labels = torch.zeros(n, dtype=torch.int64)
        labels[indices] = torch.arange(1, classes + 1).repeat(copies)
        item[f"{role}_samples_gt"] = labels.float()
        item[f"{role}_gt_onehot"] = torch.nn.functional.one_hot(labels, classes + 1)[:, 1:].float()
        item[f"{role}_label_mask"] = (labels > 0)[:, None].expand(n, classes).float()


def observations(i, bands):
    generator = torch.Generator().manual_seed(991 + i)
    result = {}
    for role, h, w, shift in (("train", 28, 31, 0.0), (ROLE, 36, 38, 0.4)):
        anchors = torch.randn(1, bands, 5, 6, generator=generator)
        pixels = torch.nn.functional.interpolate(anchors, (h, w), mode="bilinear", align_corners=False)
        result[role] = pixels[0].permute(1, 2, 0).contiguous() + shift
    return result


def update_authority(root, metadata, plan_sha, release_sha):
    write_json(root / "windows.json", metadata)
    receipt = dict(schema="wp12_graph_aux_development_authority_v1", role=ROLE, scope="synthetic",
                   plan_sha256=plan_sha, train_release_sha256=release_sha,
                   window_sha256=hash_file(root / "windows.json"))
    write_json(root / "authorization.json", receipt)
    return hash_file(root / "authorization.json")


def fixture(root, source):
    plan = study("engineering", source["commit"])
    plan_file = root / "plan.json"
    write_json(plan_file, plan)
    plan_sha = hash_file(plan_file)
    train = root / "train"
    release = root / "windows"
    batch = root / "batch"
    for folder in (train, release, batch):
        folder.mkdir()
    items, scenes = {}, {}
    for i, (scene, bands) in enumerate(zip(NAMES, (7, 11, 13), strict=True)):
        raw = observations(i, bands)
        h, w = raw["train"].shape[:2]
        classes = COUNTS[scene]
        scale = 50 if scene == "paviaU" else 100
        item = dict(name=scene, class_num=classes, zeros=torch.zeros(h * w), seed=64+i,
                    height=h, width=w, bands=bands, superpixel_scale=scale,
                    wavelengths=torch.linspace(430, 960, bands), fwhm=None)
        roles(item, i)
        inputs, graphs, _ = reconstruct(raw, item, scale)
        item.update(net_input=inputs[0], Q=graphs[0][0], A=graphs[0][1])
        items[scene] = item
        observation_file = release / f"{scene}-observations.pt"
        torch.save(raw, observation_file)
        # Commit label identities before training, independent of model predictions.
        shape = [82, 113]
        dy, dx = 35, 6
        dh, dw = raw[ROLE].shape[:2]
        points = [(dy + j // dw) * shape[1] + dx + j % dw for j in range(classes * 50)]
        ids = list(range(1, classes + 1))
        truth = torch.arange(1, classes + 1).repeat(50)
        label_file = release / f"{scene}-development-labels.pt"
        torch.save(dict(role=ROLE, class_ids=ids, points=points, labels=truth), label_file)
        scenes[scene] = dict(grid_id=f"synthetic-registered-grid-{i}", grid_shape=shape,
                             train_box=[1, 1+h, 6, 6+w], development_box=[dy, dy+dh, dx, dx+dw],
                             exclusions={"old_selection": [[0, 8, 55, 63]],
                                         "old_development": [[9, 20, 55, 68]],
                                         "formal_query": [[40, 62, 75, 91]]},
                             class_ids=ids, points=points, class_support=[50]*classes,
                             observations_sha256=hash_file(observation_file), labels_sha256=hash_file(label_file),
                             graph={role: {"Q": tensor_hash(q), "A": tensor_hash(a)}
                                    for role, (q, a) in zip(("train", ROLE), graphs, strict=True)})
    torch.save(items, train / "train-selection.pt")
    train_payload = hash_file(train / "train-selection.pt")
    train_manifest = dict(schema="wp04_graph_aux_released_roles_v1", scope=plan["release_required"],
                          plan_sha256=plan_sha, independent_approval_sha256=None, archive_sha256=train_payload)
    write_json(train / "release.json", train_manifest)
    release_sha = hash_file(train / "release.json")
    metadata = dict(schema="wp12_graph_aux_development_windows_v1", role=ROLE, plan_sha256=plan_sha,
                    train_payload_sha256=train_payload, scenes=scenes)
    approved = update_authority(release, metadata, plan_sha, release_sha)
    actual, provenance = load_train(train, release_sha, plan, plan_sha)
    completed = []
    for case in plan["cases"]:
        path = batch / relative_case(case)
        outcome = execute(plan, case, actual, provenance, source, path)
        assert outcome["updates_this_call"] == 12
        completed.append(dict(seed=case["seed"], arm=case["arm"], result_sha256=hash_file(path / "result.json")))
    batch_file = batch / "batch.json"
    write_json(batch_file, dict(schema="wp12_graph_aux_completed_batch_v1", plan_sha256=plan_sha,
                               train_release_sha256=release_sha, cases=completed))
    return dict(plan=plan, plan_file=plan_file, plan_sha=plan_sha,
                train=train, release=release, release_sha=release_sha, approved=approved,
                batch_file=batch_file, batch_sha=hash_file(batch_file))


def independent_integer_audit(output):
    """Recount linear lists without importing evaluation arithmetic."""
    compact = read(output / "synthetic-decisions.json")
    scores = read(output / "scores.json")
    lookup = {(r["seed"], r["arm"], r["scene"], r["head"]): r["prediction"] for r in compact["predictions"]}
    heads, predicted_points = 0, 0
    for row in scores:
        key = (row["seed"], row["arm"], row["scene"], row["head"])
        if key not in lookup:
            assert row["metrics"] is None and row["reason"] == "untrained_head"
            continue
        heads += 1
        pairs = list(zip(compact["labels"][row["scene"]], lookup[key], strict=True))
        predicted_points += len(pairs)
        counts = Counter(pairs)
        classes = range(1, COUNTS[row["scene"]] + 1)
        counts = [[counts[i, j] for j in classes] for i in classes]
        assert row["metrics"]["confusion_matrix"] == counts
    with (output / "paired-classes.csv").open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    for row in table:
        scene, seed, cls = row["scene"], int(row["seed"]), int(row["class_id"])
        a = lookup[seed, row["candidate"], scene, "fused"]
        b = lookup[seed, row["baseline"], scene, "fused"]
        counted = Counter((int(x == cls), int(y == cls))
                          for t, x, y in zip(compact["labels"][scene], a, b, strict=True) if t == cls)
        expected = [sum(counted.values()), counted[1, 1] + counted[1, 0], counted[1, 1] + counted[0, 1],
                    counted[1, 0], counted[0, 1]]
        keys = ("support", "candidate_correct", "baseline_correct", "gained_correct", "lost_correct")
        assert [int(row[k]) for k in keys] == expected
    points = compact["labels"]

    def correct(seed, arm, scene, class_id=None):
        picked = [int(x == y) for x, y in zip(lookup[seed, arm, scene, "fused"], points[scene], strict=True)
                  if class_id is None or y == class_id]
        return Fraction(sum(picked), len(picked))

    summary = read(output / "summary.json")
    with (output / "paired-scenes.csv").open(newline="", encoding="utf-8") as stream:
        scene_table = list(csv.DictReader(stream))
    for row in scene_table:
        n, s = row["scene"], int(row["seed"])
        a, b = correct(s, row["candidate"], n), correct(s, row["baseline"], n)
        count = len(points[n])
        assert [int(row[k]) for k in ("support", "candidate_correct", "baseline_correct")] == [count, count*a, count*b]
        assert float(row["oa_delta_pp"]) == float(100 * (a-b))
    for row in summary["paired"]:
        a, b = row["candidate"], row["baseline"]
        oa = sum(correct(seed, a, scene) - correct(seed, b, scene) for seed in SEEDS for scene in NAMES) / 9
        minima = {arm: min(sum(correct(s, arm, n, c) for s in SEEDS) / 3
                           for n in NAMES for c in range(1, COUNTS[n] + 1)) for arm in (a, b)}
        assert row["macro_oa_delta_pp"] == float(100 * oa)
        assert row["minimum_class_mean_recall_delta_pp"] == float(100 * (minima[a] - minima[b]))
    assert [r["passed"] for r in summary["decision"]["focus_guards"]] == [
        sum(correct(s, ARMS[1], n, c) - correct(s, ARMS[0], n, c) for s in SEEDS) / 3 >= Fraction(-2, 100)
        for n, c in (("paviaU", 4), ("whu-honghu", 5))]
    primary = summary["paired"][0]
    guards = [r["passed"] for r in summary["decision"]["focus_guards"]]
    hypothesis = primary["macro_oa_delta_pp"] >= 0 and primary["minimum_class_mean_recall_delta_pp"] > 0
    assert summary["decision"]["hypothesis"] == ("passed" if hypothesis else "failed")
    assert summary["decision"]["disposition"] == ("passed" if hypothesis and all(guards) else "failed")
    return dict(head_scores=heads, predictions=predicted_points, paired_class_rows=len(table), paired_scene_rows=len(scene_table),
                paired_contrasts=len(summary["paired"]))


class DevelopmentCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.source = code_snapshot()
        requested = os.environ.get("WP12_GRAPH_AUX_FIXTURE_ROOT")
        if requested:
            cls.root = Path(requested).resolve()
            cls.root.mkdir()
        else:
            directory = TemporaryDirectory()
            cls.addClassCleanup(directory.cleanup)
            cls.root = Path(directory.name)
        cls.f = fixture(cls.root, cls.source)
        f = cls.f
        cls.common = ["--expected-commit", cls.source["commit"], "--plan", str(f["plan_file"]),
                      "--plan-sha256", f["plan_sha"], "--train-release", str(f["train"]),
                      "--train-release-sha256", f["release_sha"]]
        cls.frozen = cls.root / "frozen"
        cls.scored = cls.root / "scored"

    def freeze(self, dest, checksum=None):
        return main(["freeze", *self.common, "--batch", str(self.f["batch_file"]),
                     "--batch-sha256", checksum or self.f["batch_sha"], "--out", str(dest)])

    def score(self, frozen_sha, dest, *, windows=None, approval=None):
        return main(["score", *self.common, "--batch-sha256", self.f["batch_sha"], "--out", str(dest),
                     "--windows", str(windows or self.f["release"]), "--approval-sha256", approval or self.f["approved"],
                     "--frozen", str(self.frozen), "--freeze-sha256", frozen_sha])

    def test_complete_chain_negative_and_failure_recovery(self):
        batch_file = self.f["batch_file"]
        payload = batch_file.read_bytes()
        batch = read(batch_file)
        refused = []
        try:
            write_json(batch_file, dict(batch, cases=batch["cases"][:-1]))
            with self.assertRaisesRegex(ValueError, "complete nine-case"):
                self.freeze(self.frozen, hash_file(batch_file))
            refused.append("cherry_picked_eight_of_nine")
            self.assertFalse(self.frozen.exists())
        finally:
            batch_file.write_bytes(payload)
        bad_case = batch["cases"][-1]
        bad_result = batch_file.parent / relative_case(bad_case) / "result.json"
        old = bad_result.read_bytes()
        try:
            result = read(bad_result)
            result["settings"]["config"]["loss"]["graph_branch_loss_weight"] = 0.5
            write_json(bad_result, result)
            bad_case["result_sha256"] = hash_file(bad_result)
            write_json(batch_file, batch)
            with self.assertRaisesRegex(ValueError, "identity/budget mismatch"):
                self.freeze(self.frozen, hash_file(batch_file))
            refused.append("last_case_wrong_loss_coefficient_no_partial_freeze")
            self.assertFalse(self.frozen.exists())
        finally:
            bad_result.write_bytes(old)
            batch_file.write_bytes(payload)
        frozen_sha = self.freeze(self.frozen)
        self.assertEqual(self.freeze(self.frozen), frozen_sha)
        self.assertEqual(len(read(self.frozen / "freeze.json")["cases"]), 9)
        selected = self.frozen / relative_case(bad_case) / "primary.pt"
        original = selected.read_bytes()
        try:
            selected.write_bytes(original + b"broken")
            with self.assertRaisesRegex(ValueError, "Frozen file changed"):
                self.score(frozen_sha, self.scored)
            refused.append("altered_selected_weights")
        finally:
            selected.write_bytes(original)

        bad_release = self.root / "invalid-windows"
        copytree(self.f["release"], bad_release)
        manifest = read(self.f["release"] / "windows.json")
        for name, pattern, modify in (
            ("wrong_class_order", "Wrong class order", lambda r: r["class_ids"].reverse()),
            ("spatial_train_overlap", "spatial buffer", lambda r: r.update(development_box=r["train_box"])),
            ("historical_query_overlap", "formal_query", lambda r: r["exclusions"]["formal_query"].append(r["development_box"])),
            ("repeated_pixel", "Duplicate", lambda r: r["points"].__setitem__(1, r["points"][0])),
            ("corrupt_graph_proof", "Fixed graph bytes", lambda r: r["graph"][ROLE].update(A="a"*64)),
            ("wrong_roster_total", "denominators", lambda r: r["class_support"].__setitem__(0, 51)),
        ):
            changed = deepcopy(manifest)
            modify(changed["scenes"]["paviaU"])
            approval = update_authority(bad_release, changed, self.f["plan_sha"], self.f["release_sha"])
            with patch("evaluation.wp12_graph_aux_development.read_confirmed_labels", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, pattern):
                    self.score(frozen_sha, self.scored, windows=bad_release, approval=approval)
            self.assertFalse(self.scored.exists())
            refused.append(name)

        changed = deepcopy(manifest)
        support = changed["scenes"]["paviaU"]["class_support"]
        support[0] -= 1
        support[1] += 1
        approval = update_authority(bad_release, changed, self.f["plan_sha"], self.f["release_sha"])
        with self.assertRaisesRegex(ValueError, "Observed class denominators"):
            self.score(frozen_sha, self.scored, windows=bad_release, approval=approval)
        refused.append("actual_label_denominators_differ")
        approval = update_authority(bad_release, manifest, self.f["plan_sha"], self.f["release_sha"])
        with self.assertRaisesRegex(ValueError, "Changed pinned file"):
            self.score(frozen_sha, self.scored, windows=bad_release, approval="b"*64)
        refused.append("untrusted_approval_digest")
        path = bad_release / "paviaU-observations.pt"
        original_observations = path.read_bytes()
        raw = torch.load(path, weights_only=True)
        raw["train"][0, 0, 0] += 30
        torch.save(raw, path)
        changed = deepcopy(manifest)
        changed["scenes"]["paviaU"]["observations_sha256"] = hash_file(path)
        changed_approval = update_authority(bad_release, changed, self.f["plan_sha"], self.f["release_sha"])
        with patch("evaluation.wp12_graph_aux_development.read_confirmed_labels", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Actual training preprocessing"):
                self.score(frozen_sha, self.scored, windows=bad_release, approval=changed_approval)
        path.write_bytes(original_observations)
        refused.append("altered_training_preprocessing_with_resealed_bytes")
        approval = update_authority(bad_release, manifest, self.f["plan_sha"], self.f["release_sha"])
        with (bad_release / "whu-honghu-observations.pt").open("ab") as stream:
            stream.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "Changed released bytes"):
            self.score(frozen_sha, self.scored, windows=bad_release, approval=approval)
        refused.append("corrupted_last_window")
        self.assertFalse(self.scored.exists())
        with patch("evaluation.wp12_graph_aux_development.write_table", side_effect=OSError("interrupted export")):
            with self.assertRaisesRegex(OSError, "interrupted export"):
                self.score(frozen_sha, self.scored)
        self.assertFalse(self.scored.exists())
        self.assertFalse(list(self.root.glob(f".{self.scored.name}-*")))
        refused.append("late_export_error_atomic_retry")
        checksum = self.score(frozen_sha, self.scored)
        with patch("evaluation.wp12_graph_aux_development.read_confirmed_labels", side_effect=AssertionError):
            self.assertEqual(self.score(frozen_sha, self.scored), checksum)
        audit = independent_integer_audit(self.scored)
        self.assertEqual(audit, dict(head_scores=54, predictions=36000, paired_class_rows=360,
                                     paired_scene_rows=27, paired_contrasts=3))
        decision = read(self.scored / "summary.json")["decision"]
        self.assertEqual(decision["eligible_classes"], 40)
        self.assertEqual(decision["hypothesis"], "failed")
        write_json(self.root / "synthetic-audit.json", dict(integer_audit=audit, rejected=refused,
                   frozen_sha256=frozen_sha, score_receipt_sha256=checksum, synthetic_optimizer_updates=108,
                   exact_reentry_without_labels=True, real_optimizer_updates=0, real_label_reads=0, query_reads=0))

    def test_missing_support_and_discrete_boundary(self):
        labels = {}
        windows = {}
        rows = []
        predictions = {}
        from evaluation.classification_metrics import classification_metrics
        from evaluation.wp12_graph_aux_development import RULES
        for scene in NAMES:
            # Includes missing classes, one sub-floor class, and both required focus cells.
            focus = 5 if scene == "whu-honghu" else 4
            truth = torch.tensor([1]*50 + [2]*49 + [focus]*50)
            labels[scene] = truth
            supports = torch.bincount(truth, minlength=COUNTS[scene]+1)[1:].tolist()
            windows[scene] = {"row": {"class_support": supports}}
            for seed in SEEDS:
                for arm in ARMS:
                    guess = truth.clone()
                    if arm == ARMS[1]:
                        guess[-1] = 1
                    predictions[seed, arm, scene] = guess
                    rows.append(dict(seed=seed, arm=arm, scene=scene, head="fused",
                                     metrics=classification_metrics(truth.numpy(), guess.numpy(),
                                                                    range(1, COUNTS[scene]+1))))
        _, by_class, _, decision = paired_table(rows, predictions, labels, windows, read(RULES))
        self.assertEqual(decision["eligible_classes"], 6)
        self.assertFalse(decision["full_class_coverage"])
        self.assertTrue(all(row["delta_pp"] == -2 and row["passed"] for row in decision["focus_guards"]))
        self.assertTrue(all(row["resolution_pp"] is None for row in by_class if row["support"] == 49))
        self.assertTrue(all(row["recall_delta_pp"] is None for row in by_class if row["support"] == 0))
        self.assertEqual(decision["disposition"], "failed")


if __name__ == "__main__":
    unittest.main()
