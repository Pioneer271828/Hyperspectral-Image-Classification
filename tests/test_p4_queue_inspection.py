"""Custody reads must preserve ownership and distinguish proof from intent."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from transfer import p4_queue_inspection as inspect
from transfer import p4_resource_takeover as custody
from transfer import p4_runtime_device as device


class QueueInspectionTests(unittest.TestCase):
    def test_concurrent_takeover_and_old_owner_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            origin, control = root / "old", root / "control"
            origin.mkdir()
            owner = origin / "resource-owner.json"
            owner.write_bytes(b'{"legacy":true}')
            lock_path = origin / ".coordinator.lock"
            lock_path.touch()
            record = dict(schema=custody.SCHEMA, cases=["case"], control=str(control),
                          parent_execution=str(origin), prior_owner_sha256=custody.digest(owner.read_bytes()))
            with device.lease(lock_path) as lock:
                with inspect.snapshot_lease(origin) as stable:
                    self.assertFalse(stable)
                custody.takeover(record, lock, lambda: None)
                with self.assertRaisesRegex(ValueError, "Duplicate takeover"):
                    custody.takeover(record, lock, lambda: None)
            with inspect.snapshot_lease(origin) as stable:
                self.assertTrue(stable)
                self.assertEqual(inspect.read_owner(origin), record)
                self.assertEqual(custody.verify_record(record), control)
                self.assertFalse((root / "retired-target").exists())
                (control / "takeover-intent.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "intent differs"):
                    custody.verify_record(record)

    def test_case_zero_wait_uncertain_and_recoverable_receipt(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            item = {"sha256": "a" * 64}
            resource = {"execution": str(out), "science": {"sha256": "b" * 64}}
            science = {"paths": {"full": [60]}, "budget": {"steps": 60}}
            case = {"id": "case", "physical_uuid": None}
            evaluate = lambda: inspect.case_status(item, resource, science, "cpu", case)
            self.assertEqual(evaluate()["state"], "not_dispatched")
            root = out / "stages/case"
            root.mkdir(parents=True)
            logs = out / "logs"
            logs.mkdir()
            log = logs / "case-00-0001.log"
            intent = root / "00.intent.json"
            attempt = root / "00.0001.attempt.json"
            binding = dict(resource_sha256=item["sha256"], case="case", slot="cpu",
                           path="full", operation="advance", start=0, until=60,
                           utc="recorded", inventory=None, cuda_visible_devices="",
                           lease=str(out / ".cpu.lock"), log=str(log))
            intent.write_text(json.dumps(binding))
            attempt.write_text(json.dumps(binding))
            with patch.object(inspect.campaign, "case_progress", return_value=0), \
                    patch.object(inspect.queue, "evidence", return_value=None):
                self.assertEqual(evaluate()["state"], "unresolved")
                log.write_text(json.dumps(dict(status="waiting_for_resources", case="case", updates=0, reason="busy")))
                self.assertEqual(evaluate()["state"], "failed_zero_updates")
            committed = {"path": "bound-state", "sha256": "c" * 64}
            evidence = lambda _out, _case, _science, _sha, stage: committed if stage[1] == "advance" else None
            receipt = root / "00.receipt.json"
            with patch.object(inspect.campaign, "case_progress", return_value=60), \
                    patch.object(inspect.queue, "evidence", side_effect=evidence):
                self.assertEqual(evaluate()["recoverable_receipt_stages"], [0])
                receipt.write_text("{}")
                with self.assertRaisesRegex(ValueError, "receipt differs"):
                    evaluate()
                receipt.write_text(json.dumps({"attempt": inspect.scope.pin(intent), "evidence": committed}))
                self.assertEqual(evaluate()["recoverable_receipt_stages"], [])
                self.assertEqual(evaluate()["committed_updates"], 60)


if __name__ == "__main__":
    unittest.main()
