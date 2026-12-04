"""Identity and input archive checks for the read-only WP07 integrated entry."""
from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from evaluation.wp12_wp07_reviewed_archives import (
    archive_bytes, cost_rows, files, geometry_rows, intervention_rows, radius_rows, wp07_quality,
)
from scripts.run_wp07_scale16_radius_batch import APPROVED_PLAN, EXECUTION_AUTHORITY, PAIRED_DEVICE, validate_launch_authority


def repack(path, name=None):
    data = {"radius-evidence.json": b"{}", "oracle.log": b"ok"}
    data["SHA256SUMS"] = "".join(f"{sha256(value).hexdigest()}  {key}\n" for key,value in data.items()).encode()
    with tarfile.open(path, "w:gz") as output:
        for key, value in data.items():
            item = tarfile.TarInfo(key)
            item.size = len(value)
            output.addfile(item, io.BytesIO(value))
        if name:
            item = tarfile.TarInfo(name)
            item.type = tarfile.SYMTYPE
            item.linkname = "oracle.log"
            output.addfile(item)
    return sha256(path.read_bytes()).hexdigest()


def replace_csv(mapping, name, transform):
    import csv
    source = io.StringIO(mapping[name].decode("utf-8"))
    reader = csv.DictReader(source)
    rows = list(reader)
    transform(rows)
    target = io.StringIO()
    writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return {**mapping, name:target.getvalue().encode()}


class ArchiveGateTest(unittest.TestCase):
    def test_archive_reads_known_members_and_rejects_changed_hash_duplicate_or_link(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "evidence.tar.gz"
            expected = repack(path)
            self.assertEqual(archive_bytes(path, expected, "geometry"),
                             {"radius-evidence.json":b"{}", "oracle.log":b"ok"})
            with self.assertRaises(ValueError):
                archive_bytes(path, "0"*64, "geometry")
            for name in ("oracle.log", "../outside"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    archive_bytes(path, repack(path, name), "geometry")

    def test_launch_needs_its_own_authority_for_exact_worker_device_and_budget(self):
        code = {"commit":"a"*40,"source_hash":"b"*64}
        destination, backup = Path("/run/a"), Path("/backup/a")
        approved = dict(schema=EXECUTION_AUTHORITY, decision="approved", engineering_commit=code["commit"],
                        source_hash=code["source_hash"], scientific_plan_sha256=APPROVED_PLAN,
                        destination=str(destination), backup=str(backup), physical_uuid=PAIRED_DEVICE,
                        optimizer_updates=372, runtime_resource_policy="telemetry_only",
                        query_authorized=False, raw_gt_authorized=False)
        validate_launch_authority(approved,code,destination,backup)
        for key,value in (("destination","/run/b"),("engineering_commit","f"*40),("optimizer_updates",373),
                          ("physical_uuid","other"),("query_authorized",True),("decision","draft")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_launch_authority({**approved,key:value},code,destination,backup)


@unittest.skipUnless(os.environ.get("WP07_ARCHIVE_FIXTURES"), "Reviewed archives are loaded only in the LXC evidence test")
class ReviewedArchivesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup = json.loads(Path(os.environ["WP07_ARCHIVE_FIXTURES"]).read_bytes())
        root = Path(setup["inputs"])
        cls.manifest = setup["manifest"]
        _, cls.blobs = files(root,root/"source-manifest.json",cls.manifest)
        cls.quality = wp07_quality(cls.blobs)[0]
        cls.source = {key:archive_bytes(Path(value[0]),value[1],key) for key,value in setup["archives"].items()}
        _, _, cls.q, cls.costs, cls.old_heads = cost_rows(cls.quality,cls.blobs,cls.source["cost"],cls.manifest)
        cls.cost_pin = sha256(cls.source["cost"]["receipt.json"]).hexdigest()

    def conditions(self, inputs):
        return intervention_rows(inputs,self.q,self.costs,self.old_heads,self.cost_pin,self.manifest)

    def test_real_cost_rejects_scene_band_device_seed_checkpoint_and_scope_mixing(self):
        for key,value in (("scene","whu-honghu"),("band","even_retained_positions"),("device","LXC GPU6"),
                          ("seed","512"),("checkpoint","f"*64),("boundary","device_resident")):
            changed = replace_csv(self.source["cost"],"costs.csv",lambda r:r[0].update({key:value}))
            with self.subTest(key=key), self.assertRaises((ValueError,KeyError)):
                cost_rows(self.quality,self.blobs,changed,self.manifest)

    def test_frozen_interventions_reject_historical_fit_and_mismatched_cost_link(self):
        changed = replace_csv(self.source["conditions"],"head-pairs.csv",lambda rows:rows[0].update(scope="historical_separate_training_arms"))
        with self.assertRaises(ValueError):
            self.conditions(changed)
        changed = replace_csv(self.source["conditions"],"original-cost-reference.csv",lambda rows:rows[0].update(device="LXC GPU6"))
        with self.assertRaises(ValueError):
            self.conditions(changed)

    def test_geometry_scope_and_scale16_trained_archive_cannot_be_swapped(self):
        condition_rows, groups, counts = self.conditions(self.source["conditions"])
        self.assertEqual((len(condition_rows),len(groups)),(2052,684))
        self.assertEqual(geometry_rows(self.source["geometry"],self.q,counts)["verified_original_views"],540)
        raw = json.loads(self.source["geometry"]["radius-evidence.json"])
        altered = deepcopy(raw)
        altered["views"][0]["physical_lane"] = "GPU 5"
        with self.assertRaises(ValueError):
            geometry_rows({**self.source["geometry"],"radius-evidence.json":json.dumps(altered).encode()},self.q,counts)
        altered_radius = json.loads(self.source["radius"]["case-audit.json"])
        altered_radius["launch"]["scientific_plan_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            radius_rows({**self.source["radius"],"case-audit.json":json.dumps(altered_radius).encode()})
        self.assertEqual(tuple(map(len,radius_rows(self.source["radius"]))),(36,324,18,162))
