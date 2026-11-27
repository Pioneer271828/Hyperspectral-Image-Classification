"""Audit the three frozen public JSON catalog responses without raster access."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path


def catalog(root):
    plan = json.loads(Path(__file__).with_name("catalog_sources.json").read_bytes())
    contents = {}
    for record in plan["public_metadata"]:
        filename = record["file"]
        body = (root / filename).read_bytes()
        if len(body) != record["bytes"] or hashlib.sha256(body).hexdigest() != record["sha256"]:
            raise ValueError(f"Catalog response differs from the pinned bytes: {filename}")
        contents[filename] = json.loads(body)
    return contents


def emit_granules(response):
    entries = response["items"]
    if response["hits"] != len(entries):
        raise ValueError("Incomplete CMR page")
    result = []
    for item in entries:
        meta, umm = item["meta"], item["umm"]
        result.append({"cmr_id": meta["concept-id"], "revision": meta["revision-id"],
                       "id": umm["GranuleUR"], "scene_cloud_pct": umm["CloudCover"],
                       "start_utc": umm["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"]})
    return result


def audit(root):
    data = catalog(root)
    niwo = emit_granules(data["cmr-niwo.json"])
    teak = emit_granules(data["cmr-teak.json"])
    months = {s["siteCode"]: s["availableMonths"] for s in data["neon-product.json"]["data"]["siteCodes"]
              if s["siteCode"] in ("NIWO", "TEAK")}
    if (len(niwo) != 1 or niwo[0]["cmr_id"] != "G2736967625-LPCLOUD" or
        len(teak) != 5 or not any(r["cmr_id"] == "G2743397410-LPCLOUD" for r in teak) or
        "2023-08" not in months["NIWO"] or "2023-07" not in months["TEAK"]):
        raise ValueError("Proposed acquisition catalog identities did not match")
    emit_date = date.fromisoformat(niwo[0]["start_utc"][:10])
    neon_dates = [date(2023,7,24), date(2023,8,15), date(2023,8,21)]  # NASA VITALS flight dates.
    return {"public_metadata_files_verified": len(data), "NEON_candidate_months": months,
            "EMIT_NIWO_granules": niwo, "EMIT_TEAK_site_center_search": teak,
            "NIWO_VITALS_candidate_day_differences": [(d - emit_date).days for d in neon_dates],
            "admitted_confirmation_units": 0, "admitted_confirmation_cells": 0,
            "confirmation_labels_read": 0, "optical_payloads_read": 0, "real_fits": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_json_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.public_json_directory), indent=2))
