"""Read a frozen pair and emit a zero-label geometry receipt."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import rasterio

from .paired_geometry import assess_pair
from .native_window import read_native_window


def load_views(manifest_path, root):
    raw = Path(manifest_path).read_bytes()
    manifest = json.loads(raw)
    fields = {"schema_version", "protocol_id", "evidence_kind", "quality_scope", "views", "comparison"}
    if (set(manifest) != fields or type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != 1
            or not isinstance(manifest["protocol_id"], str) or not manifest["protocol_id"].strip()
            or manifest["evidence_kind"] not in {"controlled_fixture", "public_observation", "custody_release"}
            or manifest["quality_scope"] not in {"declared_nodata_only", "provider_quality"}
            or not isinstance(manifest["views"], list) or len(manifest["views"]) != 2):
        raise ValueError("Invalid geometry-only manifest and evidence declaration")
    if any(not isinstance(spec, dict) for spec in manifest["views"]):
        raise ValueError("Each view specification must be an object")
    provider_quality = manifest["quality_scope"] == "provider_quality"
    if provider_quality and any(
            not set(spec.get("required_quality_layers") or []) - {"declared_nodata"}
            for spec in manifest["views"]):
        raise ValueError("Provider QA scope requires explicit product quality layers")
    views = [read_native_window(root, spec) for spec in manifest["views"]]
    return raw, manifest, views, provider_quality


def run(manifest_path, root):
    raw, manifest, views, provider_quality = load_views(manifest_path, root)
    geometry = assess_pair(*views, manifest["comparison"], provider_quality=provider_quality)
    return {"protocol_id": manifest["protocol_id"], "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "evidence_kind": manifest["evidence_kind"], "quality_scope": manifest["quality_scope"],
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                            "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__},
            "inputs": [view.receipt for view in views], "geometry": geometry,
            "label_reads": 0, "query_reads": 0, "optimizer_updates": 0,
            "scoring_status": "not_run_geometry_only"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Read-only authorized local window directory.")
    args = parser.parse_args()
    try:
        receipt = run(args.manifest, args.root)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"Geometry input rejected: {error}\n")
    print(json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
