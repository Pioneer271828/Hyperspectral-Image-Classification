"""Materialize the fixed CC0 Council B frame-0 window without opening any labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import numpy as np
import rasterio
from rasterio import Affine


DOI = "10.18739/A20K26C44"
NODE = "https://arcticdata.io/metacat/d1/mn/v2"
DATE = "2019-09-26"
CRS = "EPSG:32603"
UNIT = "1"
NODATA = -10000
SIDE = 32
WORKER_COUNT = 4
TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class Scene:
    group: str
    header_uuid: str
    header_bytes: int
    header_sha256: str
    raster_uuid: str
    raster_bytes: int
    published_raster_sha256: str
    native_shape: tuple
    bands: int
    native_transform: tuple
    origin: tuple
    indices: tuple
    wavelengths_nm: tuple

    @property
    def product(self):
        return f"CouncilB_{self.group}_raw_0_rd_rf_or"


SCENES = (
    Scene(
        "VNIR", "be4c224b-8144-47ed-a9fa-9fbf208490e3", 2928,
        "cd0539356642b99efa6bcfbbd166b885d6fe87cd5524be404643a803b7376f5e",
        "340d401c-6015-4a12-937f-4104a18675d8", 1967565600,
        "07f86d383a83f2e564f3fd5462c02c439d0440e93e42e043868c0e080452fc22",
        (1800, 1001), 273, (0.06524911, 0, 561369.468, 0, -0.06524911, 7191606.448),
        (849, 452), (238, 249, 261), (925.148, 949.48, 976.023),
    ),
    Scene(
        "SWIR", "979515a4-bf9c-4099-aa82-38c0d00658e5", 2900,
        "8d0737d262a426301c15fbdfd013319460cfb7ba420b0aeceb51cf01d470c06b",
        "5f62c757-1b58-44c5-8401-85df56ed219e", 1854203400,
        "fec110eed94855530b18f18f2aceb1c5fb0f5a28cc35d3713ac94229daeef506",
        (1743, 985), 270, (0.06839014, 0, 561367.802, 0, -0.06839014, 7191605.136),
        (790, 455), (4, 9, 13), (922.904, 952.811, 976.736),
    ),
)


def endpoint(kind, uuid):
    return f"{NODE}/{kind}/{quote('urn:uuid:' + uuid, safe='')}"


def request_object(url):
    return Request(url, headers={"Accept-Encoding": "identity"})


def check_response(response, request, status):
    if response.status != status or response.geturl() != request.full_url:
        raise ValueError(f"unexpected HTTP status or object redirect for {request.full_url}")
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ValueError(f"unexpected content encoding for {request.full_url}")


def system_metadata(uuid):
    request = request_object(endpoint("meta", uuid))
    with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        check_response(response, request, 200)
        contents = response.read(16385)
    if len(contents) > 16384:
        raise ValueError("system metadata exceeded its byte limit")
    root = ElementTree.fromstring(contents)
    for entry in root.iter():
        entry.tag = entry.tag.rsplit("}", 1)[-1]
    checksum = root.find("checksum")
    if root.findtext("identifier") != f"urn:uuid:{uuid}" or checksum is None:
        raise ValueError("system metadata object identity or checksum missing")
    if checksum.attrib.get("algorithm", "").lower().replace("-", "") != "sha256":
        raise ValueError("system metadata does not provide SHA-256")
    if not any(rule.findtext("subject") == "public"
               and "read" in [permission.text for permission in rule.findall("permission")]
               for rule in root.findall("./accessPolicy/allow")):
        raise ValueError("published object has no public read grant")
    return {
        "url": request.full_url, "status": 200, "metadata_bytes": len(contents),
        "metadata_sha256": sha256(contents).hexdigest(), "object_bytes": int(root.findtext("size")),
        "published_sha256": checksum.text, "published_filename": root.findtext("fileName"),
        "serial_version": root.findtext("serialVersion"),
    }


def check_header(scene, path):
    request = request_object(endpoint("object", scene.header_uuid))
    with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        check_response(response, request, 200)
        contents = response.read(scene.header_bytes + 1)
    if len(contents) != scene.header_bytes or sha256(contents).hexdigest() != scene.header_sha256:
        raise ValueError(f"ENVI header identity changed for {scene.product}")
    header = contents.decode("ascii")
    if header.splitlines()[0].strip() != "ENVI":
        raise ValueError(f"invalid ENVI header for {scene.product}")
    fields = {name.strip().lower(): value.strip() for name, value in re.findall(
        r"^([^\r\n=]+?)\s*=\s*(\{[^}]*\}|[^\r\n]+)", header, re.MULTILINE)}
    rows = int(fields["lines"])
    cols = int(fields["samples"])
    bands = int(fields["bands"])
    if (rows, cols, bands) != (*scene.native_shape, scene.bands):
        raise ValueError(f"changed ENVI dimensions for {scene.product}")
    if (fields["interleave"].lower(), fields["data type"], fields["byte order"],
            fields["header offset"], fields["wavelength units"].lower()) != ("bip", "4", "0", "0", "nm"):
        raise ValueError(f"unexpected ENVI packing or wavelength unit for {scene.product}")
    if rows * cols * bands * np.dtype("<f4").itemsize != scene.raster_bytes:
        raise ValueError(f"inconsistent header and published payload size for {scene.product}")
    if float(fields["data ignore value"]) != NODATA or "reflectance scale factor" in fields:
        raise ValueError(f"changed source NoData or scale convention for {scene.product}")
    wavelengths = tuple(float(value) for value in fields["wavelength"].strip("{}").split(","))
    if len(wavelengths) != bands or tuple(wavelengths[i] for i in scene.indices) != scene.wavelengths_nm:
        raise ValueError(f"invalid wavelengths or changed selected bands for {scene.product}")
    transform = check_gdal_grid(path, fields["map info"], scene.native_transform)
    return transform, {
        "url": request.full_url, "status": 200, "bytes": len(contents), "sha256": scene.header_sha256,
        "interleave": "bip", "dtype": "<f4", "header_offset": 0, "wavelength_unit": "nm",
        "native_shape": [rows, cols, bands], "native_transform": tuple(transform)[:6],
        "native_map_info": fields["map info"], "crs": CRS, "data_ignore_value": NODATA,
    }


def check_gdal_grid(path, map_info, expected):
    # GDAL interprets the original map-info tie point in a tiny ENVI anchor fixture.
    path.write_bytes(bytes(16))
    path.with_suffix(".hdr").write_text(
        "ENVI\nsamples = 2\nlines = 2\nbands = 1\nheader offset = 0\n"
        "file type = ENVI Standard\ndata type = 4\ninterleave = bip\nbyte order = 0\n"
        f"map info = {map_info}\n", encoding="ascii")
    with rasterio.open(path) as fixture:
        if fixture.crs is None or fixture.crs.to_string() != CRS:
            raise ValueError("ENVI source CRS did not round trip through GDAL")
        if not fixture.transform.almost_equals(Affine(*expected), precision=1e-10):
            raise ValueError("ENVI map-info tie point differs from the frozen GDAL corner convention")
        return fixture.transform


def read_row(scene, row):
    _, ncols = scene.native_shape
    col = scene.origin[1]
    first = (row * ncols + col) * scene.bands * np.dtype("<f4").itemsize
    length = SIDE * scene.bands * np.dtype("<f4").itemsize
    last = first + length - 1
    if last >= scene.raster_bytes:
        raise ValueError(f"computed range is outside {scene.product}")
    request = request_object(endpoint("object", scene.raster_uuid))
    request.add_header("Range", f"bytes={first}-{last}")
    with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        check_response(response, request, 206)
        actual = response.headers.get("Content-Range")
        if actual not in (f"bytes {first}-{last}/*", f"bytes {first}-{last}/{scene.raster_bytes}"):
            raise ValueError(f"mismatched Content-Range for {scene.product} row {row}")
        if response.headers.get("Content-Length") != str(length):
            raise ValueError(f"mismatched Content-Length for {scene.product} row {row}")
        contents = response.read(length + 1)
    if len(contents) != length:
        raise ValueError(f"short or oversized range read for {scene.product} row {row}")
    return contents, {"row": row, "status": 206, "content_range": actual, "bytes": len(contents)}


def file_identity(path):
    return {"path": path.name, "bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes()).hexdigest()}


def write_window(scene, directory, readers):
    native_transform, header_receipt = check_header(scene, directory / f"{scene.group}_anchor")
    source = system_metadata(scene.raster_uuid)
    if (source["object_bytes"], source["published_sha256"], source["published_filename"]) != (
            scene.raster_bytes, scene.published_raster_sha256, scene.product):
        raise ValueError(f"published native object identity changed for {scene.product}")
    row0, col0 = scene.origin
    height, width = scene.native_shape
    if min(row0, col0) < 0 or row0 + SIDE > height or col0 + SIDE > width:
        raise ValueError(f"frozen window is out of bounds for {scene.product}")

    full_window = bytearray()
    ranges = []
    for contents, row_info in readers.map(lambda row: read_row(scene, row), range(row0, row0 + SIDE)):
        full_window.extend(contents)
        ranges.append(row_info)
    raw = np.frombuffer(full_window, dtype="<f4").reshape(SIDE, SIDE, scene.bands)
    reflectance = np.moveaxis(raw[:, :, scene.indices], -1, 0)
    if not np.isfinite(reflectance).all():
        raise ValueError(f"non-finite selected pixel content in {scene.product}")
    valid = np.all(reflectance != NODATA, axis=0)

    transform = native_transform * Affine.translation(col0, row0)
    common = {
        "driver": "GTiff", "height": SIDE, "width": SIDE, "crs": CRS, "transform": transform,
        "tiled": True, "blockxsize": 16, "blockysize": 16, "compress": "deflate",
    }
    image = directory / f"{scene.group.lower()}_reflectance.tif"
    with rasterio.open(image, "w", count=len(scene.indices), dtype="float32", nodata=NODATA, **common) as ds:
        ds.write(reflectance)
        for band, (native_index, wavelength) in enumerate(zip(scene.indices, scene.wavelengths_nm), 1):
            ds.set_band_description(band, f"{wavelength} nm")
            ds.set_band_unit(band, UNIT)
            ds.update_tags(band, native_band_index=native_index, wavelength_nm=wavelength)

    quality = directory / f"{scene.group.lower()}_declared_nodata.tif"
    with rasterio.open(quality, "w", count=1, dtype="uint8", **common) as ds:
        ds.write(valid.astype(np.uint8), 1)
        ds.set_band_description(1, "1 if all selected bands differ from the published ENVI NoData value")

    view = {
        "sensor": f"Headwall {scene.group}", "product": scene.product, "scene_id": scene.product,
        "acquired_utc": DATE + "T00:00:00Z", "acquisition_precision": "day", "grid": {
            "crs": CRS, "transform": tuple(transform)[:6], "shape": [SIDE, SIDE],
        }, "window": [0, 0, SIDE, SIDE], "reflectance_unit": UNIT,
        "reflectance": [{
            **file_identity(image), "bands": [1, 2, 3], "scale": [1, 1, 1],
            "offset": [0, 0, 0], "nodata": [NODATA] * 3, "dtype": "float32",
        }], "wavelengths_nm": scene.wavelengths_nm, "good_bands": [True] * 3, "fwhm_nm": None,
        "quality": [{
            **file_identity(quality), "name": "declared_nodata",
            "band": 1, "nodata": None, "allowed_values": [1], "dtype": "uint8",
        }], "required_quality_layers": ["declared_nodata"],
        "native_shape": scene.native_shape, "native_origin": scene.origin,
    }
    receipt = {
        "product": scene.product, "header": header_receipt, "source": source,
        "native_object_url": endpoint("object", scene.raster_uuid),
        "payload_bytes": len(full_window), "bip_window_sha256": sha256(full_window).hexdigest(),
        "ranges": ranges, "zero_based_source_bands": scene.indices, "wavelengths_nm": scene.wavelengths_nm,
        "native_origin": scene.origin, "native_window_shape": [SIDE, SIDE], "valid_nodata_count": int(valid.sum()),
    }
    return view, receipt


def run(output):
    output = output.resolve()
    if output.parent != Path("/dev/shm"):
        raise ValueError("output must be a new direct child of /dev/shm")
    output.mkdir(exist_ok=False)
    with TemporaryDirectory(dir=output, prefix=".stage-") as temporary:
        directory = Path(temporary)
        with ThreadPoolExecutor(max_workers=WORKER_COUNT) as readers:
            inputs = [write_window(scene, directory, readers) for scene in SCENES]
        views, sources = zip(*inputs)
        manifest = {
            "schema_version": 1, "protocol_id": "council-frame0-geometry-v1",
            "evidence_kind": "public_observation", "quality_scope": "declared_nodata_only", "views": views,
            "comparison": {
                "grid": {"crs": CRS, "transform": [0.07, 0, 561399.16, 0, -0.07, 7191550.84],
                         "shape": [24, 24]},
                "max_day_gap": 0, "max_center_error_px": 0.5, "window_side": 7,
                "registration": {
                    "centers_nm": [925, 950, 975], "max_band_delta_nm": 4, "search_radius_px": 3,
                    "tolerance_px": 1, "minimum_overlap": 64, "minimum_score": 0.4, "peak_margin": 0.02,
                },
            },
        }
        receipt = {
            "dataset_doi": DOI,
            "metadata": f"{NODE}/object/{quote('doi:' + DOI, safe='')}",
            "paper_doi": "10.1002/gdj3.133", "license": "CC0-1.0",
            "data_use": "same-flight distinct scanner geometry diagnostic",
            "acquisition_date": DATE, "time_precision": "day",
            "utc_timestamp_note": "Midnight Z is a nominal date placeholder. Exact timing is unbound.",
            "reflectance_unit": "1",
            "reflectance_unit_basis": "Publisher paper section 3.2 defines empirical-line reflectance as a ratio.",
            "quality_scope": "declared_nodata_only",
            "quality_limitation": "ENVI declares NoData. No original-validity or interpolation QA raster was supplied.",
            "good_bands_scope": "Selected for geometry diagnostics only. Section 4.1 excludes VNIR >900 nm in radiometric validation.",
            "source_receipts": sources,
            "payload_bytes": sum(source["payload_bytes"] for source in sources),
            "labels_read": 0, "query": 0, "training": 0,
        }
        for name in ("reflectance", "quality"):
            for view in views:
                filename = view[name][0]["path"]
                (directory / filename).rename(output / filename)
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)

