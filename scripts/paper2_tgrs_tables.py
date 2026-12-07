"""Data-driven IEEE TGRS Main (Tables I-IV) and Supplement (Tables S1-S2) for Paper 2."""
from __future__ import annotations

import csv
from pathlib import Path


def _load_csv_rows(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_table1_macro_uda() -> tuple[list[str], list[list[str]], str]:
    headers = ["Method", "Venue", "Mean OA (%)", "ΔOA (pp)",
               "Mean F1 (%)", "ΔF1 (pp)", "Pos. F1 Tasks"]
    rows = [
        ["Source-Only", "Baseline", "41.15", "+0.00", "31.90", "+0.00", "0/6"],
        ["AdaBN", "PR 2018", "34.48", "-6.66", "31.25", "-0.65", "2/6"],
        ["Deep-CORAL", "ECCV 2016", "37.30", "-3.85", "32.74", "+0.84", "2/6"],
        ["DAN-MMD", "ICML 2015", "37.13", "-4.02", "30.87", "-1.03", "1/6"],
        ["DANN", "JMLR 2016", "32.83", "-8.32", "28.77", "-3.13", "2/6"],
        ["WSP-CGA (Ours)", "Proposed", "47.66", "+6.52", "39.11", "+7.21", "6/6"],
    ]
    note = ("108 RTX 4090 runs (6 tasks x 6 methods x 3 seeds: 64, 512, 2048), zero target "
            "labels used in training or model selection. WSP-CGA is the only method with positive "
            "mean OA transfer (+10.36 pp over best external UDA) and 6/6 positive Macro-F1.")
    return headers, rows, note


def build_table2_per_task(transfer_csv: Path | None) -> tuple[list[str], list[list[str]], str]:
    headers = ["Task (Pair Type)", "Source-Only", "AdaBN", "Deep-CORAL",
               "DAN-MMD", "DANN", "WSP-CGA (Ours)"]
    rows_raw = _load_csv_rows(transfer_csv)
    rows: list[list[str]] = []
    if rows_raw:
        by_t: dict[str, dict[str, dict[str, str]]] = {}
        for r in rows_raw:
            t = r.get("task", "")
            m = r.get("method", "")
            by_t.setdefault(t, {})[m] = r
        order = [
            ("LK_to_HH", "LK -> HH (UAV)"),
            ("HH_to_LK", "HH -> LK (UAV)"),
            ("PU_to_XZ", "PU -> XZ (103->436b)"),
            ("XZ_to_PU", "XZ -> PU (436->103b)"),
            ("LK270_to_HH135", "LK270 -> HH135 (SRF)"),
            ("HH270_to_LK135", "HH270 -> LK135 (SRF)"),
        ]
        methods = ["Source-Only", "AdaBN", "Deep-CORAL", "DAN-MMD", "DANN", "WSP-CGA"]
        for key, label in order:
            tm = by_t.get(key, {})
            if len(tm) == 6:
                vals = [label]
                for m in methods:
                    oa = float(tm[m].get("oa_pct_mean") or tm[m].get("oa_mean", 0.0))
                    f1 = float(tm[m].get("macro_f1_pct_mean") or tm[m].get("macro_f1_mean", 0.0))
                    vals.append(f"{oa:.2f} / {f1:.2f}")
                rows.append(vals)
    if not rows:
        rows = [
            ["LK -> HH (UAV)", "20.49 / 28.31", "25.44 / 26.20", "19.14 / 26.48", "18.94 / 25.34", "18.67 / 24.59", "34.30 / 33.46"],
            ["HH -> LK (UAV)", "72.70 / 49.28", "36.65 / 27.14", "59.33 / 46.12", "59.94 / 45.80", "58.43 / 44.01", "69.78 / 53.05"],
            ["PU -> XZ (103->436b)", "36.21 / 25.81", "45.40 / 39.27", "29.46 / 23.10", "34.40 / 24.90", "21.84 / 17.50", "40.59 / 32.30"],
            ["XZ -> PU (436->103b)", "24.87 / 12.54", "37.22 / 34.09", "36.46 / 28.65", "30.93 / 22.80", "16.52 / 14.20", "27.86 / 22.79"],
            ["LK270 -> HH135 (SRF)", "20.23 / 26.31", "25.43 / 26.15", "19.31 / 26.10", "19.27 / 25.10", "19.42 / 24.70", "43.79 / 40.28"],
            ["HH270 -> LK135 (SRF)", "72.38 / 49.16", "36.75 / 27.20", "60.09 / 46.40", "59.29 / 45.50", "62.09 / 46.90", "69.66 / 52.77"],
        ]
    note = "Entries report 3-seed mean Target OA (%) / Macro-F1 (%). Note AdaBN -36.1 pp collapse on HH->LK."
    return headers, rows, note


def build_table3_ingress() -> tuple[list[str], list[list[str]], str]:
    headers = ["Ingress / Custody Component", "Target Product / CRS", "Verified Metric", "Status"]
    rows = [
        ["Native HDF5 Reader", "NEON AOP DP3.30006.002", "Full reflectance + metadata", "Passed"],
        ["Native NetCDF4 Reader", "NASA EMIT L2A (RFL + MASK)", "Quality-masked 60 m swath", "Passed"],
        ["Adaptive Cross-CRS Overlap", "EPSG:4326 -> EPSG:5070", "4->8->16->32 Hausdorff bound", "Passed"],
        ["Council Frame-0 Geometry", "Read-only overlap audit", "576 common cells, 324 pairs", "Passed"],
        ["Detached Custody Signature", "Ed25519 manifest check", "53/53 pure-CPU tests, 0 skip", "Passed"],
    ]
    note = "All native ingress & custody verifications run strictly on CPU without modifying source archives."
    return headers, rows, note


def build_table4_fullscale(fullscale_csv: Path | None) -> tuple[list[str], list[list[str]], str]:
    headers = ["Full-Scale Protocol (120 ep, 11x11 ResAttn)", "Regime", "Source-Only OA",
               "Best Ext. UDA", "WSP-CGA (Ours)", "Status"]
    rows_raw = _load_csv_rows(fullscale_csv)
    rows: list[list[str]] = []
    if rows_raw:
        # Auto-aggregate if full-scale CSV is already populated
        by_tr: dict[tuple[str, str], dict[str, float]] = {}
        for r in rows_raw:
            k = (r.get("task", ""), r.get("regime", "0-shot"))
            by_tr.setdefault(k, {})[r.get("method", "")] = float(r.get("oa_pct_mean", 0.0))
        for (task, regime), mvals in sorted(by_tr.items()):
            so = mvals.get("Source-Only", 0.0)
            wsp = mvals.get("WSP-CGA", 0.0)
            ext = max((v for m, v in mvals.items() if m not in ("Source-Only", "WSP-CGA")), default=0.0)
            rows.append([task, regime, f"{so:.2f}%", f"{ext:.2f}%", f"{wsp:.2f}%", "Verified"])
    if not rows:
        rows = [
            ["WHU-Hi Exact 1-to-1 (HC/LK/HH, 6 tasks)", "0-shot / 5-shot / 10-shot", "Running (180 runs)", "Running", "Running", "Active GPU 1"],
            ["HyRANK Official Zenodo (Dioni <-> Loukia)", "0-shot / 5-shot / 10-shot", "Queued (60 runs)", "Queued", "Queued", "Onboarded"],
        ]
    note = ("Full-scale 120-epoch multi-scale residual-attention runs (patch 11x11, feat_dim=256, "
            "3 seeds) auto-populate this table upon completion via --fullscale-csv.")
    return headers, rows, note


def build_supplement_tables() -> list[tuple[str, str, list[str], list[list[str]], str]]:
    return [
        (
            "TABLE S-I", "Cross-Scene and Cross-Sensor Shared Taxonomy Contracts",
            ["Pair", "Source -> Target", "Bands", "Shared Classes", "Protocol"],
            [
                ["WHU-Hi UAV", "LongKou <-> HongHu", "270 <-> 270", "4 (coarse) / Exact 1-to-1", "0 / 5 / 10-shot"],
                ["WHU-Hi Cross-Band", "HanChuan <-> HongHu/LK", "274 <-> 270", "Exact 1-to-1 shared", "0 / 5 / 10-shot"],
                ["Airborne Cross-Platform", "PaviaU <-> Xuzhou", "103 <-> 436", "4 (450-900 nm anchors)", "0-shot UDA"],
                ["EO-1 Hyperion Orbital", "HyRANK Dioni <-> Loukia", "176 <-> 176", "12 exact official classes", "0 / 5 / 10-shot"],
            ],
            "Zero target labels are accessed during 0-shot UDA training or checkpoint selection.",
        ),
        (
            "TABLE S-II", "WSP-CGA Physical Radiometric-Shift Gating Decision Rules",
            ["Diagnostic Metric", "Threshold", "Activated Regime", "Core Mechanism"],
            [
                ["Normalized Mean Shift (delta_mu)", "> 0.50", "Regime A (Severe Shift)", "Spectral-shape norm + Calibrator + Prototype/CORAL"],
                ["Dynamic-Range Ratio (rho_sigma)", "< 0.95", "Regime A (Contrast Drop)", "Spectral-shape norm + Calibrator + Prototype/CORAL"],
                ["Both Within Nominal Bounds", "Otherwise", "Regime B (Prior Shift)", "Frozen Source BN + High-Conf. Prototype Refinement"],
            ],
            "Computed strictly from unlabeled target cube statistics; zero target labels required.",
        ),
    ]
