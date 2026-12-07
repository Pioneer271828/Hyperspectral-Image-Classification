"""Build IEEE TGRS two-column Main (.docx) and Supplementary Material (.docx) for Paper 2."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docx import Document

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from paper2_tgrs_docx_utils import (  # noqa: E402
    add_body_paragraph,
    add_figure,
    add_ieee_table,
    add_omml_equation,
    add_references,
    add_section_heading,
    add_subsection_heading,
    add_title_block,
    configure_document,
    m_frac,
    m_r,
    m_sub,
    m_sup,
    switch_columns,
)
from paper2_tgrs_sections import (  # noqa: E402
    ABSTRACT,
    AFFILIATION,
    AUTHORS,
    KEYWORDS,
    REFERENCES,
    SECTIONS,
    TITLE,
)
from paper2_tgrs_tables import (  # noqa: E402
    build_supplement_tables,
    build_table1_macro_uda,
    build_table2_per_task,
    build_table3_ingress,
    build_table4_fullscale,
)


def _method_equations() -> list[tuple[str, str]]:
    eq1 = (
        m_sub(m_r("d"), m_r("H")) + m_r("(T(P_m),T(P_2m)) ≤ ")
        + m_sub(m_r("ε"), m_r("CRS")) + m_r(", m∈{4,8,16,32}")
    )
    eq2 = (
        m_sub(m_r("W"), m_r("k,b")) + m_r(" = ")
        + m_frac(
            m_r("exp(-Δ") + m_sup(m_r("k,b"), m_r("2")) + m_r("/2σ²)"),
            m_r("Σ_j exp(-Δ") + m_sup(m_r("k,j"), m_r("2")) + m_r("/2σ²)"),
        )
    )
    eq3 = (
        m_sub(m_r("δ"), m_r("μ")) + m_r(" = ")
        + m_frac(m_r("‖μ_s - μ_t‖₁"), m_sub(m_r("σ"), m_r("s")))
        + m_r(",  ") + m_sub(m_r("ρ"), m_r("σ")) + m_r(" = ")
        + m_frac(m_sub(m_r("σ"), m_r("t")), m_sub(m_r("σ"), m_r("s")))
    )
    eq4 = (
        m_sub(m_r("L"), m_r("WSP")) + m_r(" = ")
        + m_sub(m_r("L"), m_r("CE")) + m_r(" + ")
        + m_sub(m_r("λ"), m_r("p")) + m_sub(m_r("L"), m_r("p")) + m_r(" + ")
        + m_sub(m_r("λ"), m_r("c")) + m_sub(m_r("L"), m_r("c")) + m_r(" + ")
        + m_sub(m_r("λ"), m_r("d")) + m_sub(m_r("L"), m_r("d"))
    )
    return [(eq1, "1"), (eq2, "2"), (eq3, "3"), (eq4, "4")]


def build_main_docx(out_path: Path, figures_dir: Path | None,
                    transfer_csv: Path | None, fullscale_csv: Path | None) -> dict[str, int]:
    doc = Document()
    configure_document(doc, "IEEE TRANSACTIONS ON GEOSCIENCE AND REMOTE SENSING — MANUSCRIPT")
    add_title_block(doc, TITLE, AUTHORS, AFFILIATION, ABSTRACT, KEYWORDS)
    switch_columns(doc, cols=2)

    eq_count, fig_count, tbl_count = 0, 0, 0
    eqs = _method_equations()

    def _wide_table(label: str, cap: str, hdrs, rows, widths, note: str) -> None:
        nonlocal tbl_count
        switch_columns(doc, cols=1)
        add_ieee_table(doc, label, cap, hdrs, rows, col_widths_in=widths, font_pt=7.5, note=note)
        switch_columns(doc, cols=2)
        tbl_count += 1

    def _wide_figure(fname: str, num: int, cap: str, width_in: float = 6.90) -> None:
        nonlocal fig_count
        if figures_dir and (figures_dir / fname).exists():
            switch_columns(doc, cols=1)
            add_figure(doc, figures_dir / fname, num, cap, width_in=width_in)
            switch_columns(doc, cols=2)
            fig_count += 1

    for sec_title, blocks in SECTIONS.items():
        add_section_heading(doc, sec_title)
        for sub_title, paras in blocks:
            if sub_title:
                add_subsection_heading(doc, sub_title)
            for p_idx, text in enumerate(paras):
                add_body_paragraph(doc, text, first_indent=(p_idx > 0 or sub_title is None))
            if sub_title == "A. Native Multi-Sensor Product Ingress and Adaptive Cross-CRS Overlap":
                add_omml_equation(doc, eqs[0][0], eqs[0][1])
                eq_count += 1
                _wide_figure(
                    "Fig1_Paper2_Ingress_and_WSP_CGA.png", 1,
                    "End-to-end Paper 2 framework unifying native NEON/EMIT product ingress, "
                    "adaptive Hausdorff cross-CRS overlap, and Radiometric-Shift-Gated WSP-CGA.",
                )
            elif sub_title == "B. Continuous Wavelength Anchor Projection":
                add_omml_equation(doc, eqs[1][0], eqs[1][1])
                eq_count += 1
            elif sub_title == "C. Radiometric-Shift-Gated WSP-CGA":
                add_omml_equation(doc, eqs[2][0], eqs[2][1])
                add_omml_equation(doc, eqs[3][0], eqs[3][1])
                eq_count += 2
            elif sub_title == "A. Six-Task Unsupervised Transfer Comparison and Negative-Transfer Diagnosis":
                h1, r1, n1 = build_table1_macro_uda()
                _wide_table("TABLE I", "Six-Task Macro Unsupervised Transfer Summary (108 RTX 4090 Runs, Zero Target Labels)",
                            h1, r1, [1.55, 0.90, 0.95, 0.85, 0.95, 0.85, 1.10], n1)
                h2, r2, n2 = build_table2_per_task(transfer_csv)
                _wide_table("TABLE II", "Per-Task Target OA (%) / Macro-F1 (%) Across Six Cross-Scene & Cross-Sensor Transfers",
                            h2, r2, [1.45, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95], n2)
                _wide_figure(
                    "Fig2_Paper2_UDA_Comparison.png", 2,
                    "Six-method comparison across six heterogeneous HSI transfer tasks illustrating "
                    "AdaBN/DANN negative-transfer collapse vs. WSP-CGA positive mean OA and 6/6 Macro-F1 gains.",
                )
            elif sub_title == "B. Native Ingress Custody and Full-Scale Extension Status":
                h3, r3, n3 = build_table3_ingress()
                _wide_table("TABLE III", "Native NEON AOP / NASA EMIT Product Ingress and Ed25519 Custody Verification",
                            h3, r3, [2.05, 1.95, 2.25, 0.90], n3)
                h4, r4, n4 = build_table4_fullscale(fullscale_csv)
                _wide_table("TABLE IV", "Full-Scale 120-Epoch Exact-Taxonomy and HyRANK (Dioni <-> Loukia) Protocol Status",
                            h4, r4, [2.25, 1.25, 0.95, 0.90, 0.95, 0.85], n4)
                _wide_figure(
                    "Fig3_Paper2_Radiometric_Gate.png", 3,
                    "Label-free radiometric-shift gating diagnostics separating Regime A (severe "
                    "radiometric/SRF shift) from Regime B (asymmetric class-prior shift).",
                )

    add_section_heading(doc, "REFERENCES")
    add_references(doc, REFERENCES)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return {"tables": tbl_count, "figures": fig_count, "equations": eq_count, "references": len(REFERENCES)}


def build_supplement_docx(out_path: Path) -> dict[str, int]:
    doc = Document()
    configure_document(doc, "SUPPLEMENTARY MATERIAL — CROSS-SENSOR HSI ADAPTATION & INGRESS")
    add_title_block(
        doc,
        "Supplementary Material: " + TITLE,
        AUTHORS,
        AFFILIATION,
        "This supplementary document details the cross-sensor shared taxonomy contracts, "
        "label-free radiometric-shift gating rules, and reproducibility verification protocols.",
        KEYWORDS,
    )
    sup_tables = build_supplement_tables()
    for idx, (label, cap, hdrs, rows, note) in enumerate(sup_tables, start=1):
        add_section_heading(doc, f"SECTION S-{idx}: {cap}")
        col_w = [7.15 / len(hdrs)] * len(hdrs)
        add_ieee_table(doc, label, cap, hdrs, rows, col_widths_in=col_w, font_pt=7.5, note=note)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return {"tables": len(sup_tables)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-dir", type=Path, default=None)
    ap.add_argument("--out-main", type=Path, required=True)
    ap.add_argument("--out-supp", type=Path, required=True)
    ap.add_argument("--transfer-csv", type=Path, default=None)
    ap.add_argument("--fullscale-csv", type=Path, default=None)
    ap.add_argument("--summary-json", type=Path, default=None)
    args = ap.parse_args()

    main_stats = build_main_docx(args.out_main, args.figures_dir, args.transfer_csv, args.fullscale_csv)
    supp_stats = build_supplement_docx(args.out_supp)
    summary = {"main": main_stats, "supplement": supp_stats,
               "out_main": str(args.out_main), "out_supp": str(args.out_supp)}
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
