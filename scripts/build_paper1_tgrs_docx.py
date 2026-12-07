"""Build IEEE TGRS two-column Main (.docx) and Supplementary Material (.docx) for Paper 1."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docx import Document

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from paper1_tgrs_docx_utils import (  # noqa: E402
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
from paper1_tgrs_sections import (  # noqa: E402
    ABSTRACT,
    AFFILIATION,
    AUTHORS,
    KEYWORDS,
    REFERENCES,
    SECTIONS,
    TITLE,
)
from paper1_tgrs_tables import (  # noqa: E402
    build_supplement_tables,
    build_table1_internal_test,
    build_table2_sota,
    build_table3_spatial_disjoint,
    build_table4_tail_anneal,
    build_table5_deployment,
    build_table6_structural_ablations,
    build_table7_honghu_hard_classes,
)


def _method_equations() -> list[tuple[str, str]]:
    eq1 = (
        m_sub(m_r("Z"), m_r("0")) + m_r(" = ") + m_sub(m_r("Phi"), m_r("s"))
        + m_r("(X) = Norm(") + m_sub(m_r("Conv1D"), m_r("w")) + m_r("(X))")
    )
    eq2 = (
        m_sub(m_r("R"), m_r("reg")) + m_r(" = Q · GCN(")
        + m_r("Â, ") + m_sup(m_r("Q"), m_r("T")) + m_sub(m_r("Z"), m_r("0")) + m_r(")")
    )
    eq3 = (
        m_r("Y_hat = ") + m_sub(m_r("R"), m_r("reg")) + m_r(" + ")
        + m_r("α · tanh(") + m_sub(m_r("R"), m_r("pix")) + m_r(")")
    )
    eq4 = (
        m_sub(m_r("η"), m_r("t")) + m_r(" = ") + m_sub(m_r("η"), m_r("min"))
        + m_r(" + ") + m_frac(m_sub(m_r("η"), m_r("0")) + m_r(" - ") + m_sub(m_r("η"), m_r("min")), m_r("2"))
        + m_r("(1 + cos(π · ") + m_frac(m_r("t - t_0"), m_r("T")) + m_r("))")
    )
    return [(eq1, "1"), (eq2, "2"), (eq3, "3"), (eq4, "4")]


def _fig_path(figures_dir: Path, fallback_dir: Path, name: str) -> Path | None:
    for d in (figures_dir, fallback_dir):
        p = d / name
        if p.exists():
            return p
    return None


def build_main_docx(out_path: Path, figures_dir: Path, fallback_dir: Path,
                    test_csv: Path | None, sota_csv: Path | None,
                    spatial_csv: Path | None, tail_json: Path | None,
                    per_class_csv: Path | None = None) -> dict[str, int]:
    doc = Document()
    configure_document(doc, "IEEE TRANSACTIONS ON GEOSCIENCE AND REMOTE SENSING — MANUSCRIPT")
    add_title_block(doc, TITLE, AUTHORS, AFFILIATION, ABSTRACT, KEYWORDS)
    switch_columns(doc, cols=2)

    eq_count = 0
    fig_count = 0
    tbl_count = 0

    def _wide_table(label: str, cap: str, hdrs, rows, widths, note: str) -> None:
        nonlocal tbl_count
        switch_columns(doc, cols=1)
        add_ieee_table(doc, label, cap, hdrs, rows, col_widths_in=widths, font_pt=7.6, note=note)
        switch_columns(doc, cols=2)
        tbl_count += 1

    def _wide_figure(fname: str, num: int, cap: str, width_in: float = 6.95) -> None:
        nonlocal fig_count
        p = _fig_path(figures_dir, fallback_dir, fname)
        if p is not None:
            switch_columns(doc, cols=1)
            add_figure(doc, p, num, cap, width_in=width_in)
            switch_columns(doc, cols=2)
            fig_count += 1

    eqs = _method_equations()
    for sec_title, blocks in SECTIONS.items():
        add_section_heading(doc, sec_title)
        for sub_title, paras in blocks:
            if sub_title:
                add_subsection_heading(doc, sub_title)
            for p_idx, text in enumerate(paras):
                add_body_paragraph(doc, text, first_indent=(p_idx > 0 or sub_title is None))
            if sub_title == "A. Variable-Channel Multi-Sensor Spectral Adapter":
                add_omml_equation(doc, eqs[0][0], eqs[0][1])
                eq_count += 1
                _wide_figure(
                    "Fig1_Architecture_Pipeline.png", 1,
                    "Overview of the unified multi-sensor region-residual classification framework "
                    "and hardware-verified RTX 4090 deployment pipeline (align-16 CUTLASS INT8, "
                    "frozen-graph replay, and in-process NVML telemetry).", 6.90,
                )
            elif sub_title == "B. Explicit Region-Residual Decomposition":
                add_omml_equation(doc, eqs[1][0], eqs[1][1])
                add_omml_equation(doc, eqs[2][0], eqs[2][1])
                eq_count += 2
            elif sub_title == "C. Training-Budget Scaling and Tail Cosine Annealing":
                add_omml_equation(doc, eqs[3][0], eqs[3][1])
                eq_count += 1
            elif sub_title == "A. Quantitative Comparison with Baselines and External SOTA":
                h1, r1, n1 = build_table1_internal_test(test_csv)
                _wide_table("TABLE I", "Unified Multi-Sensor Test Performance Across Three Benchmarks (1% Split, 3 Seeds)",
                            h1, r1, [2.15, 0.88, 0.88, 0.88, 0.88, 0.78, 0.75], n1)
                h2, r2, n2 = build_table2_sota(sota_csv)
                _wide_table("TABLE II", "Same-Protocol Comparison Against Six External SOTA Classifiers on RTX 4090",
                            h2, r2, [1.80, 0.62, 0.82, 0.82, 0.98, 0.68, 1.48], n2)
            elif sub_title == "B. Spatial-Disjoint Generalization and Tail Annealing Dynamics":
                h3, r3, n3 = build_table3_spatial_disjoint(spatial_csv)
                _wide_table("TABLE III", "Strict Spatial-Disjoint 3-Seed Evaluation (Baseline vs. Region-Residual)",
                            h3, r3, [1.10, 1.55, 0.92, 0.92, 0.96, 0.95, 0.80], n3)
                h4, r4, n4 = build_table4_tail_anneal(tail_json)
                _wide_table("TABLE IV", "Training-Budget Scaling and Tail Cosine Annealing Validation Dynamics",
                            h4, r4, [1.85, 0.98, 0.75, 1.35, 1.27, 1.00], n4)
                _wide_figure(
                    "Fig4_Continuation_and_Boundary_Stability.png", 4,
                    "Training continuation trajectory (steps 1503 to 2253) and boundary stability "
                    "on WHU-Hi-HongHu narrow crop classes under constant LR vs. tail cosine annealing.", 6.80,
                )
            elif sub_title == "C. Qualitative Classification Maps and Residual Mechanism Analysis":
                _wide_figure(
                    "Fig2_Classification_Maps.png", 2,
                    "Full-scene classification maps, zoomed boundary regions, and error-correction "
                    "difference maps across Pavia University, Xuzhou, and WHU-Hi-HongHu.", 6.95,
                )
                _wide_figure(
                    "Fig3_Residual_Mechanism_Heatmaps.png", 3,
                    "Spatial visualization of region-branch norm ||R_reg||, pixel-residual norm "
                    "||R_pix||, and boundary-activation ratio ||R_pix|| / ||R_reg|| confirming "
                    "selective pixel residual activation along superpixel boundaries.", 6.90,
                )
            elif sub_title == "D. End-to-End Hardware Deployment and Ablation Verification":
                h5, r5, n5 = build_table5_deployment()
                _wide_table("TABLE V", "Real NVIDIA RTX 4090 End-to-End Deployment and CUTLASS INT8 Verification",
                            h5, r5, [2.30, 0.72, 1.02, 0.92, 0.98, 1.26], n5)
                h6, r6, n6 = build_table6_structural_ablations()
                _wide_table("TABLE VI", "Opt-In Engineering Controls and Structural Invariant Ablations",
                            h6, r6, [1.95, 1.25, 2.35, 1.65], n6)
                _wide_figure(
                    "Fig5_Deployment_and_Pareto.png", 5,
                    "RTX 4090 end-to-end latency breakdown (NVML telemetry & frozen-graph replay) "
                    "and Accuracy vs. Full-Scene Latency Pareto frontier against six external SOTA baselines.", 6.90,
                )
            elif sub_title == "E. Per-Class Error Mechanism and Minority-Class Recovery":
                h7, r7, n7 = build_table7_honghu_hard_classes(per_class_csv)
                _wide_table("TABLE VII", "WHU-Hi-HongHu Ten Hardest Minority & Narrow-Strip Classes (Baseline vs. Final Locked)",
                            h7, r7, [1.85, 0.78, 0.78, 0.80, 0.80, 0.78, 1.36], n7)

    add_section_heading(doc, "REFERENCES")
    add_references(doc, REFERENCES)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return {"tables": tbl_count, "figures": fig_count, "equations": eq_count, "references": len(REFERENCES)}


def build_supplement_docx(out_path: Path, per_class_csv: Path | None, sota_csv: Path | None) -> dict[str, int]:
    doc = Document()
    configure_document(doc, "SUPPLEMENTARY MATERIAL — UNIFIED MULTI-SENSOR HSI CLASSIFICATION")
    add_title_block(
        doc,
        "Supplementary Material: " + TITLE,
        AUTHORS,
        AFFILIATION,
        "This supplementary document provides dataset split contracts, complete per-scene "
        "external SOTA metrics, 22-class WHU-Hi-HongHu per-class test accuracy breakdowns, "
        "and hardware deployment verification protocols accompanying the main manuscript.",
        KEYWORDS,
    )
    sup_tables = build_supplement_tables(per_class_csv, sota_csv)
    for idx, (label, cap, hdrs, rows, note) in enumerate(sup_tables, start=1):
        add_section_heading(doc, f"SECTION S-{idx}: {cap}")
        col_w = [7.15 / len(hdrs)] * len(hdrs)
        add_ieee_table(doc, label, cap, hdrs, rows, col_widths_in=col_w, font_pt=7.5, note=note)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return {"tables": len(sup_tables)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-dir", type=Path, required=True)
    ap.add_argument("--fallback-figures-dir", type=Path, required=True)
    ap.add_argument("--out-main", type=Path, required=True)
    ap.add_argument("--out-supp", type=Path, required=True)
    ap.add_argument("--test-csv", type=Path, default=None)
    ap.add_argument("--per-class-csv", type=Path, default=None)
    ap.add_argument("--sota-csv", type=Path, default=None)
    ap.add_argument("--spatial-csv", type=Path, default=None)
    ap.add_argument("--tail-json", type=Path, default=None)
    ap.add_argument("--summary-json", type=Path, default=None)
    args = ap.parse_args()

    main_stats = build_main_docx(
        args.out_main, args.figures_dir, args.fallback_figures_dir,
        args.test_csv, args.sota_csv, args.spatial_csv, args.tail_json,
        args.per_class_csv,
    )
    supp_stats = build_supplement_docx(args.out_supp, args.per_class_csv, args.sota_csv)
    summary = {"main": main_stats, "supplement": supp_stats,
               "out_main": str(args.out_main), "out_supp": str(args.out_supp)}
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
