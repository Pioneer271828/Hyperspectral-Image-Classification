"""IEEE TGRS two-column Word (.docx) utilities for Paper 2 (with explicit tblW for LibreOffice)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _set_font(run, size_pt: float, bold: bool = False, italic: bool = False,
              color: RGBColor | None = None, name: str = "Times New Roman") -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def set_section_columns(section, cols: int = 2, space_in: float = 0.25) -> None:
    sect_pr = section._sectPr
    for child in list(sect_pr):
        if child.tag == qn("w:cols"):
            sect_pr.remove(child)
    cols_el = OxmlElement("w:cols")
    cols_el.set(qn("w:num"), str(cols))
    cols_el.set(qn("w:space"), str(int(round(space_in * 1440))))
    cols_el.set(qn("w:equalWidth"), "1")
    sect_pr.append(cols_el)


def _apply_margins(section) -> None:
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.70)
    section.bottom_margin = Inches(0.70)
    section.left_margin = Inches(0.62)
    section.right_margin = Inches(0.62)
    section.header_distance = Inches(0.35)
    section.footer_distance = Inches(0.35)


def configure_document(doc: Document, running_header: str) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.5)
    normal.paragraph_format.line_spacing = 1.06
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(2)
    sec = doc.sections[0]
    _apply_margins(sec)
    set_section_columns(sec, cols=1)
    sec.different_first_page_header_footer = True
    hdr_p = sec.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _set_font(hdr_p.add_run(running_header), 8.0, italic=True, color=RGBColor(0x55, 0x55, 0x55))
    ftr_p = sec.footer.paragraphs[0]
    ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ftr_p._p.append(parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>'))


def switch_columns(doc: Document, cols: int = 2, space_in: float = 0.25) -> None:
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    _apply_margins(sec)
    sec.header.is_linked_to_previous = True
    sec.footer.is_linked_to_previous = True
    set_section_columns(sec, cols=cols, space_in=space_in)


def add_title_block(doc: Document, title: str, authors: str, affiliation: str,
                    abstract: str, keywords: str) -> None:
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(4)
    _set_font(p_title.add_run(title), 16.5, bold=True)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(2)
    _set_font(p_auth.add_run(authors), 10.0)

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_after = Pt(6)
    _set_font(p_aff.add_run(affiliation), 8.5, italic=True, color=RGBColor(0x33, 0x33, 0x33))

    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_after = Pt(3)
    p_abs.paragraph_format.line_spacing = 1.04
    _set_font(p_abs.add_run("Abstract—"), 9.0, bold=True)
    _set_font(p_abs.add_run(abstract), 9.0)

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_after = Pt(6)
    _set_font(p_kw.add_run("Index Terms—"), 9.0, bold=True, italic=True)
    _set_font(p_kw.add_run(keywords), 9.0, italic=True)


def add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.keep_with_next = True
    _set_font(p.add_run(text.upper()), 9.5, bold=True)


def add_subsection_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(4.5)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.keep_with_next = True
    _set_font(p.add_run(text), 9.5, italic=True)


def add_body_paragraph(doc: Document, text: str, first_indent: bool = True) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.line_spacing = 1.05
    if first_indent:
        p.paragraph_format.first_line_indent = Inches(0.16)
    _set_font(p.add_run(text), 9.5)


def m_r(text: str, plain: bool = False) -> str:
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return f"<m:r>{sty}<m:t>{escape(text)}</m:t></m:r>"


def m_sub(base_xml: str, sub_xml: str) -> str:
    return f"<m:sSub><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>"


def m_sup(base_xml: str, sup_xml: str) -> str:
    return f"<m:sSup><m:e>{base_xml}</m:e><m:sup>{sup_xml}</m:sup></m:sSup>"


def m_frac(num_xml: str, den_xml: str) -> str:
    return f"<m:f><m:num>{num_xml}</m:num><m:den>{den_xml}</m:den></m:f>"


def _set_cell_borders(cell, top: str | None = None, bottom: str | None = None) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", None), ("right", None)):
        el = OxmlElement(f"w:{side}")
        if spec:
            sz, col = spec.split(":")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), col)
        else:
            el.set(qn("w:val"), "none")
        borders.append(el)
    tc_pr.append(borders)


def _shade_cell(cell, fill_hex: str) -> None:
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def _cell_margins(cell, tb: int = 30, lr: int = 45) -> None:
    mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{tb}" w:type="dxa"/><w:bottom w:w="{tb}" w:type="dxa"/>'
        f'<w:left w:w="{lr}" w:type="dxa"/><w:right w:w="{lr}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    cell._tc.get_or_add_tcPr().append(mar)


def _set_tbl_width_dxa(tbl, width_in: float) -> None:
    tbl_pr = tbl._tbl.tblPr
    for child in list(tbl_pr):
        if child.tag in (qn("w:tblW"), qn("w:tblLayout")):
            tbl_pr.remove(child)
    tbl_pr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(round(width_in * 1440))}" w:type="dxa"/>'))
    tbl_pr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))


def add_omml_equation(doc: Document, omml_inner: str, eq_num: str, width_in: float = 3.40) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_tbl_width_dxa(tbl, width_in)
    c0, c1 = tbl.rows[0].cells
    w0, w1 = width_in - 0.36, 0.36
    c0.width, c1.width = Inches(w0), Inches(w1)
    for c, w in ((c0, w0), (c1, w1)):
        _set_cell_borders(c)
        _cell_margins(c, tb=18, lr=15)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c._tc.get_or_add_tcPr().append(
            parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(w * 1440))}" w:type="dxa"/>')
        )
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(1)
    p0.paragraph_format.space_after = Pt(1)
    p0._p.append(parse_xml(
        f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}"><m:oMath>{omml_inner}</m:oMath></m:oMathPara>'
    ))
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(1)
    p1.paragraph_format.space_after = Pt(1)
    _set_font(p1.add_run(f"({eq_num})"), 9.0)


def add_ieee_table(doc: Document, table_label: str, caption: str, headers: Sequence[str],
                   rows: Sequence[Sequence[str]], col_widths_in: Sequence[float] | None = None,
                   font_pt: float = 7.6, note: str | None = None) -> None:
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(5)
    p_cap.paragraph_format.space_after = Pt(2)
    p_cap.paragraph_format.keep_with_next = True
    _set_font(p_cap.add_run(f"{table_label}\n"), 8.0, bold=True)
    _set_font(p_cap.add_run(caption.upper()), 7.8)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    total_w = sum(col_widths_in) if col_widths_in else 7.15
    _set_tbl_width_dxa(tbl, total_w)

    for r_idx, row_vals in enumerate([headers, *rows]):
        row = tbl.rows[r_idx]
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        is_hdr, is_last = (r_idx == 0), (r_idx == len(rows))
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            if col_widths_in:
                cell.width = Inches(col_widths_in[c_idx])
            _cell_margins(cell, tb=26, lr=40)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_borders(cell, top=("8:000000" if is_hdr else None),
                              bottom=("4:000000" if is_hdr else ("8:000000" if is_last else None)))
            if is_hdr:
                _shade_cell(cell, "F2F4F8")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(0.5)
            p.paragraph_format.line_spacing = 1.0
            _set_font(p.add_run(str(val)), font_pt, bold=is_hdr)

    if note:
        p_n = doc.add_paragraph()
        p_n.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_n.paragraph_format.space_before = Pt(1.5)
        p_n.paragraph_format.space_after = Pt(4)
        _set_font(p_n.add_run(note), 7.4, italic=True, color=RGBColor(0x33, 0x33, 0x33))


def add_figure(doc: Document, image_path: Path, fig_num: int, caption: str,
               width_in: float = 6.95) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(image_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(5)
    p_cap.paragraph_format.line_spacing = 1.02
    _set_font(p_cap.add_run(f"Fig. {fig_num}. "), 8.0, bold=True)
    _set_font(p_cap.add_run(caption), 8.0)


def add_references(doc: Document, refs: Iterable[str]) -> None:
    for idx, ref in enumerate(refs, start=1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.24)
        p.paragraph_format.first_line_indent = Inches(-0.24)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.line_spacing = 1.02
        _set_font(p.add_run(f"[{idx}] {ref}"), 7.8)
