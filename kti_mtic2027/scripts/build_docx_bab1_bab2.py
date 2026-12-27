#!/usr/bin/env python3
"""
Build a clean, MTIC 2027-formatted Word document (.docx) for Bab I & Bab II
from drafts/bab1_pendahuluan.md and drafts/bab2_kajian_pustaka.md.

Formatting spec (MTIC 2027):
- A4 paper (210 x 297 mm), 3 cm margins all sides (15 cm printable width)
- Font: Times New Roman throughout
- Chapter heading: 14 pt, Bold, Centered, ALL CAPS
- Subheading (1.1, 2.1, ...): 12 pt, Bold, Left
- Body text: 12 pt, 1.5 line spacing, Justified, 1.0 cm first-line indent
- Tables: Times New Roman 10 pt, header shading, clean borders, cantSplit + repeat header
- Figures: Centered 14.8 cm width, keep-with-next caption (11 pt)
"""

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

SCRIPT_DIR = Path(__file__).resolve().parent
KTI_DIR = SCRIPT_DIR.parent
DRAFTS_DIR = KTI_DIR / "drafts"
OUT_DOCX = DRAFTS_DIR / "QUICK-EIT_Bab1_Bab2_MTIC2027.docx"

FONT_NAME = "Times New Roman"
BLACK = RGBColor(0x00, 0x00, 0x00)
DARK_GRAY = RGBColor(0x33, 0x33, 0x33)


def set_run_font(run, size_pt=12, bold=False, italic=False, color=BLACK):
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:cs"), FONT_NAME)
    rFonts.set(qn("w:eastAsia"), FONT_NAME)


def clean_inline_math(text: str) -> str:
    """Convert inline LaTeX math ($...$) into clean Unicode typographic math."""
    replacements = [
        (r"\gamma(\mathbf{x}, \omega)", "γ(x, ω)"),
        (r"\sigma(\mathbf{x}, \omega)", "σ(x, ω)"),
        (r"\varepsilon_r(\mathbf{x}, \omega)", "εᵣ(x, ω)"),
        (r"\varepsilon_0 = 8{,}854 \times 10^{-12}\text{ F/m}", "ε₀ = 8,854 × 10⁻¹² F/m"),
        (r"\varepsilon_r", "εᵣ"),
        (r"\varepsilon_0", "ε₀"),
        (r"\omega = 2\pi f", "ω = 2πf"),
        (r"\alpha/\beta", "α/β"),
        (r"\sigma", "σ"),
        (r"\omega", "ω"),
        (r"\Omega", "Ω"),
        (r"\Lambda_\gamma", "Λᵧ"),
        (r"\sim 0{,}02\text{ S/m}", "~0,02 S/m"),
        (r"0{,}700\text{ S/m}", "0,700 S/m"),
        (r"0{,}07942\text{ S/m}", "0,07942 S/m"),
        (r"420 - 430j\ \Omega", "420 − 430j Ω"),
        (r"96 - 26j\ \Omega", "96 − 26j Ω"),
        (r"z_l(\omega)", "zₗ(ω)"),
        (r"c_i \in \mathbb{C}", "cᵢ ∈ ℂ"),
        (r"U(\omega) \in \mathbb{C}", "U(ω) ∈ ℂ"),
        (r"c_i", "cᵢ"),
        (r"u|_{\partial\Omega}", "u|∂Ω"),
        (r"g = \gamma \frac{\partial u}{\partial \nu}\big|_{\partial\Omega}", "g = γ (∂u/∂ν)|∂Ω"),
        (r"\nabla \cdot \big(\gamma(\mathbf{x}, \omega)\,\nabla u(\mathbf{x})\big) = 0 \quad \text{di dalam } \Omega", "∇ · (γ(x, ω) ∇u(x)) = 0    di dalam Ω"),
        (r"\gamma(\mathbf{x}, \omega) = \sigma(\mathbf{x}, \omega) + j\omega\varepsilon_0\varepsilon_r(\mathbf{x}, \omega)", "γ(x, ω) = σ(x, ω) + jωε₀εᵣ(x, ω)"),
    ]

    def _sub(match):
        inner = match.group(1)
        for src, dst in replacements:
            inner = inner.replace(src, dst)
        return inner

    text = re.sub(r"\$([^$]+)\$", _sub, text)
    # Strip markdown backticks cleanly
    text = text.replace("`", "")
    return text


def add_formatted_runs(p, text: str, size_pt=12, base_bold=False, base_italic=False, color=BLACK):
    """Parse **bold**, *italic*, and nested combinations into properly styled Word runs."""
    text = clean_inline_math(text)
    bold = base_bold
    italic = base_italic
    buf = []
    i = 0
    n = len(text)

    def flush():
        if buf:
            r = p.add_run("".join(buf))
            set_run_font(r, size_pt=size_pt, bold=bold, italic=italic, color=color)
            buf.clear()

    while i < n:
        if text[i : i + 2] == "**":
            flush()
            bold = not bold
            i += 2
        elif text[i] == "*":
            flush()
            italic = not italic
            i += 1
        else:
            buf.append(text[i])
            i += 1
    flush()


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="555555", sz="4"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="CCCCCC"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_table_from_md(doc, md_lines):
    rows = []
    for ln in md_lines:
        parts = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(parts)
    # Remove separator row (---)
    header = rows[0]
    body = [r for r in rows[2:] if any(c for c in r)]

    ncols = len(header)
    table = doc.add_table(rows=1 + len(body), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_table_borders(table)

    # Header row
    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

    font_sz = 9.5 if ncols >= 6 else 10.0

    for j, text in enumerate(header):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "E2E8F0")
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        add_formatted_runs(p, text, size_pt=font_sz, base_bold=True)

    # Body rows
    for i, row_data in enumerate(body):
        row = table.rows[i + 1]
        rPr = row._tr.get_or_add_trPr()
        rPr.append(OxmlElement("w:cantSplit"))
        is_highlight = any("QUICK-EIT" in c for c in row_data)
        fill = "EBF4FF" if is_highlight else ("F8FAFC" if i % 2 == 1 else None)
        for j in range(ncols):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            if fill:
                set_cell_shading(cell, fill)
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            cell_txt = row_data[j] if j < len(row_data) else ""
            add_formatted_runs(p, cell_txt, size_pt=font_sz)

    # Small spacer after table
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run()
    set_run_font(run, size_pt=11)
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def append_markdown_chapter(doc, md_path: Path, is_first_chapter=False):
    if not is_first_chapter:
        doc.add_page_break()

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    n = len(lines)

    while i < n:
        raw = lines[i].rstrip()
        stripped = raw.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Chapter H1 (# BAB I / # PENDAHULUAN)
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2 if "BAB " in stripped else 12)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, stripped[2:].strip(), size_pt=14, base_bold=True)
            i += 1
            continue

        # Subheading H2 (## 1.1 ...)
        if stripped.startswith("## "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, stripped[3:].strip(), size_pt=12, base_bold=True)
            i += 1
            continue

        # Display equation ($$...$$)
        if stripped.startswith("$$") and stripped.endswith("$$"):
            eq_txt = clean_inline_math("$" + stripped[2:-2].strip() + "$")
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(8)
            r = p.add_run(eq_txt)
            set_run_font(r, size_pt=12, italic=True)
            i += 1
            continue

        # Image (![alt](path))
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            rel_path = img_m.group(2)
            img_path = (md_path.parent / rel_path).resolve()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            run = p.add_run()
            run.add_picture(str(img_path), width=Cm(14.8))
            i += 1
            continue

        # Figure caption (**Gambar X.Y** ...) + optional Sumber line
        if stripped.startswith("**Gambar "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            add_formatted_runs(p, stripped, size_pt=10.5)
            # Check next line for *Sumber:...*
            if i + 1 < n and lines[i + 1].strip().startswith("*Sumber:"):
                i += 1
                p2 = doc.add_paragraph()
                p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p2.paragraph_format.line_spacing = 1.15
                p2.paragraph_format.space_before = Pt(0)
                p2.paragraph_format.space_after = Pt(10)
                add_formatted_runs(p2, lines[i].strip(), size_pt=9.5, color=DARK_GRAY)
            else:
                p.paragraph_format.space_after = Pt(10)
            i += 1
            continue

        # Table caption (**Tabel X.Y** ...)
        if stripped.startswith("**Tabel "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, stripped, size_pt=11)
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            add_table_from_md(doc, tbl_lines)
            continue

        # Numbered list (1. ...)
        num_m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if num_m:
            num, content = num_m.group(1), num_m.group(2)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            r_num = p.add_run(f"{num}. ")
            set_run_font(r_num, size_pt=12)
            add_formatted_runs(p, content, size_pt=12)
            i += 1
            continue

        # Bullet list (- ...)
        if stripped.startswith("- "):
            content = stripped[2:].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            r_bul = p.add_run("•  ")
            set_run_font(r_bul, size_pt=12)
            add_formatted_runs(p, content, size_pt=12)
            i += 1
            continue

        # Normal body paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.first_line_indent = Cm(1.0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        add_formatted_runs(p, stripped, size_pt=12)
        i += 1


def main():
    doc = Document()

    # Configure Normal style to Times New Roman 12 pt
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK

    # A4 + 3 cm margins all sides (MTIC 2027 standard)
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(3.0)
    section.footer_distance = Cm(1.5)
    add_page_number_footer(section)

    append_markdown_chapter(doc, DRAFTS_DIR / "bab1_pendahuluan.md", is_first_chapter=True)
    append_markdown_chapter(doc, DRAFTS_DIR / "bab2_kajian_pustaka.md", is_first_chapter=False)

    doc.save(str(OUT_DOCX))
    print(f"Saved DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
