#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert pipeline_d_versions_60m_compare.md → Word doc
Output: docs/features/.../Pipeline_D_5y_版本_×_分桶_最优组合.docx
        + copy to /d/BaiduSyncdisk/2026-04/斑节虾/
"""
import re
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
SRC_MD = BASE / "output" / "pipeline_d_versions_60m_compare.md"
OUT_LOCAL = BASE / "docs" / "features" / "multi-horizon-selection" / "Pipeline_D_5y_版本_×_分桶_最优组合.docx"
OUT_BAIDU = Path("D:/BaiduSyncdisk/2026-04/斑节虾/Pipeline_D_5y_版本_×_分桶_最优组合.docx")


def set_cn_font(run, size=10.5, bold=False, color=None):
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell(cell, text, bold=False, fill=None):
    cell.text = ""
    p = cell.paragraphs[0]
    r = p.add_run(str(text).strip())
    set_cn_font(r, size=9, bold=bold)
    if fill:
        shade_cell(cell, fill)


def add_table(doc, headers, rows):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        set_cell(tbl.rows[0].cells[i], h, bold=True, fill="D9EAF7")
    for r in rows:
        cells = tbl.add_row().cells
        for i, v in enumerate(r):
            if i >= len(headers): break
            set_cell(cells[i], v)
    doc.add_paragraph()


def heading(doc, text, level=1):
    p = doc.add_heading("", level=level)
    r = p.add_run(text)
    sz = {1: 16, 2: 13, 3: 11.5}.get(level, 10.5)
    set_cn_font(r, size=sz, bold=True)


def paragraph(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cn_font(r, size=10.5)


def main():
    if not SRC_MD.exists():
        print(f"!! MD not found: {SRC_MD}")
        sys.exit(1)

    md_text = SRC_MD.read_text(encoding="utf-8")
    lines = md_text.split("\n")

    doc = Document()

    # Default style
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    style.font.size = Pt(10.5)

    pending_table = None
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Detect markdown table block: header row + separator + body rows
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i+1].strip()):
            # parse header
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            rows = []
            i += 2  # skip header + separator
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(row_cells)
                i += 1
            add_table(doc, headers, rows)
            continue

        # Headings
        if stripped.startswith("# "):
            heading(doc, stripped[2:].strip(), level=1)
        elif stripped.startswith("## "):
            heading(doc, stripped[3:].strip(), level=2)
        elif stripped.startswith("### "):
            heading(doc, stripped[4:].strip(), level=3)
        elif stripped == "":
            pass
        else:
            # plain paragraph (strip common markdown emphasis markers)
            text = re.sub(r"\*\*(.+?)\*\*", r"\1", stripped)
            text = re.sub(r"\*(.+?)\*", r"\1", text)
            text = re.sub(r"`([^`]+)`", r"\1", text)
            paragraph(doc, text)
        i += 1

    OUT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_LOCAL)
    print(f"→ {OUT_LOCAL}")

    OUT_BAIDU.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(OUT_LOCAL, OUT_BAIDU)
    print(f"→ {OUT_BAIDU}")


if __name__ == "__main__":
    main()
