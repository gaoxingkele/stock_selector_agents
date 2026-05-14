#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert pipeline_c_methods_compare.md → Word doc + copy to baidu sync."""
import re
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
SRC_MD = BASE / "output" / "pipeline_c_methods_compare.md"
OUT_LOCAL = BASE / "docs" / "features" / "pipeline-c-d" / "Pipeline_C_5方法_多角度回测.docx"
OUT_BAIDU = Path("D:/BaiduSyncdisk/2026-04/斑节虾/Pipeline_C_5方法_多角度回测.docx")


def set_cn_font(run, size=10.5, bold=False):
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(size)
    run.bold = bold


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
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    style.font.size = Pt(10.5)

    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()

        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i+1].strip()):
            headers = [c.strip() for c in s.strip("|").split("|")]
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            add_table(doc, headers, rows)
            continue

        if s.startswith("# "):    heading(doc, s[2:], 1)
        elif s.startswith("## "): heading(doc, s[3:], 2)
        elif s.startswith("### "):heading(doc, s[4:], 3)
        elif s == "":             pass
        else:
            t = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
            t = re.sub(r"\*(.+?)\*", r"\1", t)
            t = re.sub(r"`([^`]+)`", r"\1", t)
            paragraph(doc, t)
        i += 1

    OUT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_LOCAL)
    print(f"→ {OUT_LOCAL}")

    OUT_BAIDU.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(OUT_LOCAL, OUT_BAIDU)
    print(f"→ {OUT_BAIDU}")


if __name__ == "__main__":
    main()
