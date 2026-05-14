#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 tracking_plan md 转 Word 并拷到斑节虾目录"""
import re
import shutil
from pathlib import Path

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

BASE = Path(__file__).parent
MD = BASE / "docs" / "features" / "local-bottom-classifier" / "proposal" / "tracking_plan_20260424.md"
OUT = BASE / "docs" / "features" / "local-bottom-classifier" / "proposal" / "跟踪复盘计划_20260424.docx"
BD_DIR = Path("D:/BaiduSyncdisk/2026-04/斑节虾")

def set_font(run, name="微软雅黑", size=None, bold=None, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn('w:eastAsia'), name)
    if size: run.font.size = Pt(size)
    if bold is not None: run.bold = bold
    if color: run.font.color.rgb = RGBColor.from_string(color.lstrip("#"))

def add_para(doc, text, size=10.5, bold=False, color=None, space_after=4, align=None, indent=0):
    p = doc.add_paragraph()
    if align is not None: p.alignment = align
    if indent: p.paragraph_format.left_indent = Cm(indent)
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    set_font(run, size=size, bold=bold, color=color)

def add_heading(doc, text, level):
    sizes = {1: 18, 2: 15, 3: 13}
    colors = {1: "1F497D", 2: "2E74B5", 3: "2E74B5"}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_font(run, size=sizes.get(level, 11), bold=True, color=colors.get(level, "333333"))

def parse_md_table(lines):
    rows = []
    for ln in lines:
        ln = ln.strip()
        if not (ln.startswith("|") and ln.endswith("|")): continue
        cells = [c.strip() for c in ln[1:-1].split("|")]
        if all(re.match(r'^:?-+:?$', c) for c in cells): continue
        rows.append(cells)
    return rows

def add_table(doc, rows):
    if not rows: return
    mc = max(len(r) for r in rows)
    rows = [r + [""]*(mc-len(r)) for r in rows]
    tbl = doc.add_table(rows=len(rows), cols=mc)
    tbl.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = tbl.cell(i,j); cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 else WD_ALIGN_PARAGRAPH.LEFT
            clean = re.sub(r'\*\*(.+?)\*\*', r'\1', v)
            clean = re.sub(r'`(.+?)`', r'\1', clean)
            run = p.add_run(clean)
            set_font(run, size=9, bold=(i==0))

def proc_inline(t):
    t = re.sub(r'\*\*(.+?)\*\*', r'\1', t)
    t = re.sub(r'`(.+?)`', r'\1', t)
    return t

md = MD.read_text(encoding="utf-8")
lines = md.split("\n")

doc = Document()
style = doc.styles["Normal"]
style.font.name = "微软雅黑"
style._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
style.font.size = Pt(10.5)
for section in doc.sections:
    section.left_margin = Cm(2.0); section.right_margin = Cm(2.0)
    section.top_margin = Cm(2.0); section.bottom_margin = Cm(2.0)

# 封面
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(50); p.paragraph_format.space_after = Pt(6)
r = p.add_run("四方法选股 - 三日跟踪复盘计划")
set_font(r, size=24, bold=True, color="1F497D")
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(30)
r = p.add_run("基准日 2026-04-24  →  跟踪 2026-04-27 ~ 04-29")
set_font(r, size=14, color="2E74B5")
doc.add_page_break()

i = 0
while i < len(lines):
    ln = lines[i].rstrip()
    if ln.startswith("> "): i += 1; continue
    if ln == "---": i += 1; continue
    m = re.match(r'^(#+)\s+(.+)$', ln)
    if m:
        add_heading(doc, m.group(2).strip(), min(len(m.group(1)), 3))
        i += 1; continue
    if ln.startswith("|") and ln.endswith("|"):
        tbl_lines = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            tbl_lines.append(lines[i]); i += 1
        add_table(doc, parse_md_table(tbl_lines))
        continue
    if ln.startswith("```"):
        code_lines = []; i += 1
        while i < len(lines) and not lines[i].startswith("```"):
            code_lines.append(lines[i]); i += 1
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.5)
        run = p.add_run("\n".join(code_lines))
        set_font(run, name="Consolas", size=9, color="333333")
        i += 1; continue
    if ln.startswith("- "):
        add_para(doc, "• " + proc_inline(ln[2:]), size=10.5, indent=0.3, space_after=2)
        i += 1; continue
    if re.match(r'^\d+\.\s+', ln):
        add_para(doc, proc_inline(ln), size=10.5, indent=0.3, space_after=2)
        i += 1; continue
    if ln == "":
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
        i += 1; continue
    add_para(doc, proc_inline(ln), size=10.5, space_after=4)
    i += 1

doc.save(str(OUT))
print(f"→ {OUT}")

# 拷到百度
if BD_DIR.exists():
    bd_fp = BD_DIR / "跟踪复盘计划_20260424.docx"
    shutil.copy2(OUT, bd_fp)
    print(f"→ {bd_fp}")
