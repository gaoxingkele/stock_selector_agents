#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 tech_spec.md 转成 Word 文档（格式美观、章节分明）
"""
import re
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE_DIR = Path(__file__).parent
MD_FP = BASE_DIR / "docs" / "features" / "local-bottom-classifier" / "proposal" / "tech_spec.md"
OUT_FP = BASE_DIR / "docs" / "features" / "local-bottom-classifier" / "proposal" / "LBC_技术规范.docx"

def set_font(run, name="微软雅黑", size=None, bold=None, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn('w:eastAsia'), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color.lstrip("#"))

def add_para(doc, text, size=10.5, bold=False, color=None, indent=0,
             space_after=4, align=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if indent:
        p.paragraph_format.left_indent = Cm(indent)
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    set_font(run, size=size, bold=bold, color=color)
    return p

def add_heading(doc, text, level):
    sizes = {1: 18, 2: 15, 3: 13}
    colors = {1: "1F497D", 2: "2E74B5", 3: "2E74B5"}
    size = sizes.get(level, 12)
    color = colors.get(level, "333333")
    p = doc.add_paragraph()
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_font(run, size=size, bold=True, color=color)

def set_cell_bg(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color.lstrip("#"))
    tc_pr.append(shd)

def parse_md_table(lines):
    """解析 | a | b | c | 风格 markdown 表"""
    rows = []
    for ln in lines:
        ln = ln.strip()
        if not ln.startswith("|") or not ln.endswith("|"):
            continue
        cells = [c.strip() for c in ln[1:-1].split("|")]
        # 跳过 |---|---| 对齐行
        if all(re.match(r'^:?-+:?$', c) for c in cells):
            continue
        rows.append(cells)
    return rows

def add_md_table(doc, rows):
    if not rows:
        return
    # 齐列数
    max_cols = max(len(r) for r in rows)
    rows = [r + [""] * (max_cols - len(r)) for r in rows]
    tbl = doc.add_table(rows=len(rows), cols=max_cols)
    tbl.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 else WD_ALIGN_PARAGRAPH.LEFT
            # 去掉 markdown 粗体标记
            clean = re.sub(r'\*\*(.+?)\*\*', r'\1', val)
            clean = re.sub(r'`(.+?)`', r'\1', clean)
            run = p.add_run(clean)
            set_font(run, size=9, bold=(i == 0))
            if i == 0:
                set_cell_bg(cell, "DDE8F5")

def add_code_block(doc, text):
    # 浅灰底代码段
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_font(run, name="Consolas", size=9, color="333333")
    # 加底色（用段落 shd）
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), 'F2F2F2')
    pPr.append(shd)

def process_inline(text):
    """去掉 markdown 行内格式"""
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'`(.+?)`', r'\1', text)
    text = re.sub(r'★', '', text)  # 保留符号可换 *
    return text

def main():
    md = MD_FP.read_text(encoding="utf-8")
    lines = md.split("\n")

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "微软雅黑"
    style._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
    style.font.size = Pt(10.5)
    for section in doc.sections:
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)

    # 封面标题
    cover = doc.add_paragraph()
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cover.paragraph_format.space_before = Pt(50)
    cover.paragraph_format.space_after = Pt(6)
    r1 = cover.add_run("LBC 局部底分类器")
    set_font(r1, size=26, bold=True, color="1F497D")
    cover2 = doc.add_paragraph()
    cover2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cover2.paragraph_format.space_after = Pt(30)
    r2 = cover2.add_run("完整技术规范")
    set_font(r2, size=18, bold=True, color="2E74B5")
    cover3 = doc.add_paragraph()
    cover3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r3 = cover3.add_run("版本 v1   •   2026-04-24")
    set_font(r3, size=12, color="666666")
    doc.add_page_break()

    # 逐行解析
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()

        # 跳过开头元数据块
        if ln.startswith("> "):
            i += 1
            continue
        if ln == "---":
            i += 1
            continue

        # 标题
        m = re.match(r'^(#+)\s+(.+)$', ln)
        if m:
            level = min(len(m.group(1)), 3)
            add_heading(doc, m.group(2).strip(), level)
            i += 1
            continue

        # 表格
        if ln.startswith("|") and ln.endswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            rows = parse_md_table(tbl_lines)
            add_md_table(doc, rows)
            add_para(doc, "", space_after=2)
            continue

        # 代码块 ```
        if ln.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            add_code_block(doc, "\n".join(code_lines))
            i += 1  # skip closing ```
            continue

        # 列表项
        if ln.startswith("- "):
            add_para(doc, "• " + process_inline(ln[2:]), size=10.5, indent=0.3,
                     space_after=2)
            i += 1
            continue

        if re.match(r'^\d+\.\s+', ln):
            add_para(doc, process_inline(ln), size=10.5, indent=0.3,
                     space_after=2)
            i += 1
            continue

        # 空行
        if ln == "":
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            i += 1
            continue

        # 普通段落
        add_para(doc, process_inline(ln), size=10.5, space_after=4)
        i += 1

    doc.save(str(OUT_FP))
    print(f"→ {OUT_FP}")


if __name__ == "__main__":
    main()
