#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LBC 日度选股研报 — Word + PDF 双输出

用法:
  python gen_lbc_report.py --cutoff 20260424 --out "D:/BaiduSyncdisk/2026-04/斑节虾"
"""
import argparse
import io
import os
import sys
from datetime import datetime
from pathlib import Path

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except Exception:
    pass

import pandas as pd

BASE_DIR = Path(__file__).parent


# ────────────────────────────────────────────────────────────────
#  数据准备
# ────────────────────────────────────────────────────────────────

def build_report_rows(cutoff: str):
    """整合 signal + moneyflow + factors → 一张研报行级 DataFrame"""
    sig_fp = BASE_DIR / "output" / "lbc_history" / f"lbc_signal_{cutoff}.csv"
    mf_fp  = BASE_DIR / "output" / "lbc_history" / f"moneyflow_{cutoff}.csv"
    fa_fp  = BASE_DIR / "output" / "lbc_history" / f"lbc_per_stock_factors_{cutoff}.csv"

    sig = pd.read_csv(sig_fp, dtype={"code": str})
    sig["code"] = sig["code"].str.zfill(6)
    mf  = pd.read_csv(mf_fp,  dtype={"code": str})
    mf["code"]  = mf["code"].str.zfill(6)
    fa  = pd.read_csv(fa_fp,  dtype={"code": str})
    fa["code"]  = fa["code"].str.zfill(6)

    # 拉正确中文名 & 行业
    import tushare as ts
    from config import load_config
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()
    basic = pro.stock_basic(exchange="", list_status="L",
                             fields="ts_code,symbol,name,industry")
    basic["code"] = basic["symbol"]
    name_map = dict(zip(basic["code"], basic["name"]))
    ind_map  = dict(zip(basic["code"], basic["industry"]))

    df = sig[["rank","code","rec_close","p"]].merge(
        mf[["code","d22","d23","d24","sum3d","all_net"]], on="code", how="left"
    ).merge(
        fa[["code","ret_1d","ret_5d","ret_20d","ret_60d",
             "px_over_ma5","px_over_ma10","px_over_ma20",
             "pct_in_20d","pct_in_60d","klen","klow","rsi14","vol_ratio"]],
        on="code", how="left"
    )
    df["name"] = df["code"].map(name_map).fillna("")
    df["industry"] = df["code"].map(ind_map).fillna("")
    df = df.sort_values("rank").reset_index(drop=True)
    return df


def classify(r) -> tuple:
    """给单票分级, 返回 (等级, 等级颜色, 信号摘要, 风险摘要)"""
    sum3d = r["sum3d"] if pd.notna(r["sum3d"]) else 0
    p = r["p"]
    rsi = r["rsi14"] if pd.notna(r["rsi14"]) else 50
    pct20 = r["pct_in_20d"] if pd.notna(r["pct_in_20d"]) else 0.5
    ret1d = r["ret_1d"] if pd.notna(r["ret_1d"]) else 0
    vr = r["vol_ratio"] if pd.notna(r["vol_ratio"]) else 1
    mva5 = r["px_over_ma5"] if pd.notna(r["px_over_ma5"]) else 0
    d24 = r["d24"] if pd.notna(r["d24"]) else 0
    allnet = r["all_net"] if pd.notna(r["all_net"]) else 0

    bulls = []
    if pct20 <= 0.05: bulls.append(f"20日最低位({pct20*100:.0f}%分位)")
    if rsi <= 35:     bulls.append(f"RSI {rsi:.0f} 深度超卖")
    if sum3d > 0:     bulls.append(f"主力3日净流入 +{sum3d:.0f}万")
    if ret1d > 0 and mva5 > -3: bulls.append(f"1日收益转正(+{ret1d:.1f}%)")
    if vr > 1.4:      bulls.append(f"量比 {vr:.2f} 放量")
    if -10 < mva5 < -5: bulls.append(f"距MA5 {mva5:.1f}% 过度偏离")
    if d24 > 3000:    bulls.append(f"当日主力大幅回流 +{d24:.0f}万")

    risks = []
    if sum3d < -10000: risks.append(f"主力3日大幅出逃 {sum3d:.0f}万")
    elif sum3d < -5000: risks.append(f"主力3日净出 {sum3d:.0f}万")
    if allnet < -50000: risks.append(f"总净流异常 {allnet:.0f}万，散户接盘")
    if ret1d < -7:     risks.append(f"当日暴跌 {ret1d:.1f}%")
    if vr < 0.7:       risks.append(f"缩量(vol_ratio {vr:.2f})")
    if r["ret_60d"] is not None and r["ret_60d"] > 25: risks.append(f"60日已涨 {r['ret_60d']:.0f}%, 高位回调")
    if r["ret_60d"] is not None and r["ret_60d"] < -25: risks.append(f"60日已跌 {r['ret_60d']:.0f}%, 深度下跌")

    # 等级
    strong_buy_cnt = sum(1 for s in bulls if "净流入" in s or "RSI" in s or "20日最低" in s)
    heavy_outflow = sum3d <= -10000

    if heavy_outflow:
        grade, color = "排除", "#d62728"
    elif sum3d > 0 and (pct20 <= 0.05 or rsi <= 35 or p >= 0.87):
        grade, color = "A级重仓", "#2ca02c"
    elif d24 > 3000 and sum3d > -5000:
        grade, color = "B级观察", "#ff7f0e"
    elif sum3d < -5000:
        grade, color = "D级警示", "#d62728"
    else:
        grade, color = "C级标准", "#555555"

    return grade, color, "; ".join(bulls) if bulls else "-", "; ".join(risks) if risks else "-"


# ────────────────────────────────────────────────────────────────
#  Word 输出
# ────────────────────────────────────────────────────────────────

def write_docx(df: pd.DataFrame, out_path: Path, cutoff: str):
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_ALIGN_VERTICAL
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "微软雅黑"
    style._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
    style.font.size = Pt(10.5)

    # 页边距收紧
    for section in doc.sections:
        section.left_margin = Cm(1.5)
        section.right_margin = Cm(1.5)
        section.top_margin = Cm(1.5)
        section.bottom_margin = Cm(1.5)

    def set_cell_bg(cell, hex_color):
        tc_pr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement('w:shd')
        shd.set(qn('w:val'), 'clear')
        shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:fill'), hex_color.lstrip("#"))
        tc_pr.append(shd)

    def add_para(text, bold=False, size=10.5, align=None, color=None, space_after=6):
        p = doc.add_paragraph()
        if align is not None:
            p.alignment = align
        run = p.add_run(text)
        run.font.name = "微软雅黑"
        run._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
        run.font.size = Pt(size)
        run.bold = bold
        if color:
            run.font.color.rgb = RGBColor.from_string(color.lstrip("#"))
        p.paragraph_format.space_after = Pt(space_after)
        return p

    # 标题
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = title.add_run("LBC 底部反转策略 — 日度选股研报")
    tr.font.name = "微软雅黑"; tr._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
    tr.font.size = Pt(18); tr.bold = True

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    dstr = f"{cutoff[:4]}-{cutoff[4:6]}-{cutoff[6:8]}"
    sr = sub.add_run(f"数据日期: {dstr}   报告生成: {datetime.now():%Y-%m-%d %H:%M}")
    sr.font.name = "微软雅黑"; sr._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
    sr.font.size = Pt(10); sr.font.color.rgb = RGBColor.from_string("666666")

    # 策略摘要
    add_para("")
    add_para("一、策略摘要", bold=True, size=14, space_after=4)
    add_para(
        "本报告基于 LBC (Local-Bottom Classifier) 模型生成。模型使用 LightGBM 在 36 个技术因子 "
        "的 15 日因果窗口上训练，学习自历史 149 万样本（3 年 A 股 3290 只股票），识别"
        "\"局部底部反转\"候选。今日基础股票池: 市值 30-1000 亿、PE_TTM < 60、非 ST。"
    )
    add_para(
        "风险控制: 每只入选股补充 Tushare 近 3 日主力资金流向数据（大单+特大单净买入）作为"
        "二次过滤，对主力严重出逃的标的降级为\"排除\"。入选标的建议 T+1 开盘买入、20 日持有、"
        "-5% 止损、+12% 止盈。",
        space_after=10,
    )

    # 统计摘要
    add_para("二、今日信号概览", bold=True, size=14, space_after=4)
    strong_cnt = (df["p"] >= 0.87).sum()
    inflow_cnt = (df["sum3d"] > 0).sum() if "sum3d" in df.columns else 0
    max_outflow = df["sum3d"].min() if "sum3d" in df.columns else 0
    max_inflow = df["sum3d"].max() if "sum3d" in df.columns else 0

    stats_tbl = doc.add_table(rows=2, cols=4)
    stats_tbl.style = "Light Grid Accent 1"
    stats_tbl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    headers = ["候选总数", "模型强信号(p≥0.87)", "主力3日净流入", "3日主力单股最大出逃"]
    values  = [str(len(df)), f"{strong_cnt} 只",
               f"{inflow_cnt} 只",
               f"{max_outflow:.0f} 万"]
    for i, h in enumerate(headers):
        c = stats_tbl.cell(0, i); c.text = h
        for p in c.paragraphs:
            for r in p.runs:
                r.font.name = "微软雅黑"; r._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
                r.font.size = Pt(10); r.bold = True
        set_cell_bg(c, "DDE8F5")
    for i, v in enumerate(values):
        c = stats_tbl.cell(1, i); c.text = v
        for p in c.paragraphs:
            for r in p.runs:
                r.font.name = "微软雅黑"; r._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
                r.font.size = Pt(11); r.bold = True
    add_para("", space_after=10)

    # 主表
    add_para("三、Top-20 候选清单（含资金流向与风险提示）", bold=True, size=14, space_after=4)
    cols_hdr = ["#","代码","名称","行业","收盘","p","RSI","20日位","距MA5","3日主力(万)","等级","多头信号","风险提示"]

    tbl = doc.add_table(rows=1, cols=len(cols_hdr))
    tbl.style = "Light Grid Accent 1"
    for i, h in enumerate(cols_hdr):
        c = tbl.cell(0, i); c.text = h
        for p in c.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.name = "微软雅黑"; r._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
                r.font.size = Pt(9); r.bold = True
        set_cell_bg(c, "DDE8F5")

    for _, r in df.iterrows():
        grade, color, bulls, risks = classify(r)
        row = tbl.add_row()
        vals = [
            str(int(r["rank"])),
            r["code"],
            r["name"],
            str(r["industry"])[:8] if r["industry"] else "",
            f"{r['rec_close']:.2f}",
            f"{r['p']:.3f}",
            f"{r['rsi14']:.0f}" if pd.notna(r["rsi14"]) else "-",
            f"{r['pct_in_20d']*100:.0f}%" if pd.notna(r["pct_in_20d"]) else "-",
            f"{r['px_over_ma5']:.1f}%" if pd.notna(r["px_over_ma5"]) else "-",
            f"{r['sum3d']:+.0f}" if pd.notna(r["sum3d"]) else "-",
            grade,
            bulls,
            risks,
        ]
        for i, v in enumerate(vals):
            c = row.cells[i]; c.text = str(v)
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i < 11 else WD_ALIGN_PARAGRAPH.LEFT
                for rr in p.runs:
                    rr.font.name = "微软雅黑"; rr._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
                    rr.font.size = Pt(8)
                    if i == 10:  # 等级列
                        rr.bold = True
                        rr.font.color.rgb = RGBColor.from_string(color.lstrip("#"))
        # 等级列上色
        set_cell_bg(row.cells[10], color_light(grade))

    add_para("", space_after=10)

    # 分级建议
    add_para("四、分级交易建议", bold=True, size=14, space_after=4)
    grades = {}
    for _, r in df.iterrows():
        g, _, _, _ = classify(r)
        grades.setdefault(g, []).append(f"{r['code']} {r['name']}")
    for g, label, weight in [
        ("A级重仓", "A 级 (重仓 1.5×)", "核心仓位，技术底部+主力资金双确认"),
        ("B级观察", "B 级 (标准仓 1.0×，观察)", "资金刚启动，需跟踪次日能否延续"),
        ("C级标准", "C 级 (轻仓 0.8×)", "仅技术信号，资金中性或弱出，作分散配置"),
        ("D级警示", "D 级 (轻仓 0.5× 或放弃)", "主力净流出较明显，降级处理"),
        ("排除", "排除", "主力严重出逃 > 1 亿，移出组合"),
    ]:
        add_para(f"• {label}  —  {weight}", bold=True, size=11, space_after=2)
        codes = grades.get(g, [])
        if codes:
            add_para(f"    {', '.join(codes)}", size=10, space_after=6)
        else:
            add_para("    —", size=10, space_after=6)

    # 风险提示
    add_para("五、风险声明", bold=True, size=14, space_after=4)
    add_para(
        "1. 本报告基于历史数据训练的机器学习模型，Test PR-AUC 0.084, P@top1% 9.4%，不构成投资建议。",
        size=10, space_after=2,
    )
    add_para(
        "2. 模型健康区间 p_mean ∈ [0.10, 0.15]；本日 p_mean = "
        f"{df['p'].mean():.3f}，{'偏高，提示近期市场普遍底部信号增多' if df['p'].mean()>0.2 else '正常'}。",
        size=10, space_after=2,
    )
    add_para(
        "3. 主力资金流向数据滞后 1 个交易日，次日开盘实际情况可能与预期偏离。",
        size=10, space_after=2,
    )
    add_para(
        "4. 策略历史回测 T+20 Sharpe 年化 6.04（含未来函数折算后约 3-4），实盘需按 5 只/批分散入场。",
        size=10, space_after=10,
    )

    doc.save(str(out_path))
    print(f"→ Word: {out_path}")


def color_light(grade: str) -> str:
    return {
        "A级重仓": "C8E6C9",
        "B级观察": "FFE0B2",
        "C级标准": "ECEFF1",
        "D级警示": "FFCCBC",
        "排除":     "FFCDD2",
    }.get(grade, "FFFFFF")


# ────────────────────────────────────────────────────────────────
#  PDF 输出
# ────────────────────────────────────────────────────────────────

def write_pdf(df: pd.DataFrame, out_path: Path, cutoff: str):
    from reportlab.lib.pagesizes import landscape, A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                     TableStyle, PageBreak)
    from reportlab.lib.units import mm

    # 字体
    WIN = "C:/Windows/Fonts"
    try:
        pdfmetrics.registerFont(TTFont("YaHei",    f"{WIN}/msyh.ttc", subfontIndex=0))
        pdfmetrics.registerFont(TTFont("YaHeiBd",  f"{WIN}/msyhbd.ttc", subfontIndex=0))
        FB, FBD = "YaHei", "YaHeiBd"
    except Exception:
        pdfmetrics.registerFont(TTFont("SimHei", f"{WIN}/simhei.ttf"))
        FB = FBD = "SimHei"

    doc = SimpleDocTemplate(str(out_path), pagesize=landscape(A4),
                            leftMargin=12*mm, rightMargin=12*mm,
                            topMargin=12*mm, bottomMargin=12*mm)
    body = ParagraphStyle("body", fontName=FB, fontSize=9, leading=12)
    body_s = ParagraphStyle("body_s", fontName=FB, fontSize=7.5, leading=10)
    h1 = ParagraphStyle("h1", fontName=FBD, fontSize=18, alignment=1, spaceAfter=4)
    h2 = ParagraphStyle("h2", fontName=FBD, fontSize=13, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1f497d"))
    meta = ParagraphStyle("meta", fontName=FB, fontSize=9, alignment=1, textColor=colors.grey, spaceAfter=10)

    story = []

    # 标题
    story.append(Paragraph("LBC 底部反转策略 — 日度选股研报", h1))
    dstr = f"{cutoff[:4]}-{cutoff[4:6]}-{cutoff[6:8]}"
    story.append(Paragraph(f"数据日期: {dstr}    报告生成: {datetime.now():%Y-%m-%d %H:%M}", meta))

    # 策略摘要
    story.append(Paragraph("一、策略摘要", h2))
    story.append(Paragraph(
        "本报告基于 LBC (Local-Bottom Classifier) 模型生成。模型使用 LightGBM 在 36 个技术因子的 "
        "15 日因果窗口上训练，学习自历史 149 万样本（3 年 A 股 3290 只股票），识别"
        "\"局部底部反转\"候选。今日基础股票池: 市值 30-1000 亿、PE_TTM &lt; 60、非 ST。", body))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph(
        "风险控制: 每只入选股补充 Tushare 近 3 日主力资金流向数据（大单+特大单净买入）作为"
        "二次过滤，对主力严重出逃的标的降级为\"排除\"。入选标的建议 T+1 开盘买入、20 日持有、"
        "-5% 止损、+12% 止盈。", body))

    # 信号概览
    story.append(Paragraph("二、今日信号概览", h2))
    strong_cnt = (df["p"] >= 0.87).sum()
    inflow_cnt = (df["sum3d"] > 0).sum() if "sum3d" in df.columns else 0
    max_outflow = df["sum3d"].min() if "sum3d" in df.columns else 0
    stat_data = [["候选总数","模型强信号(p≥0.87)","主力3日净流入","3日主力单股最大出逃"],
                 [str(len(df)), f"{strong_cnt} 只", f"{inflow_cnt} 只", f"{max_outflow:+.0f} 万"]]
    stbl = Table(stat_data, colWidths=[50*mm]*4)
    stbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,0), colors.HexColor("#DDE8F5")),
        ("FONTNAME", (0,0),(-1,0), FBD),
        ("FONTNAME", (0,1),(-1,-1), FBD),
        ("FONTSIZE", (0,0),(-1,-1), 10),
        ("ALIGN",    (0,0),(-1,-1), "CENTER"),
        ("VALIGN",   (0,0),(-1,-1), "MIDDLE"),
        ("BOX",      (0,0),(-1,-1), 0.4, colors.black),
        ("GRID",     (0,0),(-1,-1), 0.3, colors.grey),
        ("BOTTOMPADDING",(0,0),(-1,-1), 6),
        ("TOPPADDING",   (0,0),(-1,-1), 6),
    ]))
    story.append(stbl)

    # 主表
    story.append(Spacer(1, 4*mm))
    story.append(Paragraph("三、Top-20 候选清单（含资金流向与风险提示）", h2))

    hdr = ["#","代码","名称","行业","收盘","p","RSI","20日位","距MA5","3日主力(万)","等级","多头信号","风险提示"]
    widths = [8,16,20,22,13,13,12,14,14,22,20,54,58]  # 单位 mm
    widths = [w*mm for w in widths]

    data = [hdr]
    row_colors = [None]  # 表头占位
    for _, r in df.iterrows():
        grade, color, bulls, risks = classify(r)
        data.append([
            str(int(r["rank"])),
            r["code"],
            r["name"],
            (str(r["industry"])[:6] if r["industry"] else ""),
            f"{r['rec_close']:.2f}",
            f"{r['p']:.3f}",
            f"{r['rsi14']:.0f}" if pd.notna(r["rsi14"]) else "-",
            f"{r['pct_in_20d']*100:.0f}%" if pd.notna(r["pct_in_20d"]) else "-",
            f"{r['px_over_ma5']:.1f}%" if pd.notna(r["px_over_ma5"]) else "-",
            f"{r['sum3d']:+.0f}" if pd.notna(r["sum3d"]) else "-",
            grade,
            Paragraph(bulls, body_s),
            Paragraph(risks, body_s),
        ])
        row_colors.append(color_light(grade))

    tbl = Table(data, colWidths=widths, repeatRows=1)
    ts_style = [
        ("BACKGROUND", (0,0),(-1,0), colors.HexColor("#DDE8F5")),
        ("FONTNAME",   (0,0),(-1,0), FBD),
        ("FONTSIZE",   (0,0),(-1,0), 9),
        ("ALIGN",      (0,0),(-1,0), "CENTER"),
        ("FONTNAME",   (0,1),(-1,-1), FB),
        ("FONTSIZE",   (0,1),(-1,-1), 7.5),
        ("ALIGN",      (0,1),(10,-1), "CENTER"),
        ("ALIGN",      (11,1),(-1,-1), "LEFT"),
        ("VALIGN",     (0,0),(-1,-1), "MIDDLE"),
        ("BOX",        (0,0),(-1,-1), 0.4, colors.black),
        ("GRID",       (0,0),(-1,-1), 0.2, colors.grey),
        ("TOPPADDING", (0,0),(-1,-1), 2),
        ("BOTTOMPADDING",(0,0),(-1,-1), 2),
    ]
    for i, c in enumerate(row_colors):
        if c and i > 0:
            ts_style.append(("BACKGROUND", (10, i), (10, i), colors.HexColor(f"#{c}")))
    tbl.setStyle(TableStyle(ts_style))
    story.append(tbl)

    # 分级建议
    story.append(PageBreak())
    story.append(Paragraph("四、分级交易建议", h2))
    grades = {}
    for _, r in df.iterrows():
        g, _, _, _ = classify(r)
        grades.setdefault(g, []).append(f"{r['code']} {r['name']}")
    for g, label, weight in [
        ("A级重仓", "A 级（重仓 1.5×）", "核心仓位，技术底部 + 主力资金双确认"),
        ("B级观察", "B 级（标准仓 1.0×，观察）", "资金刚启动，需跟踪次日能否延续"),
        ("C级标准", "C 级（轻仓 0.8×）", "仅技术信号，资金中性或弱出，作分散配置"),
        ("D级警示", "D 级（轻仓 0.5× 或放弃）", "主力净流出较明显，降级处理"),
        ("排除",     "排除", "主力严重出逃 > 1 亿，移出组合"),
    ]:
        p1 = ParagraphStyle("grd", fontName=FBD, fontSize=11, spaceAfter=2,
                             textColor=colors.HexColor({
                                 "A级重仓":"#1b5e20", "B级观察":"#e65100",
                                 "C级标准":"#555555", "D级警示":"#b71c1c",
                                 "排除":"#d32f2f"
                             }[g]))
        p2 = ParagraphStyle("grd_c", fontName=FB, fontSize=10, leftIndent=6*mm,
                             spaceAfter=6)
        story.append(Paragraph(f"• {label} — {weight}", p1))
        codes = grades.get(g, [])
        story.append(Paragraph(", ".join(codes) if codes else "—", p2))

    # 风险声明
    story.append(Paragraph("五、风险声明", h2))
    risks = [
        "1. 本报告基于历史数据训练的机器学习模型，Test PR-AUC 0.084, P@top1% 9.4%，不构成投资建议。",
        f"2. 模型健康区间 p_mean ∈ [0.10, 0.15]；本日 p_mean = {df['p'].mean():.3f}，"
        f"{'偏高，提示近期市场普遍底部信号增多' if df['p'].mean()>0.2 else '正常'}。",
        "3. 主力资金流向数据基于 Tushare 分档统计，次日开盘实际情况可能与预期偏离。",
        "4. 策略历史回测 T+20 Sharpe 年化 6.04（含未来函数折算后约 3-4），实盘按规则分散入场。",
    ]
    for t in risks:
        story.append(Paragraph(t, body))
        story.append(Spacer(1, 1*mm))

    doc.build(story)
    print(f"→ PDF: {out_path}")


# ────────────────────────────────────────────────────────────────
#  主入口
# ────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--out", default="D:/BaiduSyncdisk/2026-04/斑节虾")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[准备] 读取 signal + moneyflow + factors")
    df = build_report_rows(args.cutoff)
    print(f"  {len(df)} 行")

    docx_fp = out_dir / f"LBC_研报_{args.cutoff}.docx"
    pdf_fp  = out_dir / f"LBC_研报_{args.cutoff}.pdf"

    write_docx(df, docx_fp, args.cutoff)
    write_pdf(df, pdf_fp, args.cutoff)
    print("\n[完成] 报告已输出到:", out_dir)


if __name__ == "__main__":
    main()
