#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a clean Simplified Chinese status doc for Pipeline D1/D2."""

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


BASE_DIR = Path(__file__).parent
OUT = BASE_DIR / "docs" / "features" / "pipeline-c-d" / "project_status_D1_D2_meta_20260425.docx"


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


def set_cell(cell, text, bold=False):
    cell.text = ""
    p = cell.paragraphs[0]
    r = p.add_run(str(text))
    set_cn_font(r, size=9, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, header in enumerate(headers):
        set_cell(table.rows[0].cells[i], header, bold=True)
        shade_cell(table.rows[0].cells[i], "D9EAF7")
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell(cells[i], value)
    doc.add_paragraph()
    return table


def heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        set_cn_font(run, size=14 if level == 1 else 12, bold=True)
    return p


def para(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_cn_font(r)
    return p


def bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(item)
        set_cn_font(r, size=10)


def main():
    meta = pd.read_csv(BASE_DIR / "output" / "lbc_history" / "meta_signal_20260424.csv", dtype={"code": str})
    sector = pd.read_csv(BASE_DIR / "output" / "lbc_history" / "sector_overlay_20260424.csv", dtype={"code": str})

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.7)
    sec.bottom_margin = Inches(0.7)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)

    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    style.font.size = Pt(10.5)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("stock_selector_agents 项目最后状态回顾")
    set_cn_font(r, size=18, bold=True)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = subtitle.add_run("重点：最后一波元学习、Pipeline D1/D2 原理、提升来源与可靠性")
    set_cn_font(r, size=11)
    para(doc, "生成日期：2026-04-25。数据锚点：output/meta_metrics.md、output/lbc_history/*_20260424.csv。")

    heading(doc, "1. 项目最后状态")
    para(
        doc,
        "项目已经从早期 LLM 多智能体选股，推进到“规则/技术形态 + 监督学习 + 元学习融合”的多层 pipeline。"
        "最后一波新增集中在 Pipeline C/D：先把五类弱相关底部或启动信号跑成日度候选，再用 D1 元学习器重排，"
        "用 D2 板块共振做交易语义增强，并预留 D3 反向 LBC 做黑天鹅排除。"
    )
    bullets(
        doc,
        [
            "Pipeline C 已有 5 个一层方法：LBC、XG-bull、双底前驱、Chanlun 前驱、右侧交易。",
            "LBC 生产模型使用因果窗口 B 版：过去 15 日 + 当日的 36 维技术特征，LightGBM 输出底部概率。",
            "20260424 日度样本池约 1880 只，已生成 lbc_signal、meta_signal、sector_overlay。",
            "D1 训练产物：output/meta_features_36m.npz、output/meta_model.pkl、output/meta_metrics.md。",
            "D2 产物：sector_resonance.py 与 output/lbc_history/sector_overlay_20260424.csv。",
        ],
    )

    heading(doc, "2. 最后一波元学习做了什么")
    para(
        doc,
        "元学习不是重新训练一个全新的大模型，而是在已有五个方法之上做 stacking："
        "把一层模型或规则的输出变成二层模型特征，让二层模型学习“哪些组合在历史上更接近真正的干净上涨底部”。"
    )
    add_table(
        doc,
        ["输入特征", "含义"],
        [
            ["lbc_prob", "LBC 对每个 date-code 样本输出的连续概率。"],
            ["xg_hit", "当日是否命中 XG-bull。"],
            ["db_hit", "当日是否命中双底前驱。"],
            ["cl_hit", "当日是否命中 Chanlun 前驱。"],
            ["rs_hit", "当日是否命中右侧交易。"],
            ["n_hits", "四个非 LBC 方法命中数量。"],
        ],
    )
    para(
        doc,
        "训练标签仍沿用 LBC 的正样本定义：11 日中心局部最低 + 未来 20 日内满足干净上涨约束。"
        "时间切分为 train≤2024-12、val≤2025-06、test>2025-06，避免未来数据泄露。"
    )
    add_table(
        doc,
        ["集合", "样本数", "正样本", "PR-AUC", "P@1%", "lift@1%"],
        [
            ["train", "892,528", "15,295", "0.4785", "61.6%", "36.0x"],
            ["val", "245,268", "5,059", "0.1677", "27.3%", "13.2x"],
            ["test", "348,510", "5,574", "0.1116", "17.0%", "10.6x"],
        ],
    )

    heading(doc, "3. D1 Meta-learner 原理")
    para(
        doc,
        "D1 的核心原理是二层排序与概率再校准。LBC 已经提供强底部概率，但原始概率并不等于真实命中率，"
        "且单一信号容易被噪声或资金流打脸。Meta-learner 用浅层 LightGBM 学习 lbc_prob 到真实命中率的非线性映射，"
        "并在 Chanlun、右侧交易等同步确认出现时微调排序。"
    )
    bullets(
        doc,
        [
            "如果 LBC 高分且其他独立方法也命中，二层模型倾向加权。",
            "如果 LBC 高分但信号孤立，二层模型会按历史概率曲线重新校准，而不是机械相信原始 p。",
            "浅模型、强正则和时间外 test 是为了降低金融机器学习常见的过拟合风险。",
        ],
    )
    add_table(
        doc,
        ["指标", "PR-AUC", "PR-AUC 提升", "P@1%", "P@1% 提升", "lift@1%"],
        [
            ["LBC 单独 test", "0.0840", "-", "9.4%", "-", "5.9x"],
            ["D1 Meta test", "0.1116", "+32.8%", "17.0%", "+80.2%", "10.6x"],
        ],
    )

    heading(doc, "4. 为什么 D1 有提高")
    para(
        doc,
        "提升有两部分来源，必须分清：第一是可靠性较高的 LBC 概率再校准；第二是多方法融合的小增量。"
        "根据 gain/SHAP，当前 D1 的贡献高度集中在 lbc_prob，说明它更多是在把 LBC 分数重新映射为更适合 top-rank 的排序分，"
        "而不是五方法均衡投票。"
    )
    add_table(
        doc,
        ["特征", "gain", "解释", "SHAP"],
        [
            ["lbc_prob", "18,252,100", "约 98.6% 的 gain，主导排序", "|SHAP| 3.4366"],
            ["cl_hit", "121,588", "小幅同步确认", "|SHAP| 0.0164"],
            ["rs_hit", "2,417", "贡献很小", "|SHAP| 0.0338"],
            ["n_hits", "3,012", "贡献很小", "|SHAP| 0.0359"],
            ["xg_hit", "184", "近似为零，和 LBC 标签时间错位", "|SHAP| 0.0006"],
            ["db_hit", "0", "当前没有贡献", "|SHAP| 0.0000"],
        ],
    )
    para(
        doc,
        "因此，P@top1% 从 9.4% 到 17.0% 是 test 段真实测出的提升；但不能把它解释成“80% 提升主要来自五方法共振”。"
        "更准确的说法是：D1 找到了 LBC 概率曲线中更有价值的高分区间，并由 CL/RS/n_hits 提供少量同步确认。"
    )

    heading(doc, "5. D2 板块共振原理")
    para(
        doc,
        "D2 不是监督学习模型，而是交易语义 overlay。它基于一个实盘上合理的假设：A 股上涨常以行业或主题轮动出现，"
        "同一行业多只股票同时被不同方法命中，通常比孤立个股信号更有资金承接。"
    )
    add_table(
        doc,
        ["规则", "分数"],
        [
            ["同行业命中股票数 ≥ 5", "+30"],
            ["同行业命中股票数 ≥ 3", "+20"],
            ["同行业命中股票数 ≥ 2", "+10"],
            ["孤立命中", "+0"],
        ],
    )
    para(
        doc,
        "20260424 的 D2 结果显示化学制药 12 只、汽车配件 10 只、元器件和专用机械也有聚集，说明当日候选不是完全随机散点。"
        "D2 的意义是把“个股像底”提升到“板块也在动”的系统级确认。"
    )
    add_table(
        doc,
        ["代码", "名称", "行业", "命中方法", "行业命中数", "共振分"],
        sector.head(12)[["code", "name", "industry", "methods", "sector_n", "sector_resonance_score"]].values.tolist(),
    )

    heading(doc, "6. 提高的意义是否可靠")
    para(doc, "结论：D1 的 test 提升具有统计意义，但实盘可靠性仍需要跟踪确认；D2 的逻辑合理，但目前还不是经过独立回测证明的 alpha。")
    bullets(
        doc,
        [
            "可靠点 1：test 段 348,510 个样本、5,574 个正例，Top 1% 约 3,485 个样本，样本量足够。",
            "可靠点 2：时间切分严格，test 为 2025-07 到 2026-03 的未见样本，降低了常规数据泄露风险。",
            "可靠点 3：LBC 单独与 D1 Meta 的 P@1% 约从 9.4% 到 17.0%，按二项分布近似，置信区间基本分离。",
            "保留点 1：train PR-AUC 0.4785 明显高于 val/test，说明模型仍受 regime 和过拟合影响，不能用 train 表现判断实盘。",
            "保留点 2：特征贡献 98% 以上来自 lbc_prob，XG/DB 当日对齐几乎没有贡献，五方法融合还需要时间窗口对齐和 ablation。",
            "保留点 3：D2 尚未作为特征进入时间外训练，也未做 sector_resonance 的独立回测，只能作为排序和风控辅助。",
        ],
    )
    para(
        doc,
        "实际使用建议：当前阶段可以用 D1 Top 10 作为主候选，用 D2 + 资金流做二次过滤和仓位调整；"
        "不要把 D2 当硬 alpha，也不要因为 Meta 分很高就忽略 D3 黑天鹅排除。"
    )

    heading(doc, "7. 20260424 当日 Meta Top 20")
    rows = []
    for _, row in meta.head(20).iterrows():
        rows.append(
            [
                row["code"],
                row["name"],
                f"{row['rec_close']:.2f}",
                f"{row['lbc_p']:.3f}",
                int(row["xg"]),
                int(row["db"]),
                int(row["cl"]),
                int(row["rs"]),
                int(row["n_hits"]),
                f"{row['meta_p']:.3f}",
            ]
        )
    add_table(doc, ["代码", "名称", "收盘", "LBC p", "XG", "DB", "CL", "RS", "命中数", "Meta p"], rows)

    heading(doc, "8. 下一步 D3 的定位")
    para(
        doc,
        "D3 反向 LBC 的目标是识别未来 5 日内可能出现 -10% 级别暴跌的股票。它不追求多赚，而是追求少踩坑："
        "任何 D1/D2 推荐如果同时被 D3 标为高风险，应直接排除或显著降仓。"
    )
    bullets(
        doc,
        [
            "建议 label：min(low[d+1..d+5]) / open[d+1] <= 0.90。",
            "建议特征：复用 LBC 因果窗口特征，必要时增加放量下跌、长上影、破位、资金净流出、估值和流动性异常等风险特征。",
            "建议评估：PR-AUC、P@top1%、D1 候选内风险召回率、误杀率，以及排除后组合最大回撤是否下降。",
        ],
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
