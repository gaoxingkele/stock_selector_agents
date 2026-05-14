#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V4-mini 分段分析

按 PIT 市值 / PE 分段，看 V4-mini Top N 的:
  - 命中率 (label=1)
  - T+5/10/20 平均收益
  - max_dd 控制
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent

# 市值分段（亿元）
MV_BINS = [0, 30, 50, 100, 300, 1000, 100000]
MV_LABELS = ["<30", "30-50", "50-100", "100-300", "300-1000", ">1000"]

# PE 分段
PE_BINS = [0, 15, 25, 40, 60, 100, 1e9]
PE_LABELS = ["亏损/PE<15", "15-25", "25-40", "40-60", "60-100", ">100"]


def main():
    df = pd.read_csv(BASE / "output" / "v4_mini_backtest_36m.csv", dtype={"code": str})
    df["code"] = df["code"].str.zfill(6)
    print(f"[加载] {len(df)} 行")
    print(f"  市值有值: {df.mv_yi.notna().sum()}, PE 有值: {df.pe.notna().sum()}")

    # 分桶
    df["mv_bin"] = pd.cut(df["mv_yi"], bins=MV_BINS, labels=MV_LABELS, right=False)
    df["pe_bin"] = pd.cut(df["pe"], bins=PE_BINS, labels=PE_LABELS, right=False)

    # 取每日 Top 20 by v4_score
    df = df.sort_values(["date","v4_score"], ascending=[True, False])
    df["rank"] = df.groupby("date").cumcount() + 1
    top_n = 20
    top_df = df[df["rank"] <= top_n].copy()
    print(f"\n每日 Top {top_n}: {len(top_df)} 行")

    # ── 总体表现 ──
    print(f"\n=== Top {top_n} 总体 ===")
    print(f"  命中率: {top_df.label.mean()*100:.1f}%")
    print(f"  r5  均值: {top_df.r5.mean():.2f}%, 中位 {top_df.r5.median():.2f}%")
    print(f"  r10 均值: {top_df.r10.mean():.2f}%, 中位 {top_df.r10.median():.2f}%")
    print(f"  r20 均值: {top_df.r20.mean():.2f}%, 中位 {top_df.r20.median():.2f}%")
    print(f"  max_dd 均值: {top_df.max_dd.mean():.2f}%")

    # ── 市值分段 ──
    print(f"\n=== 市值分段 (Top {top_n}) ===")
    grp = top_df.groupby("mv_bin", observed=True).agg(
        n=("label", "count"),
        hit_rate=("label", "mean"),
        r5=("r5", "mean"),
        r10=("r10", "mean"),
        r20=("r20", "mean"),
        max_dd=("max_dd", "mean"),
    ).reset_index()
    grp["hit_rate"] = (grp["hit_rate"] * 100).round(1).astype(str) + "%"
    for c in ["r5","r10","r20","max_dd"]:
        grp[c] = grp[c].round(2)
    print(grp.to_string(index=False))

    # ── PE 分段 ──
    print(f"\n=== PE 分段 (Top {top_n}) ===")
    grp = top_df.groupby("pe_bin", observed=True).agg(
        n=("label", "count"),
        hit_rate=("label", "mean"),
        r5=("r5", "mean"),
        r10=("r10", "mean"),
        r20=("r20", "mean"),
        max_dd=("max_dd", "mean"),
    ).reset_index()
    grp["hit_rate"] = (grp["hit_rate"] * 100).round(1).astype(str) + "%"
    for c in ["r5","r10","r20","max_dd"]:
        grp[c] = grp[c].round(2)
    print(grp.to_string(index=False))

    # ── 市值 × PE 交叉 ──
    print(f"\n=== 市值 × PE 交叉表 (Top {top_n} 命中率) ===")
    cross = top_df.groupby(["mv_bin","pe_bin"], observed=True).agg(
        n=("label", "count"),
        hit_rate=("label", "mean"),
        r20=("r20", "mean"),
    ).reset_index()
    cross["hit_rate"] = (cross["hit_rate"] * 100).round(1)
    cross["r20"] = cross["r20"].round(2)
    pivot_hit = cross.pivot(index="mv_bin", columns="pe_bin", values="hit_rate")
    pivot_r20 = cross.pivot(index="mv_bin", columns="pe_bin", values="r20")
    pivot_n = cross.pivot(index="mv_bin", columns="pe_bin", values="n")
    print("\n命中率 (%):")
    print(pivot_hit.to_string())
    print("\nr20 平均收益 (%):")
    print(pivot_r20.to_string())
    print("\n样本数:")
    print(pivot_n.to_string())

    # ── 写 markdown 报告 ──
    out_md = BASE / "output" / "v4_mini_segment_analysis.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# V4-mini 全面回测 + 分段分析\n\n")
        f.write(f"- 数据: 3 年 LBC 样本 (149 万)\n")
        f.write(f"- 过滤: PIT mv ∈ [20亿, 1000亿], PE < 60, 非 ST\n")
        f.write(f"- V4-mini 评分总样本: {len(df)}, 每日 Top {top_n}\n\n")

        f.write(f"## 总体表现 (每日 Top {top_n})\n\n")
        f.write(f"- 命中率: {top_df.label.mean()*100:.1f}%\n")
        f.write(f"- r5 均: {top_df.r5.mean():.2f}%, 中位 {top_df.r5.median():.2f}%\n")
        f.write(f"- r10 均: {top_df.r10.mean():.2f}%, 中位 {top_df.r10.median():.2f}%\n")
        f.write(f"- r20 均: {top_df.r20.mean():.2f}%, 中位 {top_df.r20.median():.2f}%\n")
        f.write(f"- max_dd 均: {top_df.max_dd.mean():.2f}%\n\n")

        f.write(f"## 市值分段\n\n")
        grp_mv = top_df.groupby("mv_bin", observed=True).agg(
            n=("label","count"), hit=("label","mean"),
            r5=("r5","mean"), r10=("r10","mean"), r20=("r20","mean"),
            dd=("max_dd","mean")).reset_index()
        f.write("| 市值(亿) | n | 命中率 | r5 | r10 | r20 | max_dd |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for _, r in grp_mv.iterrows():
            f.write(f"| {r['mv_bin']} | {int(r['n'])} | {r['hit']*100:.1f}% | "
                    f"{r['r5']:+.2f}% | {r['r10']:+.2f}% | {r['r20']:+.2f}% | {r['dd']:+.2f}% |\n")

        f.write(f"\n## PE 分段\n\n")
        grp_pe = top_df.groupby("pe_bin", observed=True).agg(
            n=("label","count"), hit=("label","mean"),
            r5=("r5","mean"), r10=("r10","mean"), r20=("r20","mean"),
            dd=("max_dd","mean")).reset_index()
        f.write("| PE | n | 命中率 | r5 | r10 | r20 | max_dd |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for _, r in grp_pe.iterrows():
            f.write(f"| {r['pe_bin']} | {int(r['n'])} | {r['hit']*100:.1f}% | "
                    f"{r['r5']:+.2f}% | {r['r10']:+.2f}% | {r['r20']:+.2f}% | {r['dd']:+.2f}% |\n")

        f.write(f"\n## 市值 × PE 交叉 (命中率 %)\n\n")
        f.write(pivot_hit.to_markdown() + "\n")
        f.write(f"\n## 市值 × PE 交叉 (r20 收益 %)\n\n")
        f.write(pivot_r20.to_markdown() + "\n")
    print(f"\n→ {out_md}")


if __name__ == "__main__":
    main()
