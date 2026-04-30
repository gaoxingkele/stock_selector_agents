#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[已弃用 — 2026-04-30]

V4 正式版 = V4-mini + 市值/PE 硬规则。3y 回测验证 mv/PE 调权对 Top 20 影响极小:
  V4-mini 命中率 13.5% → V4 正式版 13.2% (-0.3pp, 实际为微负面)
  原因: V4-mini 已把好票排在前面, Top 20 内调权失效。

保留脚本用于历史对照, 但生产管线不应依赖。请使用 V3_60m 元学习器作为生产模型。

V4 正式版规则 (历史记录):
  甜区 (mv 30-100亿 + PE 15-40):     final_score × 1.10
  最优 (mv 30-50亿 + PE 15-25):      final_score × 1.20
  最优 (mv 30-50亿 + 亏损/PE<15):    final_score × 1.15
  弱区 (mv > 1000亿 OR PE > 100):    final_score × 0.85
  极差 (mv > 1000亿 + PE > 100):     SKIP

输出:
  output/v4_full_backtest_36m.csv
  output/v4_full_segment_analysis.md
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent


def adjust_score(row):
    """按 mv/PE 调整 V4-mini score"""
    s = row["v4_score"]
    mv = row["mv_yi"]
    pe = row["pe"]

    # 极差区：直接排除
    if pd.notna(mv) and pd.notna(pe):
        if mv > 1000 and pe > 100:
            return -1.0, "VETO_MV_PE"

    # 弱区：×0.85
    if pd.notna(mv) and mv > 1000:
        s *= 0.85
    elif pd.notna(pe) and pe > 100:
        s *= 0.85

    # 甜区 / 最优区
    if pd.notna(mv) and pd.notna(pe):
        # 最优: 30-50 亿 × PE 15-25
        if 30 <= mv < 50 and 15 <= pe < 25:
            s *= 1.20
        # 最优: 30-50 亿 × 亏损/PE<15
        elif 30 <= mv < 50 and (pe < 15 or pe < 0):
            s *= 1.15
        # 甜区: 30-100 亿 × PE 15-40
        elif 30 <= mv < 100 and 15 <= pe < 40:
            s *= 1.10

    return s, "OK"


def main():
    print("[加载] V4-mini 回测结果")
    df = pd.read_csv(BASE / "output" / "v4_mini_backtest_36m.csv", dtype={"code": str})
    df["code"] = df["code"].str.zfill(6)
    print(f"  {len(df)} 行")

    # 应用 V4 正式版调整
    print("[计算] V4 正式版评分调整")
    df[["v4_full_score", "status"]] = df.apply(
        lambda r: pd.Series(adjust_score(r)), axis=1)

    # 过滤 SKIP
    valid = df[df["status"] == "OK"].copy()
    print(f"  保留 {len(valid)} 行（剔除 {len(df)-len(valid)} 极差区）")

    # 每日 Top 20
    valid = valid.sort_values(["date","v4_full_score"], ascending=[True, False])
    valid["rank"] = valid.groupby("date").cumcount() + 1
    top = valid[valid["rank"] <= 20].copy()

    print(f"\n=== V4 正式版 Top 20 总体 ===")
    print(f"  样本: {len(top)}")
    print(f"  命中率: {top.label.mean()*100:.1f}%  (V4-mini: 13.5%)")
    print(f"  r5  均: {top.r5.mean():.2f}%  (V4-mini: 4.38%)")
    print(f"  r10 均: {top.r10.mean():.2f}%  (V4-mini: 7.06%)")
    print(f"  r20 均: {top.r20.mean():.2f}%  (V4-mini: 10.80%)")
    print(f"  max_dd 均: {top.max_dd.mean():.2f}%  (V4-mini: -7.90%)")

    # 分段
    MV_BINS=[0,30,50,100,300,1000,1e5]; MV_L=["<30","30-50","50-100","100-300","300-1000",">1000"]
    PE_BINS=[0,15,25,40,60,100,1e9]; PE_L=["亏损/PE<15","15-25","25-40","40-60","60-100",">100"]
    top["mv_bin"] = pd.cut(top["mv_yi"], bins=MV_BINS, labels=MV_L, right=False)
    top["pe_bin"] = pd.cut(top["pe"], bins=PE_BINS, labels=PE_L, right=False)

    print(f"\n=== 市值分段 ===")
    grp = top.groupby("mv_bin", observed=True).agg(
        n=("label","count"), hit=("label","mean"),
        r5=("r5","mean"), r10=("r10","mean"), r20=("r20","mean"),
        dd=("max_dd","mean")).reset_index()
    print(grp.to_string(index=False))

    print(f"\n=== PE 分段 ===")
    grp = top.groupby("pe_bin", observed=True).agg(
        n=("label","count"), hit=("label","mean"),
        r5=("r5","mean"), r10=("r10","mean"), r20=("r20","mean"),
        dd=("max_dd","mean")).reset_index()
    print(grp.to_string(index=False))

    # 保存
    out_csv = BASE / "output" / "v4_full_backtest_36m.csv"
    valid[["date","code","v4_score","v4_full_score","status","lbc_prob","n5d",
           "real_mf","sector_co","concept","risk_p","label","max_dd","r5","r10","r20",
           "mv_yi","pe","rank"]].to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n→ {out_csv}")

    # MD
    out_md = BASE / "output" / "v4_full_segment_analysis.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# V4 正式版回测 — 加入市值×PE 硬规则\n\n")
        f.write("## V4 正式版规则\n")
        f.write("- 30-50亿 × PE 15-25 → score×1.20 (甜区)\n")
        f.write("- 30-50亿 × 亏损/PE<15 → score×1.15\n")
        f.write("- 30-100亿 × PE 15-40 → score×1.10\n")
        f.write("- mv>1000亿 OR PE>100 → score×0.85\n")
        f.write("- mv>1000亿 AND PE>100 → SKIP\n\n")
        f.write("## V4 正式版 vs V4-mini Top 20 对比\n\n")
        f.write("| 指标 | V4-mini | V4 正式版 | Δ |\n")
        f.write("|---|---:|---:|---:|\n")
        f.write(f"| 命中率 | 13.5% | {top.label.mean()*100:.1f}% | "
                f"{(top.label.mean()*100-13.5):+.1f}pp |\n")
        f.write(f"| r5 均 | 4.38% | {top.r5.mean():.2f}% | "
                f"{(top.r5.mean()-4.38):+.2f}pp |\n")
        f.write(f"| r10 均 | 7.06% | {top.r10.mean():.2f}% | "
                f"{(top.r10.mean()-7.06):+.2f}pp |\n")
        f.write(f"| r20 均 | 10.80% | {top.r20.mean():.2f}% | "
                f"{(top.r20.mean()-10.80):+.2f}pp |\n")
        f.write(f"| max_dd | -7.90% | {top.max_dd.mean():.2f}% | "
                f"{(top.max_dd.mean()-(-7.90)):+.2f}pp |\n")
    print(f"→ {out_md}")


if __name__ == "__main__":
    main()
