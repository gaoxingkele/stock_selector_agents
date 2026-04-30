#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
资金流综合评分（合并 A/C 类，扣除 B 类）— 0-100 分

输入: output/moneyflow_grids/_signal_summary.csv
输出:
  output/moneyflow_grids/_score.csv
  控制台 Top 20 / Bottom 10
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
SRC = BASE / "output" / "moneyflow_grids" / "_signal_summary.csv"
DST = BASE / "output" / "moneyflow_grids" / "_score.csv"


def amount_tier(x, thresholds):
    """按阈值分档打分。thresholds = [(threshold, points), ...] 降序"""
    for thr, pt in thresholds:
        if x >= thr:
            return pt
    return 0


def score_row(r):
    parts = {}

    # 1) 机构吸筹 (40 max)
    # 1a) 连续天数 (30 max)
    parts["s_elg_days"] = r.elg_pos_days * 6
    # 1b) 累计金额档位（万元）(10 max)
    parts["s_elg_amt"] = amount_tier(max(r.elg_last5, 0), [
        (10000, 10), (5000, 7), (2000, 5), (500, 3), (0, 1)])
    if r.elg_last5 < 0:
        parts["s_elg_amt"] = 0
        parts["s_elg_days"] *= 0.3  # 净流出但有几天正流入仍小幅给分

    # 2) 游资跟进 (15 max)
    parts["s_lg_days"] = r.lg_pos_days * 2
    parts["s_lg_amt"] = amount_tier(max(r.lg_last5, 0), [
        (5000, 5), (1000, 3), (0, 1)])
    if r.lg_last5 < 0:
        parts["s_lg_amt"] = 0
        parts["s_lg_days"] *= 0.3

    # 3) 散户出逃加分 (15 max)
    if r.sm_last5 <= -5000:
        parts["s_retail"] = 15
    elif r.sm_last5 <= -1000:
        parts["s_retail"] = 10
    elif r.sm_last5 < 0:
        parts["s_retail"] = 5
    elif r.sm_last5 < 2000:
        parts["s_retail"] = 0
    else:
        parts["s_retail"] = -5  # 散户在大幅买，轻惩

    # 4) 主力加速度 (30 max)
    if r.main_last5 > 0:
        accel = r.main_last5 / max(abs(r.main_prev5), 1)
        if accel >= 10:
            parts["s_accel"] = 30
        elif accel >= 5:
            parts["s_accel"] = 20
        elif accel >= 2:
            parts["s_accel"] = 12
        elif accel >= 1:
            parts["s_accel"] = 6
        else:
            parts["s_accel"] = 3
    else:
        parts["s_accel"] = 0

    # 5) B 级散户接盘惩罚 (-30)
    if r.elg_last5 < 0 and r.lg_last5 < 0 and r.sm_last5 > 0:
        parts["s_penalty"] = -30
    else:
        parts["s_penalty"] = 0

    total = sum(parts.values())
    parts["score"] = max(0, min(100, total))   # clamp [0, 100]
    return parts


def main():
    df = pd.read_csv(SRC, dtype={"code": str})
    df["code"] = df["code"].str.zfill(6)

    scores = df.apply(score_row, axis=1, result_type="expand")
    df = pd.concat([df, scores], axis=1)
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df.to_csv(DST, index=False, encoding="utf-8-sig")

    print(f"[评分完成] {len(df)} 只")
    print(f"\n=== Top 20 资金流综合分 ===")
    cols = ["code","name","methods","score","elg_pos_days","elg_last5",
            "lg_last5","sm_last5","main_last5","main_prev5"]
    print(df.head(20)[cols].to_string(index=False))

    print(f"\n=== Bottom 10（资金面最差）===")
    print(df.tail(10).sort_values("score")[cols].to_string(index=False))

    print(f"\n=== 分数分布 ===")
    bins = [0, 20, 40, 60, 80, 100]
    labels = ["0-20", "20-40", "40-60", "60-80", "80-100"]
    df["bin"] = pd.cut(df["score"], bins=bins, labels=labels, include_lowest=True)
    print(df["bin"].value_counts().sort_index().to_string())

    # 关键阈值
    print(f"\n=== 阈值统计 ===")
    print(f"  分数 >= 80（强买）: {(df.score >= 80).sum()} 只")
    print(f"  分数 >= 60（关注）: {(df.score >= 60).sum()} 只")
    print(f"  分数 < 20（避免）: {(df.score < 20).sum()} 只")

    # 与方法交叉
    print(f"\n=== 各方法平均分 ===")
    for m in ["LBC", "XG-bull", "DB_precursor", "CL_precursor"]:
        sub = df[df.methods.str.contains(m, na=False)]
        print(f"  {m}: n={len(sub)}, mean_score={sub.score.mean():.1f}, "
              f">=60: {(sub.score>=60).sum()}, <20: {(sub.score<20).sum()}")

    print(f"\n→ {DST}")


if __name__ == "__main__":
    main()
