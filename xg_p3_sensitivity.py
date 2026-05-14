#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XG 加分系数 (P3) 敏感性分析

输入：output/backtest_history/results.json （含 xg_hit + xg_bonus_used 字段）

输出两组分析：
  A) 已入选 Top 5% 中 XG=True 子集 vs XG=False 子集的 T+N 表现
     → 直接回答"XG 软加分这个机制是否有用"
  B) 模拟反推：扣除当时使用的 P3 加分后，XG=True 票在 Top 5% 内的排名变化
     → 间接评估"P3 应该多大"
"""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

RESULTS_PATH = Path("output/backtest_history/results.json")
EVAL_PERIODS = [3, 5, 8, 10, 20, 30, 40, 50, 60]


def load_results() -> List[Dict]:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"{RESULTS_PATH} 不存在 — 先跑 historical_backtest.py")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def split_by_xg(results: List[Dict]) -> Dict:
    """对每天的 perf_l1.stocks 切片为 XG / non-XG 两组，汇总 T+N 表现"""
    xg_returns = {p: [] for p in EVAL_PERIODS}
    non_returns = {p: [] for p in EVAL_PERIODS}
    daily_xg_count = []
    daily_non_count = []

    for day in results:
        perf = day.get("perf_l1")
        if not perf or not perf.get("stocks"):
            continue
        details = day.get("l1_details", {})
        xg_codes = {c for c, d in details.items() if d.get("xg_hit")}

        n_xg, n_non = 0, 0
        for s in perf["stocks"]:
            code = s["code"]
            is_xg = code in xg_codes
            if is_xg:
                n_xg += 1
            else:
                n_non += 1
            for p in EVAL_PERIODS:
                v = s.get(f"return_t{p}")
                if v is None:
                    continue
                (xg_returns if is_xg else non_returns)[p].append(v)
        daily_xg_count.append(n_xg)
        daily_non_count.append(n_non)

    def summarize(rets_dict):
        out = {}
        for p, rets in rets_dict.items():
            if not rets:
                out[p] = None
                continue
            wins = [r for r in rets if r > 0]
            out[p] = {
                "n": len(rets),
                "win_rate": round(len(wins) / len(rets) * 100, 1),
                "avg_return": round(float(np.mean(rets)), 2),
                "median": round(float(np.median(rets)), 2),
                "std": round(float(np.std(rets, ddof=1)) if len(rets) > 1 else 0, 2),
            }
        return out

    return {
        "xg_summary": summarize(xg_returns),
        "non_summary": summarize(non_returns),
        "n_dates_with_xg": sum(1 for x in daily_xg_count if x > 0),
        "total_dates": len(daily_xg_count),
        "total_xg": sum(daily_xg_count),
        "total_non": sum(daily_non_count),
    }


def rank_change_simulation(results: List[Dict]) -> Dict:
    """
    对每天 Top 5% 里 XG=True 的票：
      - 当前排名（按 quant_score + pattern_score 降序）
      - 扣除当时的 xg_bonus 后的排名
    汇总：XG 票平均"被加分提升的位次"
    """
    rank_lifts = []
    for day in results:
        details = day.get("l1_details", {})
        bonus = day.get("xg_bonus_used", 0.0)
        if not details or bonus <= 0:
            continue

        items = []
        for code, d in details.items():
            qs = d.get("quant_score", 0) or 0
            ps = d.get("pattern_score", 0) or 0
            xg = bool(d.get("xg_hit", False))
            ps_raw = ps - bonus if xg else ps
            items.append({"code": code, "qs": qs, "ps": ps,
                          "ps_raw": ps_raw, "xg": xg})

        # 当前排名（含 bonus）
        cur_sorted = sorted(items, key=lambda x: -(x["qs"] + x["ps"]))
        cur_rank = {x["code"]: i for i, x in enumerate(cur_sorted)}

        # 扣 bonus 后的虚拟排名
        raw_sorted = sorted(items, key=lambda x: -(x["qs"] + x["ps_raw"]))
        raw_rank = {x["code"]: i for i, x in enumerate(raw_sorted)}

        for x in items:
            if x["xg"]:
                lift = raw_rank[x["code"]] - cur_rank[x["code"]]
                rank_lifts.append(lift)

    if not rank_lifts:
        return {"n": 0}

    arr = np.array(rank_lifts)
    return {
        "n": len(arr),
        "mean_rank_lift": round(float(arr.mean()), 1),
        "median_rank_lift": int(np.median(arr)),
        "max_rank_lift": int(arr.max()),
        "pct_lifted_into_top": round(float((arr > 0).sum()) / len(arr) * 100, 1),
    }


def write_report(split: Dict, rank: Dict, out_md: Path):
    lines = ["# XG 软加分敏感性分析报告", ""]
    lines.append(f"## A) Top 5% 内 XG=True vs XG=False 表现对比")
    lines.append("")
    lines.append(f"- 总回测日: {split['total_dates']}, 含 XG 命中: {split['n_dates_with_xg']}")
    lines.append(f"- Top 5% 内 XG=True 总数: {split['total_xg']}, XG=False: {split['total_non']}")
    lines.append("")
    lines.append("| 周期 | XG胜率 | XG均值 | XG中位 | non胜率 | non均值 | non中位 | Δ胜率 | Δ均值 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in EVAL_PERIODS:
        x = split["xg_summary"].get(p)
        n = split["non_summary"].get(p)
        if not x or not n:
            continue
        d_wr = round(x["win_rate"] - n["win_rate"], 1)
        d_av = round(x["avg_return"] - n["avg_return"], 2)
        lines.append(
            f"| T+{p} | {x['win_rate']}% | {x['avg_return']:+.2f}% | {x['median']:+.2f}% | "
            f"{n['win_rate']}% | {n['avg_return']:+.2f}% | {n['median']:+.2f}% | "
            f"{d_wr:+.1f}pp | {d_av:+.2f}% |"
        )

    lines += ["", "## B) XG 加分对排名提升幅度（已用 P3 = 30）", ""]
    if rank.get("n", 0) == 0:
        lines.append("无 xg_hit 数据或 xg_bonus_used = 0")
    else:
        lines.append(f"- 入选 Top 5% 的 XG=True 票数: **{rank['n']}**")
        lines.append(f"- 平均排名提升: **{rank['mean_rank_lift']}** 位")
        lines.append(f"- 中位排名提升: {rank['median_rank_lift']} 位")
        lines.append(f"- 最大排名提升: {rank['max_rank_lift']} 位")
        lines.append(f"- 因 XG 加分挤入更高位次的票占比: **{rank['pct_lifted_into_top']}%**")
        lines.append("")
        lines.append("解读：")
        lines.append("- 若『平均提升 < 5 位』且『挤入比例 < 20%』 → P3 偏小，可上调")
        lines.append("- 若『平均提升 > 30 位』且『挤入比例 > 80%』 → P3 过大，会冲淡其他因子")
        lines.append("- 当前数据用于评估 P3=30 是否合理")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告: {out_md}")


def main():
    results = load_results()
    print(f"加载 {len(results)} 天回测结果")

    split = split_by_xg(results)
    rank = rank_change_simulation(results)

    out = Path("output/xang_p3_sensitivity.md")
    write_report(split, rank, out)

    # 控制台速览
    print("\n=== A) Top 5% 内 XG vs non-XG ===")
    for p in EVAL_PERIODS:
        x = split["xg_summary"].get(p)
        n = split["non_summary"].get(p)
        if not x or not n:
            continue
        print(f"  T+{p:>2}: XG胜率={x['win_rate']:>5}% XG均值={x['avg_return']:>+6}% | "
              f"non胜率={n['win_rate']:>5}% non均值={n['avg_return']:>+6}% | "
              f"Δ均值={x['avg_return']-n['avg_return']:>+5.2f}%")

    print("\n=== B) XG 加分排名提升 ===")
    if rank.get("n"):
        print(f"  入选 Top 5% 的 XG 票数: {rank['n']}")
        print(f"  平均提升: {rank['mean_rank_lift']} 位 | 中位: {rank['median_rank_lift']} 位")
        print(f"  挤入更高位次比例: {rank['pct_lifted_into_top']}%")


if __name__ == "__main__":
    main()
