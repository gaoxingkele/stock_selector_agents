#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v6/v7B/v7C 三组 60 日对齐回测对比分析

输出：
- 按 proposal §2.2 标准的对比表
- 多周期（T+3/T+5/T+8/T+10/T+20/T+60）对比
- 月度分布
- 按日胜率分布直方
"""
import json
from pathlib import Path
from statistics import median, mean
from collections import defaultdict

BASE = Path(__file__).parent.parent.parent.parent / "output" / "backtest_history"
PERIODS = [3, 5, 8, 10, 20, 60]


def load_dated(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {r["cutoff_date"]: r for r in raw}


def per_day_stats(result: dict, period: int):
    """某日某周期：日胜率 + 日平均收益"""
    perf = (result.get("perf_l1") or {}).get("stocks", [])
    rets = [s.get(f"return_t{period}") for s in perf
            if s.get(f"return_t{period}") is not None]
    if not rets:
        return None
    win = sum(1 for v in rets if v > 0) / len(rets)
    avg = sum(rets) / len(rets)
    return {"win": win, "avg": avg, "n": len(rets)}


def summarize(dated: dict, dates: list, period: int):
    """对齐日期集上，返回按日胜率/收益统计"""
    wins, avgs = [], []
    low_days = 0
    for d in dates:
        r = dated.get(d)
        if not r:
            continue
        s = per_day_stats(r, period)
        if s is None:
            continue
        wins.append(s["win"])
        avgs.append(s["avg"])
        if s["win"] < 0.40:
            low_days += 1
    if not wins:
        return None
    return {
        "n":             len(wins),
        "avg_winrate":   mean(wins),
        "med_winrate":   median(wins),
        "avg_return":    mean(avgs),
        "med_return":    median(avgs),
        "low_day_ratio": low_days / len(wins),
    }


def monthly_breakdown(dated: dict, dates: list, period: int):
    """按月聚合日胜率均值"""
    by_month = defaultdict(list)
    for d in dates:
        r = dated.get(d)
        if not r:
            continue
        s = per_day_stats(r, period)
        if s is None:
            continue
        m = d[:6]
        by_month[m].append(s["win"])
    return {m: mean(v) for m, v in sorted(by_month.items())}


def avg_selection_count(dated: dict, dates: list):
    counts = [dated[d]["l1_count"] for d in dates if d in dated]
    return mean(counts) if counts else 0


def main():
    v6  = load_dated(BASE / "results.json")
    v7b = load_dated(BASE / "results_v7B.json")
    v7c = load_dated(BASE / "results_v7C.json")

    # 三组共同日期集
    common = sorted(set(v6) & set(v7b) & set(v7c))
    print(f"三组共同日期数: {len(common)}\n")

    # 主对比表（T+5）
    print("="*80)
    print(f"{'组':8} {'n':>4} {'平均胜率':>10} {'中位胜率':>10} {'平均收益':>10} {'中位收益':>10} {'胜率<40%占比':>14} {'平均L1数':>10}")
    print("="*80)
    for label, d in [("v6", v6), ("v7B", v7b), ("v7C", v7c)]:
        s = summarize(d, common, 5)
        if s is None:
            continue
        cnt = avg_selection_count(d, common)
        print(f"{label:8} {s['n']:>4} {s['avg_winrate']*100:>9.1f}% {s['med_winrate']*100:>9.1f}% "
              f"{s['avg_return']:>+9.2f}% {s['med_return']:>+9.2f}% {s['low_day_ratio']*100:>13.1f}% {cnt:>10.1f}")

    # 多周期对比（中位数胜率）
    print(f"\n{'='*80}")
    print("多周期中位数胜率对比")
    print("="*80)
    header = f"{'周期':8}" + "".join(f"{lab:>12}" for lab in ["v6", "v7B", "v7C", "v7B-v6", "v7C-v6"])
    print(header)
    for p in PERIODS:
        row = f"T+{p:<5}"
        s6  = summarize(v6, common, p)
        s7b = summarize(v7b, common, p)
        s7c = summarize(v7c, common, p)
        if not (s6 and s7b and s7c):
            continue
        a = s6["med_winrate"]*100
        b = s7b["med_winrate"]*100
        c = s7c["med_winrate"]*100
        row += f"{a:>11.1f}%{b:>11.1f}%{c:>11.1f}%{b-a:>+11.2f}{c-a:>+11.2f}"
        print(row)

    # 多周期收益对比（中位数）
    print(f"\n{'='*80}")
    print("多周期中位数收益对比 (%)")
    print("="*80)
    print(header)
    for p in PERIODS:
        s6  = summarize(v6, common, p)
        s7b = summarize(v7b, common, p)
        s7c = summarize(v7c, common, p)
        if not (s6 and s7b and s7c):
            continue
        a = s6["med_return"]
        b = s7b["med_return"]
        c = s7c["med_return"]
        row = f"T+{p:<5}"
        row += f"{a:>+11.2f}%{b:>+11.2f}%{c:>+11.2f}%{b-a:>+11.2f}{c-a:>+11.2f}"
        print(row)

    # 月度分布
    print(f"\n{'='*80}")
    print("月度 T+5 日胜率（按月平均）")
    print("="*80)
    m6  = monthly_breakdown(v6, common, 5)
    m7b = monthly_breakdown(v7b, common, 5)
    m7c = monthly_breakdown(v7c, common, 5)
    all_m = sorted(set(m6) | set(m7b) | set(m7c))
    print(f"{'月份':10}{'v6':>10}{'v7B':>10}{'v7C':>10}{'v7B-v6':>10}{'v7C-v6':>10}")
    for m in all_m:
        a = m6.get(m, float('nan'))
        b = m7b.get(m, float('nan'))
        c = m7c.get(m, float('nan'))
        diff_b = (b-a)*100 if a==a and b==b else float('nan')
        diff_c = (c-a)*100 if a==a and c==c else float('nan')
        print(f"{m:10}{a*100:>9.1f}%{b*100:>9.1f}%{c*100:>9.1f}%{diff_b:>+9.1f}{diff_c:>+9.1f}")

    # proposal 通过标准
    print(f"\n{'='*80}")
    print("proposal §2.2 通过标准检查")
    print("="*80)
    for label, d in [("v6", v6), ("v7B", v7b), ("v7C", v7c)]:
        s = summarize(d, common, 5)
        tgt_med = "PASS" if s["med_winrate"]*100 >= 54 else "FAIL"
        tgt_low = "PASS" if s["low_day_ratio"]*100 <= 25 else "FAIL"
        print(f"{label}: T+5 中位胜率 {s['med_winrate']*100:.1f}% (≥54%? {tgt_med})   "
              f"胜率<40%占比 {s['low_day_ratio']*100:.1f}% (≤25%? {tgt_low})")


if __name__ == "__main__":
    main()
