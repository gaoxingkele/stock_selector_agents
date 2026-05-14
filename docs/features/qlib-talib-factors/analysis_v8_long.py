#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v6 vs v8 长样本（146 天）对照分析

输出：
- 主对比表（T+5）
- 多周期（T+3/T+5/T+8/T+10/T+20/T+60）对比
- 月度分布
- 60 天 vs 146 天稳定性比较（验证非 sample bias）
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
    perf = (result.get("perf_l1") or {}).get("stocks", [])
    rets = [s.get(f"return_t{period}") for s in perf
            if s.get(f"return_t{period}") is not None]
    if not rets:
        return None
    win = sum(1 for v in rets if v > 0) / len(rets)
    avg = sum(rets) / len(rets)
    return {"win": win, "avg": avg, "n": len(rets)}


def summarize(dated: dict, dates: list, period: int):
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


def print_main_table(label_pairs, common, period=5):
    print("="*92)
    print(f"主对比表 (T+{period}, 共同日期 {len(common)})")
    print("="*92)
    print(f"{'组':8} {'n':>4} {'平均胜率':>10} {'中位胜率':>10} {'平均收益':>10} {'中位收益':>10} {'低日占比':>10} {'平均L1':>10}")
    for label, d in label_pairs:
        s = summarize(d, common, period)
        if s is None:
            continue
        cnt = avg_selection_count(d, common)
        print(f"{label:8} {s['n']:>4} {s['avg_winrate']*100:>9.1f}% {s['med_winrate']*100:>9.1f}% "
              f"{s['avg_return']:>+9.2f}% {s['med_return']:>+9.2f}% {s['low_day_ratio']*100:>9.1f}% {cnt:>10.1f}")


def print_multi_period(label_pairs, common):
    print(f"\n{'='*92}")
    print("多周期中位数胜率 (%)")
    print("="*92)
    labels = [l for l, _ in label_pairs]
    header = f"{'周期':8}" + "".join(f"{lab:>12}" for lab in labels) + f"{'v8-v6':>12}"
    print(header)
    for p in PERIODS:
        stats = {l: summarize(d, common, p) for l, d in label_pairs}
        if any(s is None for s in stats.values()):
            continue
        row = f"T+{p:<5}"
        for l in labels:
            row += f"{stats[l]['med_winrate']*100:>11.1f}%"
        diff = (stats["v8"]["med_winrate"] - stats["v6"]["med_winrate"]) * 100
        row += f"{diff:>+11.2f}"
        print(row)

    print(f"\n{'='*92}")
    print("多周期中位数收益 (%)")
    print("="*92)
    print(header)
    for p in PERIODS:
        stats = {l: summarize(d, common, p) for l, d in label_pairs}
        if any(s is None for s in stats.values()):
            continue
        row = f"T+{p:<5}"
        for l in labels:
            row += f"{stats[l]['med_return']:>+11.2f}%"
        diff = stats["v8"]["med_return"] - stats["v6"]["med_return"]
        row += f"{diff:>+11.2f}"
        print(row)


def print_monthly(label_pairs, common, period=5):
    print(f"\n{'='*92}")
    print(f"月度 T+{period} 日胜率 (按月平均)")
    print("="*92)
    monthly = {l: monthly_breakdown(d, common, period) for l, d in label_pairs}
    all_m = sorted(set().union(*[set(m) for m in monthly.values()]))
    labels = [l for l, _ in label_pairs]
    header = f"{'月份':10}" + "".join(f"{lab:>10}" for lab in labels) + f"{'v8-v6':>10}"
    print(header)
    for m in all_m:
        row = f"{m:10}"
        v6 = monthly["v6"].get(m, float('nan'))
        v8 = monthly["v8"].get(m, float('nan'))
        for l in labels:
            v = monthly[l].get(m, float('nan'))
            row += f"{v*100:>9.1f}%" if v == v else f"{'-':>10}"
        diff = (v8 - v6) * 100 if v6 == v6 and v8 == v8 else float('nan')
        row += f"{diff:>+9.1f}" if diff == diff else f"{'-':>10}"
        print(row)


def print_sample_stability():
    """对比 60 天集 vs 146 天集，证明非 sample bias"""
    print(f"\n{'='*92}")
    print("Sample stability: 60 天 vs 146 天 (T+5 中位胜率)")
    print("="*92)
    v6  = load_dated(BASE / "results.json")
    v8  = load_dated(BASE / "results_v8.json")
    v7c = load_dated(BASE / "results_v7C.json")

    common_60 = sorted(set(v6) & set(v8) & set(v7c))
    common_146 = sorted(set(v6) & set(v8))

    print(f"{'集合':20} {'n':>6} {'v6':>10} {'v8':>10} {'差值':>10}")
    for label, common in [("60天 (v7C 对齐)", common_60), ("146 天 (v6 main)", common_146)]:
        s6 = summarize(v6, common, 5)
        s8 = summarize(v8, common, 5)
        if s6 is None or s8 is None:
            continue
        a = s6["med_winrate"] * 100
        b = s8["med_winrate"] * 100
        print(f"{label:20} {len(common):>6} {a:>9.1f}% {b:>9.1f}% {b-a:>+9.2f}")


def main():
    v6  = load_dated(BASE / "results.json")
    v8  = load_dated(BASE / "results_v8.json")

    common = sorted(set(v6) & set(v8))
    print(f"v6 main vs v8 共同日期: {len(common)}\n")
    if len(common) < 100:
        print(f"  [警告] 共同日期不足 100，v8 长样本回测可能未完成")

    pairs = [("v6", v6), ("v8", v8)]
    print_main_table(pairs, common, period=5)
    print_multi_period(pairs, common)
    print_monthly(pairs, common, period=5)
    print_sample_stability()


if __name__ == "__main__":
    main()
