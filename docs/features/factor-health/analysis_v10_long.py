#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v6 / v8 / v10 三组 146 天长样本对照分析（基于 v6 main 日期集）"""
import json
from pathlib import Path
from statistics import median, mean
from collections import defaultdict

BASE = Path(__file__).parent.parent.parent.parent / "output" / "backtest_history"
PERIODS = [3, 5, 8, 10, 20, 60]


def load_dated(p):
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {r["cutoff_date"]: r for r in raw}


def per_day_stats(result, period):
    perf = (result.get("perf_l1") or {}).get("stocks", [])
    rets = [s.get(f"return_t{period}") for s in perf
            if s.get(f"return_t{period}") is not None]
    if not rets:
        return None
    win = sum(1 for v in rets if v > 0) / len(rets)
    avg = sum(rets) / len(rets)
    return {"win": win, "avg": avg, "n": len(rets)}


def summarize(dated, dates, period):
    wins, avgs = [], []
    low_days = 0
    for d in dates:
        r = dated.get(d)
        if not r: continue
        s = per_day_stats(r, period)
        if s is None: continue
        wins.append(s["win"]); avgs.append(s["avg"])
        if s["win"] < 0.40: low_days += 1
    if not wins: return None
    return {
        "n": len(wins),
        "avg_winrate": mean(wins), "med_winrate": median(wins),
        "avg_return": mean(avgs), "med_return": median(avgs),
        "low_day_ratio": low_days / len(wins),
    }


def avg_l1_count(dated, dates):
    counts = [dated[d]["l1_count"] for d in dates if d in dated]
    return mean(counts) if counts else 0


def main():
    v6  = load_dated(BASE / "results.json")
    v8  = load_dated(BASE / "results_v8.json")
    v10 = load_dated(BASE / "results_v10.json")

    common = sorted(set(v6) & set(v8) & set(v10))
    print(f"v6 / v8 / v10 共同日期: {len(common)}\n")

    pairs = [("v6", v6), ("v8", v8), ("v10", v10)]

    # ── 主表 (T+5) ──────────────────────────────
    print("="*100)
    print(f"主对比表 (T+5, n={len(common)})")
    print("="*100)
    print(f"{'组':6} {'n':>4} {'平均胜率':>10} {'中位胜率':>10} {'平均收益':>10} {'中位收益':>10} {'低日占比':>10} {'平均L1':>10}")
    for label, d in pairs:
        s = summarize(d, common, 5)
        if s is None: continue
        cnt = avg_l1_count(d, common)
        print(f"{label:6} {s['n']:>4} {s['avg_winrate']*100:>9.1f}% {s['med_winrate']*100:>9.1f}% "
              f"{s['avg_return']:>+9.2f}% {s['med_return']:>+9.2f}% {s['low_day_ratio']*100:>9.1f}% {cnt:>10.1f}")

    # ── 多周期中位胜率 ──────────────────────────
    print(f"\n{'='*100}")
    print("多周期中位数胜率 (%)")
    print("="*100)
    print(f"{'周期':6}{'v6':>10}{'v8':>10}{'v10':>10}{'v8-v6':>10}{'v10-v6':>10}{'v10-v8':>10}")
    for p in PERIODS:
        s6  = summarize(v6, common, p)
        s8  = summarize(v8, common, p)
        s10 = summarize(v10, common, p)
        if not (s6 and s8 and s10): continue
        a, b, c = s6["med_winrate"]*100, s8["med_winrate"]*100, s10["med_winrate"]*100
        print(f"T+{p:<4}{a:>9.1f}%{b:>9.1f}%{c:>9.1f}%{b-a:>+9.2f}{c-a:>+9.2f}{c-b:>+9.2f}")

    # ── 多周期中位收益 ──────────────────────────
    print(f"\n{'='*100}")
    print("多周期中位数收益 (%)")
    print("="*100)
    print(f"{'周期':6}{'v6':>10}{'v8':>10}{'v10':>10}{'v8-v6':>10}{'v10-v6':>10}{'v10-v8':>10}")
    for p in PERIODS:
        s6  = summarize(v6, common, p)
        s8  = summarize(v8, common, p)
        s10 = summarize(v10, common, p)
        if not (s6 and s8 and s10): continue
        a, b, c = s6["med_return"], s8["med_return"], s10["med_return"]
        print(f"T+{p:<4}{a:>+9.2f}%{b:>+9.2f}%{c:>+9.2f}%{b-a:>+9.2f}{c-a:>+9.2f}{c-b:>+9.2f}")

    # ── 月度 T+5 ───────────────────────────────
    print(f"\n{'='*100}")
    print("月度 T+5 日胜率")
    print("="*100)
    by_month = {l: defaultdict(list) for l, _ in pairs}
    for label, d in pairs:
        for date in common:
            r = d.get(date)
            if not r: continue
            s = per_day_stats(r, 5)
            if s is None: continue
            by_month[label][date[:6]].append(s["win"])
    months = sorted(set().union(*[set(v.keys()) for v in by_month.values()]))
    print(f"{'月份':10}{'v6':>10}{'v8':>10}{'v10':>10}{'v10-v6':>10}{'v10-v8':>10}")
    for m in months:
        a = mean(by_month["v6"][m]) if by_month["v6"][m] else float('nan')
        b = mean(by_month["v8"][m]) if by_month["v8"][m] else float('nan')
        c = mean(by_month["v10"][m]) if by_month["v10"][m] else float('nan')
        diff_va = (c-a)*100 if a==a and c==c else float('nan')
        diff_vb = (c-b)*100 if b==b and c==c else float('nan')
        print(f"{m:10}{a*100:>9.1f}%{b*100:>9.1f}%{c*100:>9.1f}%{diff_va:>+9.1f}{diff_vb:>+9.1f}")


if __name__ == "__main__":
    main()
