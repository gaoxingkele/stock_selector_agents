#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
回测结果对比：v6 baseline vs v6+trendline

用法:
  python compare_backtest.py
  python compare_backtest.py --baseline output/backtest_history/results_v6_baseline.json
"""

import argparse
import json
import sys
import io

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def load_stats(path: str) -> dict:
    """从回测结果文件提取关键统计"""
    data = json.load(open(path, encoding="utf-8"))
    dates_with_perf = [r for r in data if r.get("perf_l1") and r["perf_l1"].get("summary_t3")]

    stats = {"n_dates": len(dates_with_perf), "dates": []}
    if not dates_with_perf:
        return stats

    stats["date_range"] = f"{dates_with_perf[0]['cutoff_date']} ~ {dates_with_perf[-1]['cutoff_date']}"

    for layer in ["l1", "l2"]:
        key = f"perf_{layer}"
        layer_stats = {}
        for period in ["t3", "t5", "t8"]:
            wrs, rets, counts = [], [], []
            for r in dates_with_perf:
                p = r.get(key)
                if not p:
                    continue
                s = p.get(f"summary_{period}", {})
                if s.get("n", 0) > 0:
                    wrs.append(s["win_rate"])
                    rets.append(s["avg_return"])
                    counts.append(s["n"])
            if wrs:
                layer_stats[period] = {
                    "win_rate": sum(wrs) / len(wrs),
                    "avg_return": sum(rets) / len(rets),
                    "avg_count": sum(counts) / len(counts),
                    "n_days": len(wrs),
                }
        stats[layer] = layer_stats

    # 逐日数据（用于共同日期对比）
    for r in dates_with_perf:
        day = {"date": r["cutoff_date"]}
        for layer in ["l1", "l2"]:
            p = r.get(f"perf_{layer}")
            if p:
                for period in ["t3", "t5"]:
                    s = p.get(f"summary_{period}", {})
                    day[f"{layer}_{period}_wr"] = s.get("win_rate", 0)
                    day[f"{layer}_{period}_ret"] = s.get("avg_return", 0)
                    day[f"{layer}_{period}_n"] = s.get("n", 0)
        stats["dates"].append(day)

    return stats


def compare(baseline: dict, new: dict):
    """打印对比报告"""
    print("=" * 70)
    print("  回测对比: v6 baseline vs v6+trendline")
    print("=" * 70)

    print(f"\n  Baseline: {baseline['n_dates']} 天  {baseline.get('date_range', '')}")
    print(f"  New:      {new['n_dates']} 天  {new.get('date_range', '')}")

    # 找共同日期
    base_dates = {d["date"] for d in baseline.get("dates", [])}
    new_dates = {d["date"] for d in new.get("dates", [])}
    common = sorted(base_dates & new_dates)
    print(f"  共同日期: {len(common)} 天")

    if not common:
        print("\n  ⚠ 无共同日期，无法对比。请确保新回测覆盖相同时间段。")
        return

    # 共同日期对比
    base_by_date = {d["date"]: d for d in baseline["dates"]}
    new_by_date = {d["date"]: d for d in new["dates"]}

    print(f"\n{'':>4}{'─' * 62}")
    print(f"{'':>4}{'':>12}{'v6 baseline':>20}{'v6+trendline':>20}{'Delta':>10}")
    print(f"{'':>4}{'─' * 62}")

    for layer in ["L1", "L2"]:
        lk = layer.lower()
        for period in ["t3", "t5"]:
            # 共同日期的加权平均
            b_wr_sum, b_ret_sum, b_n = 0, 0, 0
            n_wr_sum, n_ret_sum, n_n = 0, 0, 0

            for d in common:
                bd = base_by_date.get(d, {})
                nd = new_by_date.get(d, {})

                b_count = bd.get(f"{lk}_{period}_n", 0)
                n_count = nd.get(f"{lk}_{period}_n", 0)

                if b_count > 0:
                    b_wr_sum += bd.get(f"{lk}_{period}_wr", 0) * b_count
                    b_ret_sum += bd.get(f"{lk}_{period}_ret", 0) * b_count
                    b_n += b_count

                if n_count > 0:
                    n_wr_sum += nd.get(f"{lk}_{period}_wr", 0) * n_count
                    n_ret_sum += nd.get(f"{lk}_{period}_ret", 0) * n_count
                    n_n += n_count

            b_wr = b_wr_sum / b_n if b_n else 0
            n_wr = n_wr_sum / n_n if n_n else 0
            b_ret = b_ret_sum / b_n if b_n else 0
            n_ret = n_ret_sum / n_n if n_n else 0
            d_wr = n_wr - b_wr
            d_ret = n_ret - b_ret

            label = f"{layer} T+{period[1:]}"
            b_str = f"WR={b_wr:.1f}% R={b_ret:+.2f}%"
            n_str = f"WR={n_wr:.1f}% R={n_ret:+.2f}%"
            d_str = f"{d_wr:+.1f}pp"

            # 颜色指示
            indicator = "↑" if d_wr > 0.5 else ("↓" if d_wr < -0.5 else "→")

            print(f"{'':>4}{label:>12}{b_str:>20}{n_str:>20}{d_str:>8} {indicator}")

    print(f"{'':>4}{'─' * 62}")

    # 每日选股数对比
    print(f"\n  选股数量对比 (共同日期均值):")
    for layer in ["L1", "L2"]:
        lk = layer.lower()
        b_counts = [base_by_date[d].get(f"{lk}_t3_n", 0) for d in common if d in base_by_date]
        n_counts = [new_by_date[d].get(f"{lk}_t3_n", 0) for d in common if d in new_by_date]
        b_avg = sum(b_counts) / len(b_counts) if b_counts else 0
        n_avg = sum(n_counts) / len(n_counts) if n_counts else 0
        print(f"    {layer}: baseline {b_avg:.0f}只 → new {n_avg:.0f}只 ({n_avg - b_avg:+.0f})")

    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="output/backtest_history/results_v6_baseline.json")
    parser.add_argument("--new", default="output/backtest_history/results.json")
    args = parser.parse_args()

    print("加载 baseline...")
    baseline = load_stats(args.baseline)
    print("加载 new...")
    new = load_stats(args.new)

    compare(baseline, new)


if __name__ == "__main__":
    main()
