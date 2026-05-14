#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
操盘手经验选股回测 — trader_signals 策略 1 / 策略 2

脚手架模仿 backtest_trendline_factor.py，但：
- 不做采样，全市场扫描（信号稀疏，需要全量才有统计意义）
- 主板/创业板/科创板分别统计（S2 涨停定义不同）
- 评估周期：策略 1 用 T+5/T+20；策略 2 用 T+1/T+3/T+5
- 按触发日星期分组，回答"周五/周一是否显著更好"

用法:
  python backtest_trader_signals.py                    # 默认 6 个月
  python backtest_trader_signals.py --months 12        # 12 个月
  python backtest_trader_signals.py --weekdays 3       # 每周一/三/五都跑（默认每天都跑）
  python backtest_trader_signals.py --save             # 保存原始数据
"""

import argparse
import json
import os
import struct
import sys
import io
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

from trader_signals import detect_signals

# ── 路径常量 ─────────────────────────────────────────────────────────────
TDX_DIR = Path("D:/tdx")
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

EVAL_PERIODS = [1, 3, 5, 20]   # T+1/3/5/20 覆盖超短+中线
MAINBOARD_PREFIXES = ("60", "00", "001", "002", "003")  # 主板 涨停 10%
ALL_A_PREFIXES = ("6", "0", "3")                         # 主/创/科


def _is_mainboard(code: str) -> bool:
    return code.startswith(MAINBOARD_PREFIXES)


# ═══════════════════════════════════════════════════════════════════════
#  TDX 数据加载
# ═══════════════════════════════════════════════════════════════════════

def _list_tdx_codes() -> List[str]:
    seen = set()
    for market in ("sh", "sz"):
        d = TDX_DIR / "vipdoc" / market / "lday"
        if not d.exists():
            continue
        for f in d.iterdir():
            if f.suffix == ".day" and f.stem.startswith(market):
                code = f.stem[2:]
                if code.startswith(ALL_A_PREFIXES):
                    seen.add(code)
    return sorted(seen)


def _read_tdx_day(code: str) -> Optional[pd.DataFrame]:
    prefix = "sh" if code.startswith(("6", "5", "9")) else "sz"
    fpath = TDX_DIR / "vipdoc" / prefix / "lday" / f"{prefix}{code}.day"
    if not fpath.exists():
        return None
    try:
        data = fpath.read_bytes()
        n = len(data) // 32
        if n < 200:
            return None
        rows = []
        for i in range(n):
            rec = struct.unpack("IIIIIfII", data[i*32:(i+1)*32])
            date_int, o, h, l, c, vol, amount, _ = rec
            rows.append({
                "date": pd.Timestamp(str(date_int)),
                "Open": o / 100, "High": h / 100,
                "Low": l / 100, "Close": c / 100,
                "Volume": int(vol),
            })
        return pd.DataFrame(rows).set_index("date")
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════
#  交易日历
# ═══════════════════════════════════════════════════════════════════════

def _build_calendar(ref_df: pd.DataFrame, months: int,
                    weekdays: Optional[Tuple[int, ...]] = None) -> List[pd.Timestamp]:
    """
    从参考股票的日期索引构造回测日历。
    基准用数据的实际最新日期（TDX 可能滞后 1~2 周），不用 today。
    weekdays=None 表示每个交易日都跑；否则限定 weekday in {0=Mon ... 4=Fri}
    """
    latest = ref_df.index.max()
    cutoff_start = latest - pd.Timedelta(days=months * 31)
    # 需要 max(EVAL_PERIODS)=20 个交易日的未来，约 30 个自然日，留 5 天 buffer
    cutoff_end = latest - pd.Timedelta(days=35)

    dates = []
    for dt in ref_df.index:
        if dt < cutoff_start or dt > cutoff_end:
            continue
        if weekdays is not None and dt.weekday() not in weekdays:
            continue
        dates.append(dt)
    return sorted(dates)


# ═══════════════════════════════════════════════════════════════════════
#  预筛（流动性）
# ═══════════════════════════════════════════════════════════════════════

def _prefilter(df: pd.DataFrame, cutoff_ts: pd.Timestamp) -> bool:
    sub = df[df.index <= cutoff_ts]
    if len(sub) < 180:
        return False
    recent = sub.tail(20)
    avg_amount = (recent["Close"] * recent["Volume"]).mean()
    return avg_amount >= 1e8


# ═══════════════════════════════════════════════════════════════════════
#  单日扫描
# ═══════════════════════════════════════════════════════════════════════

def _run_one_date(cutoff_ts: pd.Timestamp,
                  tdx_cache: Dict[str, pd.DataFrame]) -> List[Dict]:
    entries = []
    cutoff_str = cutoff_ts.strftime("%Y%m%d")
    weekday = cutoff_ts.weekday()  # 0=Mon..4=Fri

    for code, df in tdx_cache.items():
        if not _prefilter(df, cutoff_ts):
            continue
        sub = df[df.index <= cutoff_ts]
        if len(sub) < 180:
            continue
        try:
            hits = detect_signals(sub)
        except Exception:
            continue
        if not hits:
            continue

        # 未来价格
        future = df[df.index > cutoff_ts]
        if len(future) < max(EVAL_PERIODS):
            continue
        rec_price = float(sub["Close"].values[-1])
        future_rets = {}
        for t in EVAL_PERIODS:
            future_rets[f"return_t{t}"] = round(
                (float(future["Close"].values[t - 1]) / rec_price - 1) * 100, 2
            )

        for h in hits:
            strat = h["strategy"]
            # S2 只在主板生效（9.8% 阈值对创业板/科创板不是涨停）
            if strat == "S2" and not _is_mainboard(code):
                continue
            entry = {
                "code": code,
                "date": cutoff_str,
                "weekday": weekday,
                "strategy": strat,
                "rec_price": rec_price,
                "details": h,
                "mainboard": _is_mainboard(code),
            }
            entry.update(future_rets)
            entries.append(entry)

    return entries


# ═══════════════════════════════════════════════════════════════════════
#  统计
# ═══════════════════════════════════════════════════════════════════════

def _stats(rows: List[Dict], period_key: str) -> Dict:
    rets = [r[period_key] for r in rows if r.get(period_key) is not None]
    if not rets:
        return {"n": 0, "wr": 0.0, "avg": 0.0, "med": 0.0}
    wins = sum(1 for r in rets if r > 0)
    return {
        "n": len(rets),
        "wr": wins / len(rets) * 100,
        "avg": sum(rets) / len(rets),
        "med": sorted(rets)[len(rets) // 2],
    }


def print_report(all_entries: List[Dict], benchmark_entries: List[Dict]):
    periods = [f"return_t{t}" for t in EVAL_PERIODS]
    labels = [f"T+{t}" for t in EVAL_PERIODS]

    print(f"\n{'=' * 90}")
    print(f"  trader_signals 回测报告")
    print(f"{'=' * 90}")

    if not all_entries:
        print("  (无命中)")
        return

    dates = sorted(set(e["date"] for e in all_entries))
    print(f"  总命中: {len(all_entries)}   回测日数: {len(dates)} ({dates[0]} ~ {dates[-1]})")
    print(f"  基准（同期全市场全样本）: {len(benchmark_entries)} 条")

    # ── 按策略分组 ───────────────────────────────────────────────
    strategies = ["S1_A", "S1_B", "S2"]
    print(f"\n  {'策略':<10s}", end="")
    for lb in labels:
        print(f"  {lb:>6} WR  {lb:>4} R", end="")
    print(f"   {'N':>5}")
    print(f"  {'─' * 86}")

    strat_stats = {}
    for strat in strategies + ["BENCH"]:
        if strat == "BENCH":
            group = benchmark_entries
            label = "基准 全市场"
        else:
            group = [e for e in all_entries if e["strategy"] == strat]
            label = strat
        if not group:
            print(f"  {label:<10s}  (无样本)")
            continue
        row = f"  {label:<10s}"
        for p, lb in zip(periods, labels):
            st = _stats(group, p)
            row += f"  {st['wr']:>6.1f}% {st['avg']:>+6.2f}%"
            strat_stats.setdefault(strat, {})[lb] = st
        row += f"   {len(group):>5}"
        print(row)

    # ── Delta vs 基准 ─────────────────────────────────────────────
    if "BENCH" in strat_stats:
        print(f"\n  {'策略 vs BENCH Delta':<22s}", end="")
        for lb in labels:
            print(f"  {'':>6} {lb:>9}", end="")
        print()
        print(f"  {'─' * 86}")
        for strat in strategies:
            if strat not in strat_stats:
                continue
            row = f"  {strat:<22s}"
            for lb in labels:
                a = strat_stats[strat].get(lb, {})
                b = strat_stats["BENCH"].get(lb, {})
                if not a or not b:
                    row += f"  {'':>16}"
                    continue
                d_wr = a.get("wr", 0) - b.get("wr", 0)
                d_ret = a.get("avg", 0) - b.get("avg", 0)
                ind = "^" if d_wr > 1 and d_ret > 0 else ("v" if d_wr < -1 else "=")
                row += f"  {d_wr:>+5.1f}pp {d_ret:>+5.2f}%{ind}"
            print(row)

    # ── 星期分组 ─────────────────────────────────────────────────
    print(f"\n  {'─' * 86}")
    print(f"  星期分组 (所有策略合并，样本 ≥ 30 才显示):")
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    print(f"  {'星期':<8s}", end="")
    for lb in labels:
        print(f"  {lb:>6} WR  {lb:>4} R", end="")
    print(f"   {'N':>5}")
    print(f"  {'─' * 86}")
    for wd in range(5):
        group = [e for e in all_entries if e["weekday"] == wd]
        if len(group) < 30:
            continue
        row = f"  {weekday_names[wd]:<8s}"
        for p, lb in zip(periods, labels):
            st = _stats(group, p)
            row += f"  {st['wr']:>6.1f}% {st['avg']:>+6.2f}%"
        row += f"   {len(group):>5}"
        print(row)

    # ── 按策略 × 星期分解（仅 T+3 / T+20）─────────────────────────
    for focus_strat in strategies:
        group = [e for e in all_entries if e["strategy"] == focus_strat]
        if len(group) < 50:
            continue
        print(f"\n  ── {focus_strat} 按星期（T+3 / T+20）──")
        print(f"  {'星期':<8s}  {'T+3 WR':>10s}  {'T+3 R':>9s}  {'T+20 WR':>10s}  {'T+20 R':>9s}  {'N':>5s}")
        for wd in range(5):
            sub = [e for e in group if e["weekday"] == wd]
            if len(sub) < 10:
                continue
            s3 = _stats(sub, "return_t3")
            s20 = _stats(sub, "return_t20")
            print(f"  {weekday_names[wd]:<8s}  {s3['wr']:>9.1f}%  {s3['avg']:>+7.2f}%  "
                  f"{s20['wr']:>9.1f}%  {s20['avg']:>+7.2f}%  {len(sub):>5}")

    # ── 成功门槛检查 ──────────────────────────────────────────────
    print(f"\n{'─' * 90}")
    print("  成功门槛:")
    bench_t20 = strat_stats.get("BENCH", {}).get("T+20", {})
    if "S1_A" in strat_stats and bench_t20:
        a = strat_stats["S1_A"].get("T+20", {})
        gap_wr = a.get("wr", 0) - bench_t20.get("wr", 0)
        gap_r = a.get("avg", 0) - bench_t20.get("avg", 0)
        verdict = "通过" if gap_wr >= 3 and gap_r >= 0 else "未通过"
        print(f"  策略1A T+20: Δwr={gap_wr:+.1f}pp  Δret={gap_r:+.2f}%  [{verdict}]")
    if "S1_B" in strat_stats and bench_t20:
        a = strat_stats["S1_B"].get("T+20", {})
        gap_wr = a.get("wr", 0) - bench_t20.get("wr", 0)
        gap_r = a.get("avg", 0) - bench_t20.get("avg", 0)
        verdict = "通过" if gap_wr >= 3 and gap_r >= 0 else "未通过"
        print(f"  策略1B T+20: Δwr={gap_wr:+.1f}pp  Δret={gap_r:+.2f}%  [{verdict}]")
    if "S2" in strat_stats:
        a = strat_stats["S2"].get("T+3", {})
        verdict = "通过" if a.get("wr", 0) >= 55 and a.get("avg", 0) > 0 else "未通过"
        print(f"  策略2 T+3: WR={a.get('wr', 0):.1f}%  R={a.get('avg', 0):+.2f}%  [{verdict}]")
    print(f"{'=' * 90}")


# ═══════════════════════════════════════════════════════════════════════
#  基准：同期全市场随机样本
# ═══════════════════════════════════════════════════════════════════════

def _collect_benchmark(calendar: List[pd.Timestamp],
                       tdx_cache: Dict[str, pd.DataFrame],
                       per_day_sample: int = 200) -> List[Dict]:
    """在每个回测日随机取 N 只通过预筛的股票作为市场基准"""
    import random
    rng = random.Random(42)
    benchmark = []
    codes = list(tdx_cache.keys())
    for cutoff_ts in calendar:
        # 随机抽样
        sampled = rng.sample(codes, min(per_day_sample * 3, len(codes)))
        added = 0
        cutoff_str = cutoff_ts.strftime("%Y%m%d")
        for code in sampled:
            if added >= per_day_sample:
                break
            df = tdx_cache[code]
            if not _prefilter(df, cutoff_ts):
                continue
            sub = df[df.index <= cutoff_ts]
            future = df[df.index > cutoff_ts]
            if len(future) < max(EVAL_PERIODS):
                continue
            rec = float(sub["Close"].values[-1])
            row = {"code": code, "date": cutoff_str}
            for t in EVAL_PERIODS:
                row[f"return_t{t}"] = round(
                    (float(future["Close"].values[t - 1]) / rec - 1) * 100, 2
                )
            benchmark.append(row)
            added += 1
    return benchmark


# ═══════════════════════════════════════════════════════════════════════
#  主程序
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=int, default=6)
    parser.add_argument("--weekdays", type=int, default=0,
                        help="0=每天, 3=周一三五, 1=只周一 (默认每天跑)")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--bench-per-day", type=int, default=200)
    args = parser.parse_args()

    weekday_map = {0: None, 1: (0,), 3: (0, 2, 4), 5: (0, 1, 2, 3, 4)}
    weekdays = weekday_map.get(args.weekdays, None)

    print(f"trader_signals 回测")
    print(f"  周期: {args.months} 个月   星期过滤: {weekdays or '每天'}")
    print(f"  评估周期: {['T+' + str(t) for t in EVAL_PERIODS]}")

    # 加载数据
    print(f"\n[1] 列出 TDX A 股代码...")
    codes = _list_tdx_codes()
    print(f"  {len(codes)} 只")

    print(f"\n[2] 预加载日线数据...")
    t0 = time.time()
    tdx_cache: Dict[str, pd.DataFrame] = {}
    for i, code in enumerate(codes):
        df = _read_tdx_day(code)
        if df is not None and len(df) >= 200:
            tdx_cache[code] = df
        if (i + 1) % 1500 == 0:
            print(f"  {i+1}/{len(codes)} loaded={len(tdx_cache)}")
    print(f"  完成: {len(tdx_cache)} 只 ({time.time()-t0:.1f}s)")

    # 日历
    ref_code = "000001" if "000001" in tdx_cache else next(iter(tdx_cache))
    calendar = _build_calendar(tdx_cache[ref_code], args.months, weekdays)
    print(f"\n[3] 回测日历: {len(calendar)} 天 ({calendar[0].date()} ~ {calendar[-1].date()})")

    # 逐日扫描命中
    print(f"\n[4] 逐日扫描信号...")
    all_entries: List[Dict] = []
    for i, cutoff_ts in enumerate(calendar):
        t0 = time.time()
        entries = _run_one_date(cutoff_ts, tdx_cache)
        all_entries.extend(entries)
        if (i + 1) % 10 == 0 or i == 0:
            s1a = sum(1 for e in entries if e["strategy"] == "S1_A")
            s1b = sum(1 for e in entries if e["strategy"] == "S1_B")
            s2 = sum(1 for e in entries if e["strategy"] == "S2")
            elapsed = time.time() - t0
            print(f"  [{cutoff_ts.strftime('%Y%m%d')}] "
                  f"S1A={s1a} S1B={s1b} S2={s2}  ({elapsed:.1f}s)  "
                  f"累计={len(all_entries)}")

    # 基准
    print(f"\n[5] 采集市场基准（每日 {args.bench_per_day} 只随机样本）...")
    t0 = time.time()
    benchmark = _collect_benchmark(calendar, tdx_cache, args.bench_per_day)
    print(f"  基准 {len(benchmark)} 条 ({time.time()-t0:.1f}s)")

    # 报告
    print_report(all_entries, benchmark)

    # 保存
    if args.save:
        out_hits = OUTPUT_DIR / "trader_signals_backtest_hits.json"
        out_bench = OUTPUT_DIR / "trader_signals_backtest_bench.json"
        with open(out_hits, "w", encoding="utf-8") as f:
            json.dump(all_entries, f, ensure_ascii=False, indent=1, default=str)
        with open(out_bench, "w", encoding="utf-8") as f:
            json.dump(benchmark, f, ensure_ascii=False, indent=1, default=str)
        print(f"\n  命中数据: {out_hits}")
        print(f"  基准数据: {out_bench}")


if __name__ == "__main__":
    main()
