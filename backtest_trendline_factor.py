#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
趋势线因子独立回测（不依赖 historical_backtest.py）

直接用 TDX 本地数据，在过去 N 个月的每周一/三/五：
  1. 全市场随机抽样（或全量扫描）计算趋势线得分
  2. 分组对比 T+5 / T+10 / T+20 的胜率和收益
  3. 按月/按档位分解

用法:
  python backtest_trendline_factor.py                  # 默认2年，采样500只/天
  python backtest_trendline_factor.py --months 6       # 6个月
  python backtest_trendline_factor.py --sample 0       # 全量（慢）
  python backtest_trendline_factor.py --weekdays 1     # 只回测每周一
"""

import argparse
import json
import os
import struct
import sys
import io
import time
import random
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

from trendline_scorer import calc_trendline_score

# ═══════════════════════════════════════════════════════════════════
#  TDX 数据
# ═══════════════════════════════════════════════════════════════════

TDX_DIR = Path("D:/tdx")
BASE_DIR = Path(__file__).parent
EVAL_PERIODS = [5, 10, 20]  # T+5, T+10, T+20


def _list_tdx_codes() -> List[str]:
    """列出 TDX 本地所有股票代码"""
    codes = []
    for market, prefix in [("sh", "sh"), ("sz", "sz")]:
        d = TDX_DIR / "vipdoc" / market / "lday"
        if not d.exists():
            continue
        for f in d.iterdir():
            if f.suffix == ".day" and f.stem.startswith(prefix):
                code = f.stem[2:]
                # 只保留 A 股主板/创业板/科创板
                if code.startswith(("6", "0", "3")):
                    codes.append(code)
    return sorted(codes)


def _read_tdx_day(code: str) -> Optional[pd.DataFrame]:
    """读取 TDX .day 文件"""
    prefix = "sh" if code.startswith(("6", "5", "9")) else "sz"
    market = prefix[:2]
    fpath = TDX_DIR / "vipdoc" / market / "lday" / f"{prefix}{code}.day"
    if not fpath.exists():
        return None
    try:
        data = fpath.read_bytes()
        n = len(data) // 32
        if n < 100:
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
        df = pd.DataFrame(rows).set_index("date")
        return df
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════
#  交易日历
# ═══════════════════════════════════════════════════════════════════

def _build_calendar(all_codes: List[str], months: int,
                    weekdays: Tuple[int, ...] = (0, 2, 4)) -> List[str]:
    """从 TDX 数据中提取交易日历"""
    # 用一只大盘股提取日期
    ref_code = "000001" if "000001" in all_codes else all_codes[0]
    ref_df = _read_tdx_day(ref_code)
    if ref_df is None:
        return []

    cutoff = pd.Timestamp.now() - pd.Timedelta(days=months * 31)
    today = pd.Timestamp.now()

    dates = []
    for dt in ref_df.index:
        if dt < cutoff or dt >= today - pd.Timedelta(days=25):
            # 需要至少 T+20 的未来数据
            continue
        if dt.weekday() in weekdays:
            dates.append(dt.strftime("%Y%m%d"))
    return sorted(dates)


# ═══════════════════════════════════════════════════════════════════
#  基本面预筛（简化版 L1 Phase 1）
# ═══════════════════════════════════════════════════════════════════

def _prefilter(df: pd.DataFrame, cutoff_ts: pd.Timestamp) -> bool:
    """简化预筛：流动性 + 非ST + 非涨停"""
    sub = df[df.index <= cutoff_ts]
    if len(sub) < 120:
        return False

    closes = sub["Close"].values
    volumes = sub["Volume"].values

    # 最后一根
    c = closes[-1]
    if c <= 0:
        return False

    # 20日均成交额 > 1亿（简化：用 close * volume 估算）
    recent = sub.tail(20)
    avg_amount = (recent["Close"] * recent["Volume"]).mean()
    if avg_amount < 1e8:
        return False

    # 排除涨停（涨幅 > 9.5%）
    if len(closes) >= 2:
        daily_ret = (closes[-1] / closes[-2] - 1) * 100
        if daily_ret > 9.5:
            return False

    return True


# ═══════════════════════════════════════════════════════════════════
#  单日回测
# ═══════════════════════════════════════════════════════════════════

def _run_one_date(cutoff: str, tdx_cache: Dict[str, Optional[pd.DataFrame]],
                  codes: List[str], sample_n: int) -> List[Dict]:
    """在 cutoff_date 计算趋势线得分并获取未来收益"""
    cutoff_ts = pd.Timestamp(cutoff)
    entries = []

    # 采样或全量
    if sample_n > 0 and sample_n < len(codes):
        selected = random.sample(codes, sample_n)
    else:
        selected = codes

    for code in selected:
        df = tdx_cache.get(code)
        if df is None:
            continue

        # 预筛
        if not _prefilter(df, cutoff_ts):
            continue

        sub = df[df.index <= cutoff_ts].tail(300)
        if len(sub) < 60:
            continue

        # 趋势线评分
        try:
            tl = calc_trendline_score(sub)
        except Exception:
            continue

        # 获取未来收益
        future = df[df.index > cutoff_ts]
        if len(future) < max(EVAL_PERIODS):
            continue

        rec_price = sub["Close"].values[-1]
        entry = {
            "code": code,
            "date": cutoff,
            "month": cutoff[:6],
            "tl_score": tl["trendline_score"],
            "tl_status": tl["trendline_status"],
            "rec_price": rec_price,
        }

        for t in EVAL_PERIODS:
            if len(future) >= t:
                future_price = future["Close"].values[t - 1]
                entry[f"return_t{t}"] = round((future_price / rec_price - 1) * 100, 2)
            else:
                entry[f"return_t{t}"] = None

        entries.append(entry)

    return entries


# ═══════════════════════════════════════════════════════════════════
#  统计输出
# ═══════════════════════════════════════════════════════════════════

def _calc_stats(entries: List[Dict], period: str) -> Dict:
    """计算一组样本的统计指标"""
    rets = [e[period] for e in entries if e.get(period) is not None]
    if not rets:
        return {"n": 0, "wr": 0, "avg": 0, "med": 0}
    wins = sum(1 for r in rets if r > 0)
    return {
        "n": len(rets),
        "wr": wins / len(rets) * 100,
        "avg": sum(rets) / len(rets),
        "med": sorted(rets)[len(rets) // 2],
    }


def print_report(all_entries: List[Dict]):
    """打印完整报告"""
    periods = [f"return_t{t}" for t in EVAL_PERIODS]
    period_labels = [f"T+{t}" for t in EVAL_PERIODS]

    print(f"\n{'=' * 80}")
    print(f"  趋势线因子回测报告 (v2)")
    print(f"{'=' * 80}")
    print(f"  总样本: {len(all_entries)}")

    dates = sorted(set(e["date"] for e in all_entries))
    print(f"  回测日期: {len(dates)} 天 ({dates[0]} ~ {dates[-1]})")
    months = sorted(set(e["month"] for e in all_entries))
    print(f"  覆盖月份: {len(months)} 个 ({months[0]} ~ {months[-1]})")

    # ── 分档对比 ──
    buckets = [
        ("tl>=35 强突破放量", lambda e: e["tl_score"] >= 35),
        ("tl=20 弱突破/逼近", lambda e: e["tl_score"] == 20),
        ("tl=0  无信号",     lambda e: e["tl_score"] == 0),
        ("--- A(tl>0)全部 ---", lambda e: e["tl_score"] > 0),
        ("--- B(tl=0)基准 ---", lambda e: e["tl_score"] == 0),
    ]

    print(f"\n  {'分档':<22s}", end="")
    for pl in period_labels:
        print(f"{'':>4}{pl:>6} WR  {pl:>4} R", end="")
    print(f"{'':>4}{'N':>6}")
    print(f"  {'─' * 76}")

    bucket_stats = {}
    for label, pred in buckets:
        group = [e for e in all_entries if pred(e)]
        if not group:
            print(f"  {label:<22s}  (无样本)")
            continue
        row = f"  {label:<22s}"
        for p, pl in zip(periods, period_labels):
            st = _calc_stats(group, p)
            row += f"  {st['wr']:>6.1f}% {st['avg']:>+6.2f}%"
            bucket_stats.setdefault(label, {})[pl] = st
        row += f"  {len(group):>5}"
        print(row)

    # ── Delta ──
    a_key = "--- A(tl>0)全部 ---"
    b_key = "--- B(tl=0)基准 ---"
    if a_key in bucket_stats and b_key in bucket_stats:
        print(f"\n  {'A vs B Delta':<22s}", end="")
        for pl in period_labels:
            a_st = bucket_stats[a_key].get(pl, {})
            b_st = bucket_stats[b_key].get(pl, {})
            d_wr = a_st.get("wr", 0) - b_st.get("wr", 0)
            d_ret = a_st.get("avg", 0) - b_st.get("avg", 0)
            ind = "^" if d_wr > 1 and d_ret > 0 else ("v" if d_wr < -1 else "=")
            print(f"  {d_wr:>+5.1f}pp {d_ret:>+6.2f}%{ind}", end="")
        print()

    # ── 按月分解（只看 A 组 vs B 组的 T+5 delta）──
    print(f"\n  {'─' * 76}")
    print(f"  按月分解 (T+{EVAL_PERIODS[0]}):")
    print(f"  {'月份':<10s}  {'A组(tl>0)':>15s}  {'B组(tl=0)':>15s}  {'Delta WR':>10s}  {'Delta R':>10s}  {'判定':>6s}")

    for m in months:
        m_a = [e for e in all_entries if e["month"] == m and e["tl_score"] > 0]
        m_b = [e for e in all_entries if e["month"] == m and e["tl_score"] == 0]
        p = periods[0]  # T+5
        sa = _calc_stats(m_a, p)
        sb = _calc_stats(m_b, p)
        if sa["n"] > 0 and sb["n"] > 0:
            d_wr = sa["wr"] - sb["wr"]
            d_ret = sa["avg"] - sb["avg"]
            ind = "^" if d_wr > 2 and d_ret > 0 else ("v" if d_wr < -2 else "~")
            print(f"  {m:<10s}  WR={sa['wr']:>5.1f}% n={sa['n']:<4d}  "
                  f"WR={sb['wr']:>5.1f}% n={sb['n']:<4d}  "
                  f"{d_wr:>+6.1f}pp  {d_ret:>+7.2f}%  {ind}")

    # ── 信号覆盖率 ──
    n_signal = sum(1 for e in all_entries if e["tl_score"] > 0)
    print(f"\n  信号覆盖率: {n_signal}/{len(all_entries)} = {n_signal/len(all_entries)*100:.1f}%")
    print(f"{'=' * 80}")


# ═══════════════════════════════════════════════════════════════════
#  主程序
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="趋势线因子独立回测")
    parser.add_argument("--months", type=int, default=24, help="回测月数（默认24=2年）")
    parser.add_argument("--sample", type=int, default=500,
                        help="每日采样股票数（0=全量，默认500）")
    parser.add_argument("--weekdays", type=int, default=1,
                        help="每周几天(1=只周一,2=周一三,3=周一三五,默认1)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--save", action="store_true", help="保存原始数据到JSON")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    weekday_map = {1: (0,), 2: (0, 2), 3: (0, 2, 4)}
    weekdays = weekday_map.get(args.weekdays, (0,))

    _print = lambda *a, **kw: print(*a, **kw, flush=True)
    print(f"趋势线因子回测 v2")
    print(f"  回测: {args.months}个月, 每周{args.weekdays}天, 采样{args.sample or '全量'}/天")
    print(f"  评估周期: {', '.join(f'T+{t}' for t in EVAL_PERIODS)}")

    # 加载所有 TDX 数据
    print(f"\n[1] 列出 TDX 股票代码...")
    all_codes = _list_tdx_codes()
    print(f"  共 {len(all_codes)} 只A股")

    print(f"\n[2] 预加载 TDX 数据...")
    t0 = time.time()
    tdx_cache: Dict[str, Optional[pd.DataFrame]] = {}
    loaded = 0
    for i, code in enumerate(all_codes):
        df = _read_tdx_day(code)
        if df is not None and len(df) >= 200:
            tdx_cache[code] = df
            loaded += 1
        if (i + 1) % 1000 == 0:
            print(f"  {i+1}/{len(all_codes)}... loaded={loaded}")
    print(f"  完成: {loaded} 只已加载 ({time.time()-t0:.1f}s)")

    valid_codes = list(tdx_cache.keys())

    # 生成交易日历
    print(f"\n[3] 生成交易日历...")
    calendar = _build_calendar(valid_codes, args.months, weekdays)
    print(f"  {len(calendar)} 个回测日")

    # 逐日回测
    print(f"\n[4] 逐日回测...")
    all_entries: List[Dict] = []
    for i, cutoff in enumerate(calendar):
        t0 = time.time()
        entries = _run_one_date(cutoff, tdx_cache, valid_codes, args.sample)
        n_signal = sum(1 for e in entries if e["tl_score"] > 0)
        elapsed = time.time() - t0
        all_entries.extend(entries)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{cutoff}] {len(entries)}只 signal={n_signal} ({elapsed:.1f}s)  "
                  f"累计={len(all_entries)}")

    print(f"\n  回测完成: {len(all_entries)} 条记录, {len(calendar)} 个交易日")

    # 输出报告
    print_report(all_entries)

    # 保存
    if args.save:
        out_path = BASE_DIR / "output" / "trendline_backtest_raw.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_entries, f, ensure_ascii=False, indent=1, default=str)
        print(f"\n  原始数据已保存: {out_path}")


if __name__ == "__main__":
    main()
