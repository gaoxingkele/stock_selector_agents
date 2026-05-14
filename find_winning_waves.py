#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对 Wed/Thu 命中过 XG 的股票池（去重），围绕每个 XG 信号找"有效波段起涨点"。

波段有效条件（持仓 20 个交易日窗口）：
  - max_dd  = (min(low) - entry_open) / entry_open       >= -5%
  - r5_peak = (max(close in 5d) - entry_open) / entry_open > +3%
  - r10_peak= (max(close in 10d) - entry_open) / entry_open> +8%
  - r20_peak= (max(close in 20d) - entry_open) / entry_open> +12%

两个候选买点（都评估、都输出）：
  Entry A = 局部最低收盘日（XG 信号 ±5 TD 内）的次日开盘
  Entry B = XG 信号日的次日开盘

去重：同一股票 10 TD 内的多个有效买点只保留最早那条。
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import data_engine  # noqa: F401
from config import load_config
from data_engine import DataEngine

BASE_DIR = Path(__file__).parent
JSON_PATH = BASE_DIR / "output" / "xang_backtest_36m.json"

# 阈值
MAX_DD = -0.05
T5_MIN = 0.03
T10_MIN = 0.08
T20_MIN = 0.12
WIN_SEARCH = 5   # ±5 TD 找局部最低
WIN_EVAL = 20    # 持仓期
DEDUP_GAP = 10   # 同票 10 TD 内去重
WEEKDAYS = {2, 3}  # Wed, Thu


def collect_xg_hits():
    """按 code 聚合所有 Wed/Thu XG 信号日期"""
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    by_code = {}
    for day in data["daily"]:
        d = day["date"]
        wd = datetime.strptime(d, "%Y%m%d").weekday()
        if wd not in WEEKDAYS:
            continue
        for h in day["xg_hits"]:
            by_code.setdefault(h["code"], []).append(d)
    for c in by_code:
        by_code[c] = sorted(set(by_code[c]))
    return by_code


def load_ohlcv(tdx, code):
    """返回 dict: dates(YYYYMMDD str)/open/high/low/close 的 np.array（升序）"""
    df = tdx.daily(symbol=code)
    if df is None or len(df) == 0:
        return None
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
    else:
        dates = pd.Series(df.index).apply(lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
    cmap = {
        "open":"open","high":"high","low":"low","close":"close",
        "开盘":"open","最高":"high","最低":"low","收盘":"close",
    }
    cols = {}
    for c in df.columns:
        if c in cmap:
            cols[cmap[c]] = df[c].astype(float).values
    need = {"open","high","low","close"}
    if not need.issubset(set(cols.keys())):
        return None
    return {"dates": dates, **cols}


def evaluate_entry(ohlcv, entry_idx):
    """从 entry_idx 开 1 day 为 entry，评估 20 TD 窗口"""
    dates = ohlcv["dates"]
    if entry_idx <= 0 or entry_idx >= len(dates):
        return None
    if entry_idx + WIN_EVAL > len(dates):
        return None  # 未来数据不够

    entry_open = float(ohlcv["open"][entry_idx])
    if entry_open <= 0:
        return None

    future_low   = ohlcv["low"][entry_idx + 1 : entry_idx + 1 + WIN_EVAL]
    future_close = ohlcv["close"][entry_idx + 1 : entry_idx + 1 + WIN_EVAL]
    future_dates = dates[entry_idx + 1 : entry_idx + 1 + WIN_EVAL]

    if len(future_low) < WIN_EVAL:
        return None

    max_dd = (future_low.min() - entry_open) / entry_open

    def peak(n):
        sub = future_close[:n]
        i = int(sub.argmax())
        return (sub[i] - entry_open) / entry_open, future_dates[i]

    r5,  d5  = peak(5)
    r10, d10 = peak(10)
    r20, d20 = peak(20)

    return {
        "entry_date": dates[entry_idx],
        "entry_open": entry_open,
        "max_dd": max_dd,
        "r5_peak": r5, "r5_peak_date": d5,
        "r10_peak": r10, "r10_peak_date": d10,
        "r20_peak": r20, "r20_peak_date": d20,
    }


def is_valid(ev):
    return (ev["max_dd"] >= MAX_DD
            and ev["r5_peak"] > T5_MIN
            and ev["r10_peak"] > T10_MIN
            and ev["r20_peak"] > T20_MIN)


def find_waves_for_code(ohlcv, xg_dates):
    dates = ohlcv["dates"]
    close = ohlcv["close"]
    waves = []
    for D in xg_dates:
        # 定位 D 的索引
        di = np.searchsorted(dates, D, side="left")
        if di >= len(dates) or dates[di] != D:
            continue
        # 局部最低收盘：[D-5, D+5] 窗口
        lo = max(0, di - WIN_SEARCH)
        hi = min(len(dates) - 1, di + WIN_SEARCH)
        if hi <= lo:
            continue
        loc_min_idx = lo + int(np.argmin(close[lo:hi+1]))

        # Entry A: 局部最低 + 1 开盘
        evA = evaluate_entry(ohlcv, loc_min_idx + 1)
        if evA and is_valid(evA):
            waves.append({
                "xg_date": D, "entry_kind": "A_local_min",
                "local_min_date": dates[loc_min_idx], **evA})

        # Entry B: XG 信号 + 1 开盘
        evB = evaluate_entry(ohlcv, di + 1)
        if evB and is_valid(evB):
            waves.append({
                "xg_date": D, "entry_kind": "B_xg_next",
                "local_min_date": dates[loc_min_idx], **evB})

    # 同票 10 TD 内去重（按 entry_date 升序贪心）
    if not waves:
        return []
    waves.sort(key=lambda w: w["entry_date"])
    kept = []
    for w in waves:
        if not kept:
            kept.append(w); continue
        last_idx = np.searchsorted(dates, kept[-1]["entry_date"], side="left")
        cur_idx  = np.searchsorted(dates, w["entry_date"], side="left")
        if cur_idx - last_idx < DEDUP_GAP:
            continue  # 同波次，丢
        kept.append(w)
    return kept


def main():
    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    by_code = collect_xg_hits()
    print(f"Wed/Thu XG 去重股票数: {len(by_code)}  总 XG 命中: {sum(len(v) for v in by_code.values())}")

    all_waves = []
    n_done = 0
    for code, xg_dates in by_code.items():
        ohlcv = load_ohlcv(de._tdx, code)
        if ohlcv is None:
            continue
        waves = find_waves_for_code(ohlcv, xg_dates)
        for w in waves:
            w["code"] = code
            all_waves.append(w)
        n_done += 1
        if n_done % 100 == 0:
            print(f"  处理 {n_done}/{len(by_code)}  累计有效波段 {len(all_waves)}")

    print(f"\n有效波段总数: {len(all_waves)}")

    if not all_waves:
        print("没有匹配条件的波段")
        return

    df = pd.DataFrame(all_waves)
    df = df[[
        "code","xg_date","entry_kind","local_min_date","entry_date",
        "entry_open","max_dd","r5_peak","r5_peak_date",
        "r10_peak","r10_peak_date","r20_peak","r20_peak_date"
    ]]
    for c in ["max_dd","r5_peak","r10_peak","r20_peak"]:
        df[c] = (df[c] * 100).round(2)
    df["entry_open"] = df["entry_open"].round(3)
    df = df.sort_values(["code","entry_date"]).reset_index(drop=True)

    out = BASE_DIR / "output" / "winning_waves.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"→ {out}")

    # 分布汇总
    print("\n=== 分布 ===")
    print(f"总波段: {len(df)}")
    print(f"Entry A (局部低次日): {(df.entry_kind=='A_local_min').sum()}")
    print(f"Entry B (XG信号次日): {(df.entry_kind=='B_xg_next').sum()}")
    print(f"涉及股票数: {df.code.nunique()}")
    print(f"每只票平均波段数: {len(df)/df.code.nunique():.2f}")
    print("\n收益分位数（%）:")
    print(df[["max_dd","r5_peak","r10_peak","r20_peak"]].describe().round(2).to_string())
    print("\n多波段股票 Top 10:")
    top = df.code.value_counts().head(10)
    print(top.to_string())


if __name__ == "__main__":
    main()
