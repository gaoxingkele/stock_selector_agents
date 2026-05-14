#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chanlun 延迟确认对照实验

对 chanlun_labels_60m.parquet 里的每个原始"笔起点 d"，
取 d' = d + DELAY 作为"真实可交易日"（模拟 CChan 在 d 之后 DELAY 天
才能稳定确认笔的起点）。

重新在 d' 前瞻评估:
  entry_open' = open[d'+1]
  close[d'+5/10/20] > entry_open'
  max_dd(d'+1..d'+20) >= -5%

对比原标签的 80% 胜率 vs 延迟后的胜率降幅。
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data_engine  # noqa
from config import load_config
from data_engine import DataEngine

BASE_DIR = Path(__file__).parent
WIN_FORWARD = 20
DD_LIMIT = -0.05
CHECKPOINTS = [5, 10, 20]


def load_ohlcv(de, code):
    try:
        df = de._tdx.daily(symbol=code)
    except Exception:
        return None
    if df is None or len(df) < 300:
        return None
    if "date" in df.columns:
        ds = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
    else:
        ds = pd.Series(df.index).apply(lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
    cmap = {"open":"open","high":"high","low":"low","close":"close",
            "开盘":"open","最高":"high","最低":"low","收盘":"close"}
    cols = {}
    for c in df.columns:
        if c in cmap:
            cols[cmap[c]] = df[c].astype(float).values
    if not {"open","high","low","close"}.issubset(cols.keys()):
        return None
    return {"dates": ds, **cols}


def eval_from_date(oh, d_str):
    dates = oh["dates"]
    idx = np.searchsorted(dates, d_str, side="left")
    if idx >= len(dates) or dates[idx] != d_str:
        return None
    entry_idx = idx + 1
    if entry_idx + WIN_FORWARD >= len(dates):
        return None
    entry_open = float(oh["open"][entry_idx])
    if entry_open <= 0:
        return None
    fut_low = oh["low"][entry_idx+1:entry_idx+1+WIN_FORWARD]
    fut_close = oh["close"][entry_idx+1:entry_idx+1+WIN_FORWARD]
    if len(fut_close) < WIN_FORWARD:
        return None
    max_dd = (fut_low.min() - entry_open) / entry_open
    cps = {n: (fut_close[n-1] - entry_open) / entry_open for n in CHECKPOINTS}
    all_above = all(cps[n] > 0 for n in CHECKPOINTS)
    dd_ok = max_dd >= DD_LIMIT
    return {
        "label": int(all_above and dd_ok),
        "r5_close":  round(float(cps[5])*100, 3),
        "r10_close": round(float(cps[10])*100, 3),
        "r20_close": round(float(cps[20])*100, 3),
        "max_dd":    round(float(max_dd)*100, 3),
    }


def shift_trading_day(oh, d_str, shift):
    """返回 oh["dates"] 里 d_str 向后 shift 个交易日的日期（不是日历日）"""
    dates = oh["dates"]
    idx = np.searchsorted(dates, d_str, side="left")
    if idx >= len(dates) or dates[idx] != d_str:
        return None
    new_idx = idx + shift
    if new_idx >= len(dates):
        return None
    return dates[new_idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="output/chanlun_labels_60m.parquet")
    ap.add_argument("--delays", default="1,2,3,4,5")
    args = ap.parse_args()

    orig = pd.read_parquet(BASE_DIR / args.orig)
    print(f"[原始] {len(orig)} 候选, 正样本率 {orig.label.mean()*100:.2f}%")

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    # 按 code 加载 OHLCV
    unique_codes = orig["code"].unique().tolist()
    print(f"加载 {len(unique_codes)} 只 OHLCV...")
    t0 = time.time()
    oh_map = {}
    for i, c in enumerate(unique_codes):
        oh = load_ohlcv(de, c)
        if oh is not None:
            oh_map[c] = oh
        if (i+1) % 1000 == 0:
            print(f"  {i+1}/{len(unique_codes)}")
    print(f"加载完成 {len(oh_map)}, 耗时 {time.time()-t0:.1f}s")

    delays = [int(x) for x in args.delays.split(",")]
    for delay in delays:
        print(f"\n=== 延迟 {delay} 交易日 ===")
        pos = 0; total = 0
        for _, r in orig.iterrows():
            oh = oh_map.get(r["code"])
            if oh is None: continue
            d2 = shift_trading_day(oh, r["date"], delay)
            if d2 is None: continue
            ev = eval_from_date(oh, d2)
            if ev is None: continue
            total += 1
            pos += ev["label"]
        rate = pos / max(total, 1) * 100
        print(f"  样本 {total}, 正样本 {pos} ({rate:.2f}%)")


if __name__ == "__main__":
    main()
