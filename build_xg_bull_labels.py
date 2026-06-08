#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XG-Bull 标签: 全市场扫描 XG 信号日，标注 "纯多头干净上涨" 样本

正样本条件（从 d+1 开盘买入）:
  1. XG 信号在 d 触发
  2. close[d+5] > entry_open       # T+5 仍在水上
  3. close[d+10] > entry_open      # T+10 仍在水上
  4. close[d+20] > entry_open      # T+20 仍在水上
  5. close[d+30] > entry_open      # T+30 仍在水上
  6. min(low[d+1..d+30]) / entry_open >= 0.95   # 30日最大回撤 ≤ -5%

用法:
  python build_xg_bull_labels.py --months 60   # 5 年
输出:
  output/xg_bull_labels_60m.parquet
"""
import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import data_engine  # noqa
from config import load_config
from data_engine import DataEngine
from fundamentals_cache import filter_universe
from xang_signal import compute_xg_series

BASE_DIR = Path(__file__).parent

# 标签窗口
WIN_FORWARD = 30
DD_LIMIT = -0.05
CHECKPOINTS = [5, 10, 20, 30]

# 股票池
MV_LOW = 30e8
MV_HIGH = 1000e8
PE_MAX = 60.0
PE_FIELD = "pe_ttm"


def load_ohlcv_all(de, codes, verbose=True):
    t0 = time.time()
    out = {}
    skipped = 0
    for i, code in enumerate(codes):
        try:
            df = de._tdx.daily(symbol=code)
        except Exception:
            skipped += 1; continue
        if df is None or len(df) < 300:
            skipped += 1; continue
        if "date" in df.columns:
            ds = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
        else:
            ds = pd.Series(df.index).apply(
                lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
        cmap = {"open":"open","high":"high","low":"low","close":"close",
                "开盘":"open","最高":"high","最低":"low","收盘":"close",
                "volume":"volume","vol":"volume","成交量":"volume"}
        cols = {}
        for c in df.columns:
            if c in cmap:
                cols[cmap[c]] = df[c].astype(float).values
        need = {"open","high","low","close","volume"}
        if not need.issubset(cols.keys()):
            skipped += 1; continue
        out[code] = {"dates": ds, **cols}
        if verbose and (i+1) % 1000 == 0:
            print(f"  [加载] {i+1}/{len(codes)}", flush=True)
    print(f"[加载] 成功 {len(out)}/{len(codes)}（跳过 {skipped}），耗时 {time.time()-t0:.1f}s")
    return out


def precompute_xg(ohlcv_all, cfg):
    """对每只股票预算整段 XG 时序"""
    print(f"\n[预算 XG] 对 {len(ohlcv_all)} 只")
    out = {}
    t0 = time.time()
    for i, (code, oh) in enumerate(ohlcv_all.items()):
        try:
            res = compute_xg_series(
                oh["close"], oh["high"], oh["low"], oh["volume"],
                vol_ratio=cfg.xg_vol_ratio, bwl_max=cfg.xg_bwl_max,
            )
            out[code] = res["xg"]  # bool array 对齐 oh["dates"]
        except Exception:
            continue
        if (i+1) % 1000 == 0:
            print(f"  {i+1}/{len(ohlcv_all)}", flush=True)
    print(f"[预算 XG] 完成 {len(out)}  耗时 {time.time()-t0:.1f}s")
    return out


def evaluate_xg_hit(ohlcv, d_idx):
    """
    d_idx: XG 信号触发日在 ohlcv 里的索引
    返回 dict（包含 label + 诊断字段），None 表示数据不足
    """
    dates = ohlcv["dates"]
    open_ = ohlcv["open"]
    low   = ohlcv["low"]
    close = ohlcv["close"]

    # entry = d+1 开盘
    if d_idx + 1 >= len(dates):
        return None
    if d_idx + WIN_FORWARD >= len(dates):
        return None

    entry_idx = d_idx + 1
    entry_open = float(open_[entry_idx])
    if entry_open <= 0:
        return None

    fut_low   = low[entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]
    fut_close = close[entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]
    if len(fut_close) < WIN_FORWARD:
        return None

    max_dd = (fut_low.min() - entry_open) / entry_open

    # 各 T+N close 水平
    cps = {}
    for n in CHECKPOINTS:
        c = fut_close[n-1] if n-1 < len(fut_close) else fut_close[-1]
        cps[n] = (c - entry_open) / entry_open

    all_above = all(cps[n] > 0 for n in CHECKPOINTS)
    dd_ok = max_dd >= DD_LIMIT

    label = int(all_above and dd_ok)

    return {
        "label": label,
        "entry_open": entry_open,
        "max_dd":  round(float(max_dd) * 100, 3),
        "r5_close":  round(float(cps[5]) * 100, 3),
        "r10_close": round(float(cps[10]) * 100, 3),
        "r20_close": round(float(cps[20]) * 100, 3),
        "r30_close": round(float(cps[30]) * 100, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=60)
    ap.add_argument("--sample-codes", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)
    import gap_fill_tushare; gap_fill_tushare.patch_engine(de)  # TDX 卡 4/22，用 tushare 补到最新

    sl_path = BASE_DIR / "output" / "stock_list.json"
    all_codes = list(json.loads(sl_path.read_text(encoding="utf-8"))["data"].keys())
    all_codes = [c for c in all_codes
                 if c.startswith(("60","00","30","688")) and not c.startswith("920")]
    if args.sample_codes > 0:
        all_codes = all_codes[:args.sample_codes]
    print(f"[池] 候选股票: {len(all_codes)}")

    # 交易日历
    sh_df = de._tdx.daily(symbol="600000")
    if "date" in sh_df.columns:
        trading_days = sorted(pd.to_datetime(sh_df["date"]).dt.strftime("%Y%m%d").unique())
    else:
        trading_days = sorted(pd.Series(sh_df.index).apply(
            lambda x: pd.to_datetime(x).strftime("%Y%m%d")).unique())

    today = datetime.now()
    start = today - timedelta(days=args.months * 30)
    end_cutoff = today - timedelta(days=45)  # 给 30 日前瞻留 buffer

    dates = [d for d in trading_days
             if datetime.strptime(d, "%Y%m%d") >= start
             and datetime.strptime(d, "%Y%m%d") <= end_cutoff]
    print(f"[日期] {len(dates)} 个交易日（{dates[0]} ~ {dates[-1]}）")

    ohlcv_all = load_ohlcv_all(de, all_codes)
    xg_arrays = precompute_xg(ohlcv_all, cfg)

    # 扫描
    print(f"\n[扫描] PIT 股票池 + XG 信号触发 + 标签")
    rows = []
    t0 = time.time()
    for i, d in enumerate(dates):
        res = filter_universe(all_codes, d,
                              mv_low=MV_LOW, mv_high=MV_HIGH,
                              pe_max=PE_MAX, pe_field=PE_FIELD)
        pool = res["kept"]

        for code in pool:
            xg = xg_arrays.get(code)
            if xg is None:
                continue
            oh = ohlcv_all[code]
            idx = np.searchsorted(oh["dates"], d, side="left")
            if idx >= len(oh["dates"]) or oh["dates"][idx] != d:
                continue
            if not bool(xg[idx]):
                continue  # 仅 XG=True 样本
            ev = evaluate_xg_hit(oh, idx)
            if ev is None:
                continue
            rows.append({"date": d, "code": code, **ev})

        if (i+1) % 100 == 0 or i == len(dates)-1:
            pos_now = sum(1 for r in rows if r["label"] == 1)
            print(f"  [{i+1}/{len(dates)}] {d} 累计 {len(rows)} 个 XG 触发, 正样本 {pos_now} ({pos_now/max(len(rows),1)*100:.1f}%)  耗时 {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    pos_rate = df["label"].mean() * 100
    print(f"\n[结果] 总 XG 触发: {len(df)}  正样本: {df.label.sum()} ({pos_rate:.2f}%)")

    out = BASE_DIR / "output" / f"xg_bull_labels_{args.months}m.parquet"
    df.to_parquet(out, index=False)
    print(f"→ {out}")

    # 基础统计
    print(f"\n=== 分布 ===")
    df_pos = df[df.label == 1].copy()
    print(f"涉及股票: {df_pos.code.nunique()}")
    print(f"T+30 close 分位（正样本）:")
    print(df_pos[["max_dd","r5_close","r10_close","r20_close","r30_close"]].describe().round(2).to_string())
    print(f"\n按年分布:")
    df_pos["year"] = df_pos.date.str[:4]
    print(df_pos.groupby("year").size().to_string())
    print(f"\n按星期分布:")
    df_pos["wd"] = pd.to_datetime(df_pos.date).dt.dayofweek.map({0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri"})
    print(df_pos.groupby("wd").size().to_string())


if __name__ == "__main__":
    main()
