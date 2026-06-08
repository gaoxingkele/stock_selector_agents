#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
局部底分类器 — P0.1: Label 生成

扫描 3 年回测区间，对 PIT 股票池（mv∈[30亿,1000亿] + 0<pe_ttm<60）
逐日逐股生成 label：
  positive = is_local_min ∧ forward_20d_clean_uptrend

  is_local_min          = close[d] == min(close[d-5 .. d+5])
  forward_20d_clean     = from open[d+1]:
                          min(low[d+1..d+20]) >= open*0.95
                          max(close[d+1..d+5]) > open*1.03
                          max(close[d+1..d+10]) > open*1.08
                          max(close[d+1..d+20]) > open*1.12

输出: output/bottom_labels_<months>m.parquet
"""
import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import data_engine  # noqa: F401
from config import load_config
from data_engine import DataEngine
from fundamentals_cache import filter_universe

BASE_DIR = Path(__file__).parent

# ── 标签阈值 ──
WIN_LOCAL = 5          # 局部最低窗口：close[d] vs close[d-5..d+5]
WIN_FORWARD = 20       # 前瞻评估
DD_LIMIT = -0.05
T5_MIN = 0.03
T10_MIN = 0.08
T20_MIN = 0.12

# ── 股票池阈值（用户指定）──
MV_LOW = 30e8
MV_HIGH = 1000e8
PE_MAX = 60.0
PE_FIELD = "pe_ttm"


def load_ohlcv_all(de, codes, verbose=True):
    """一次性预加载 TDX 日线，按 code 存 dict of np.arrays"""
    t0 = time.time()
    out = {}
    skipped = 0
    for i, code in enumerate(codes):
        try:
            df = de._tdx.daily(symbol=code)
        except Exception:
            skipped += 1; continue
        if df is None or len(df) < 100:
            skipped += 1; continue
        if "date" in df.columns:
            ds = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
        else:
            ds = pd.Series(df.index).apply(
                lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
        cmap = {"open":"open","high":"high","low":"low","close":"close",
                "开盘":"open","最高":"high","最低":"low","收盘":"close"}
        cols = {}
        for c in df.columns:
            if c in cmap:
                cols[cmap[c]] = df[c].astype(float).values
        if not {"open","high","low","close"}.issubset(cols.keys()):
            skipped += 1; continue
        out[code] = {"dates": ds, **cols}
        if verbose and (i+1) % 1000 == 0:
            print(f"  [加载] {i+1}/{len(codes)}")
    print(f"[加载] 成功 {len(out)}/{len(codes)}（跳过 {skipped}），耗时 {time.time()-t0:.1f}s")
    return out


def evaluate_day(ohlcv, d_idx):
    """对 d_idx（今日）生成 label。
    需要 d_idx-5 存在、d_idx+20 存在（有足够历史 + 前瞻）
    返回 dict 或 None（数据不足）
    """
    dates = ohlcv["dates"]
    close = ohlcv["close"]
    low   = ohlcv["low"]
    open_ = ohlcv["open"]

    n = len(dates)
    if d_idx < WIN_LOCAL or d_idx + WIN_FORWARD >= n:
        return None

    # is_local_min: close[d] 是 [d-5, d+5] 里的最低收盘
    window_close = close[d_idx - WIN_LOCAL : d_idx + WIN_LOCAL + 1]
    if close[d_idx] > window_close.min() + 1e-9:
        is_local_min = False
    else:
        is_local_min = True

    # forward 评估：从 d+1 开盘为 entry
    entry_idx = d_idx + 1
    entry_open = float(open_[entry_idx])
    if entry_open <= 0:
        return None

    future_low   = low[entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]
    future_close = close[entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]

    if len(future_low) < WIN_FORWARD:
        return None

    max_dd = (future_low.min() - entry_open) / entry_open
    r5  = (future_close[:5].max()  - entry_open) / entry_open
    r10 = (future_close[:10].max() - entry_open) / entry_open
    r20 = (future_close[:20].max() - entry_open) / entry_open

    forward_ok = (max_dd >= DD_LIMIT
                  and r5 > T5_MIN
                  and r10 > T10_MIN
                  and r20 > T20_MIN)
    label = int(is_local_min and forward_ok)

    return {
        "is_local_min": bool(is_local_min),
        "forward_ok": bool(forward_ok),
        "label": label,
        "entry_open": entry_open,
        "max_dd": round(float(max_dd) * 100, 3),
        "r5_peak":  round(float(r5)  * 100, 3),
        "r10_peak": round(float(r10) * 100, 3),
        "r20_peak": round(float(r20) * 100, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=36)
    ap.add_argument("--sample-codes", type=int, default=0,
                    help="code 上限抽样（0=全市场；调试可设 200）")
    args = ap.parse_args()

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)
    import gap_fill_tushare; gap_fill_tushare.patch_engine(de)  # TDX 卡 4/22，用 tushare 补到最新

    # 股票池
    sl_path = BASE_DIR / "output" / "stock_list.json"
    all_codes = list(json.loads(sl_path.read_text(encoding="utf-8"))["data"].keys())
    all_codes = [c for c in all_codes
                 if c.startswith(("60","00","30","688")) and not c.startswith("920")]
    if args.sample_codes > 0:
        all_codes = all_codes[:args.sample_codes]
    print(f"[池] 候选股票: {len(all_codes)}")

    # 交易日
    sh_df = de._tdx.daily(symbol="600000")
    if "date" in sh_df.columns:
        trading_days = sorted(pd.to_datetime(sh_df["date"]).dt.strftime("%Y%m%d").unique())
    else:
        trading_days = sorted(pd.Series(sh_df.index).apply(
            lambda x: pd.to_datetime(x).strftime("%Y%m%d")).unique())

    today = datetime.now()
    start = today - timedelta(days=args.months * 30)
    end_cutoff = today - timedelta(days=35)  # 留 25 日前瞻 buffer

    dates = [d for d in trading_days
             if datetime.strptime(d, "%Y%m%d") >= start
             and datetime.strptime(d, "%Y%m%d") <= end_cutoff]
    print(f"[日期] {len(dates)} 个交易日（{dates[0]} ~ {dates[-1]}）")

    # 一次性预加载
    ohlcv_all = load_ohlcv_all(de, all_codes)

    # 逐日扫描
    print(f"\n[扫描] Point-in-time universe + label")
    rows = []
    t0 = time.time()
    for i, d in enumerate(dates):
        # PIT 股票池
        res = filter_universe(all_codes, d,
                              mv_low=MV_LOW, mv_high=MV_HIGH,
                              pe_max=PE_MAX, pe_field=PE_FIELD)
        pool = res["kept"]

        n_hit = 0
        for code in pool:
            ohlcv = ohlcv_all.get(code)
            if ohlcv is None:
                continue
            # d 在这只票的日期里的下标
            idx = np.searchsorted(ohlcv["dates"], d, side="left")
            if idx >= len(ohlcv["dates"]) or ohlcv["dates"][idx] != d:
                continue
            ev = evaluate_day(ohlcv, idx)
            if ev is None:
                continue
            if ev["label"] == 1:
                n_hit += 1
            rows.append({"date": d, "code": code, **ev})

        if (i+1) % 50 == 0 or i == len(dates)-1:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(dates)}] {d} pool={len(pool)} "
                  f"samples_today={sum(1 for r in rows if r['date']==d)} "
                  f"pos_today={n_hit} (累计{len(rows)}行) elapsed={elapsed:.1f}s")

    df = pd.DataFrame(rows)
    pos_rate = df["label"].mean() * 100
    print(f"\n[结果] 总样本: {len(df)}, 正样本: {df.label.sum()} ({pos_rate:.2f}%)")

    out = BASE_DIR / "output" / f"bottom_labels_{args.months}m.parquet"
    df.to_parquet(out, index=False)
    print(f"→ {out}")

    # 基础统计
    print(f"\n=== 正样本分布 ===")
    df_pos = df[df.label == 1].copy()
    print(f"涉及股票: {df_pos.code.nunique()}")
    print(f"每只票正样本均值: {len(df_pos)/max(df_pos.code.nunique(),1):.2f}")
    print(f"\n正样本 peak 收益分位:")
    print(df_pos[["max_dd","r5_peak","r10_peak","r20_peak"]].describe().round(2).to_string())
    print(f"\n按年分布:")
    df_pos["year"] = df_pos.date.str[:4]
    print(df_pos.groupby("year").size().to_string())


if __name__ == "__main__":
    main()
