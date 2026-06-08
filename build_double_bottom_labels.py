#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双底模式标签（缠论二买 / 三浪起点）

形态 (扫描日 d 满足以下 4 组条件):

(1) 底分型雏形：
    low[d-2] = min(low[d-3], low[d-2], low[d-1])
    close[d-1] > open[d-1]  AND  close[d]   > open[d]   （两连阳）
    close[d]   > high[d-2]                               （反包 d-2）

(2) 次低位置：
    L_new_idx = d-2
    L_new = low[L_new_idx]  是 [d-10, d-1] 内最低
    L_old_idx, L_old = argmin(low[d-30 .. d-11])
    L_new > L_old                                        （抬高）
    L_new 是 [d-30, d-1] 内的第二低（L_old 是最低）

(3) L_old 恐慌特征：
    (open[L_old] - low[L_old]) / open[L_old] > 0.02     （下影 > 2%）
    volume[L_old] / mean(volume[L_old-20 .. L_old-1]) > 1.5   （放量）

(4) 未来 20 日：
    close[d+5] / entry_open  > 1     持续水上
    close[d+10] / entry_open > 1
    close[d+20] / entry_open > 1
    min(low[d+1..d+20]) / entry_open >= 0.95            （DD 不破 -5%）

输出 output/double_bottom_labels_60m.parquet
"""
import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import data_engine  # noqa
from config import load_config
from data_engine import DataEngine
from fundamentals_cache import filter_universe

BASE_DIR = Path(__file__).parent

WIN_FORWARD = 20
DD_LIMIT = -0.05
CHECKPOINTS = [5, 10, 20]

# 形态参数（默认值）
RECENT_WIN = 10          # L_new 在 [d-RECENT_WIN, d-1] 内最低
OLD_WIN_FAR = 30         # L_old 在 [d-OLD_WIN_FAR, d-OLD_WIN_NEAR] 内最低
OLD_WIN_NEAR = 11
SHADOW_MIN = 0.02        # 下影 > 2%
VOL_MULT = 1.5           # 放量 > 1.5 × MA20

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


def detect_double_bottom(oh, d_idx):
    """返回 dict 或 None（不匹配）"""
    o = oh["open"]; h = oh["high"]; lo = oh["low"]
    c = oh["close"]; v = oh["volume"]
    n = len(c)
    if d_idx < OLD_WIN_FAR or d_idx + WIN_FORWARD >= n:
        return None

    # (1) 底分型雏形 + 两连阳反包
    if not (lo[d_idx-2] < lo[d_idx-1] and lo[d_idx-2] < lo[d_idx]):
        return None
    if not (c[d_idx-1] > o[d_idx-1] and c[d_idx] > o[d_idx]):
        return None
    if not (c[d_idx] > h[d_idx-2]):
        return None

    L_new_idx = d_idx - 2
    L_new = lo[L_new_idx]

    # (2) L_new 是 [d-RECENT_WIN, d-1] 内最低
    recent_lows = lo[d_idx - RECENT_WIN : d_idx]
    if L_new > recent_lows.min() + 1e-9:
        return None

    # L_old 在 [d-30, d-11] 内最低
    far_window_lows = lo[d_idx - OLD_WIN_FAR : d_idx - OLD_WIN_NEAR + 1]
    if len(far_window_lows) == 0:
        return None
    L_old_rel = int(np.argmin(far_window_lows))
    L_old_idx = d_idx - OLD_WIN_FAR + L_old_rel
    L_old = lo[L_old_idx]

    # 次低抬高
    if L_new <= L_old:
        return None

    # L_new 在 [d-30, d-1] 是第二低 (L_old 是最低)：允许排名 ≤ 3
    all_lows_30 = lo[d_idx - OLD_WIN_FAR : d_idx]
    rank = int((all_lows_30 < L_new).sum())
    if rank > 3:
        return None

    # (3) L_old 恐慌特征
    shadow = (o[L_old_idx] - lo[L_old_idx]) / max(o[L_old_idx], 1e-9)
    if shadow < SHADOW_MIN:
        return None
    vol_window_start = max(0, L_old_idx - 20)
    vol_ma = float(np.mean(v[vol_window_start:L_old_idx])) if L_old_idx > vol_window_start else float(v[L_old_idx])
    if vol_ma <= 0 or v[L_old_idx] / vol_ma < VOL_MULT:
        return None

    # 诊断字段
    return {
        "L_old_idx_rel": int(L_old_idx - d_idx),  # 负数，如 -20
        "L_old_low":     float(L_old),
        "L_new_idx_rel": -2,
        "L_new_low":     float(L_new),
        "ll_uplift_pct": round(float((L_new - L_old) / L_old * 100), 3),
        "ll_time_gap":   int(L_new_idx - L_old_idx),
        "ll_slope_per_day_pct": round(float((L_new - L_old) / L_old * 100 /
                                             max(L_new_idx - L_old_idx, 1)), 4),
        "L_old_shadow_pct": round(float(shadow * 100), 3),
        "L_old_vol_ratio":  round(float(v[L_old_idx] / vol_ma), 3),
    }


def evaluate_forward(oh, d_idx):
    """从 d+1 开盘进场，返回 label + 诊断"""
    o = oh["open"]; lo = oh["low"]; c = oh["close"]
    entry_idx = d_idx + 1
    if entry_idx + WIN_FORWARD >= len(c):
        return None
    entry_open = float(o[entry_idx])
    if entry_open <= 0:
        return None
    fut_low   = lo[entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]
    fut_close = c[entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]
    if len(fut_close) < WIN_FORWARD:
        return None

    max_dd = (fut_low.min() - entry_open) / entry_open
    cps = {}
    for nn in CHECKPOINTS:
        v = fut_close[nn-1] if nn-1 < len(fut_close) else fut_close[-1]
        cps[nn] = (v - entry_open) / entry_open
    all_above = all(cps[nn] > 0 for nn in CHECKPOINTS)
    dd_ok = max_dd >= DD_LIMIT
    label = int(all_above and dd_ok)

    return {
        "label":      label,
        "entry_open": entry_open,
        "max_dd":     round(float(max_dd) * 100, 3),
        "r5_close":   round(float(cps[5]) * 100, 3),
        "r10_close":  round(float(cps[10]) * 100, 3),
        "r20_close":  round(float(cps[20]) * 100, 3),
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

    sh_df = de._tdx.daily(symbol="600000")
    if "date" in sh_df.columns:
        trading_days = sorted(pd.to_datetime(sh_df["date"]).dt.strftime("%Y%m%d").unique())
    else:
        trading_days = sorted(pd.Series(sh_df.index).apply(
            lambda x: pd.to_datetime(x).strftime("%Y%m%d")).unique())

    today = datetime.now()
    start = today - timedelta(days=args.months * 30)
    end_cutoff = today - timedelta(days=35)
    dates = [d for d in trading_days
             if datetime.strptime(d, "%Y%m%d") >= start
             and datetime.strptime(d, "%Y%m%d") <= end_cutoff]
    print(f"[日期] {len(dates)} 交易日（{dates[0]} ~ {dates[-1]}）")

    ohlcv_all = load_ohlcv_all(de, all_codes)

    # 扫描
    print(f"\n[扫描] PIT 股票池 + 双底模式检测 + 前瞻 label")
    rows = []
    t0 = time.time()
    for i, d in enumerate(dates):
        res = filter_universe(all_codes, d,
                              mv_low=MV_LOW, mv_high=MV_HIGH,
                              pe_max=PE_MAX, pe_field=PE_FIELD)
        pool = res["kept"]

        hits_today = 0
        for code in pool:
            oh = ohlcv_all.get(code)
            if oh is None:
                continue
            idx = np.searchsorted(oh["dates"], d, side="left")
            if idx >= len(oh["dates"]) or oh["dates"][idx] != d:
                continue
            shape = detect_double_bottom(oh, idx)
            if shape is None:
                continue
            ev = evaluate_forward(oh, idx)
            if ev is None:
                continue
            hits_today += 1
            rows.append({"date": d, "code": code, **shape, **ev})

        if (i+1) % 100 == 0 or i == len(dates)-1:
            pos = sum(1 for r in rows if r["label"] == 1)
            print(f"  [{i+1}/{len(dates)}] {d}  今日命中 {hits_today}  累计 {len(rows)}  "
                  f"正样本 {pos} ({pos/max(len(rows),1)*100:.1f}%)  耗时 {time.time()-t0:.1f}s",
                  flush=True)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        print("未命中任何双底形态"); return
    pos_rate = df["label"].mean() * 100
    print(f"\n[结果] 双底触发: {len(df)}  正样本: {df.label.sum()} ({pos_rate:.2f}%)")

    out = BASE_DIR / "output" / f"double_bottom_labels_{args.months}m.parquet"
    df.to_parquet(out, index=False)
    print(f"→ {out}")

    print(f"\n=== 分布 ===")
    df_pos = df[df.label == 1].copy()
    print(f"涉及股票: {df_pos.code.nunique()}")
    print(f"\n正样本 T+N close 分位:")
    print(df_pos[["max_dd","r5_close","r10_close","r20_close",
                   "ll_uplift_pct","ll_time_gap","L_old_shadow_pct","L_old_vol_ratio"]].describe().round(2).to_string())
    print(f"\n按年分布:")
    df["year"] = df.date.str[:4]
    stats = df.groupby("year").agg(n=("label","count"),
                                    pos=("label","sum")).reset_index()
    stats["rate%"] = (stats["pos"] / stats["n"] * 100).round(1)
    print(stats.to_string(index=False))

    print(f"\n按星期分布:")
    df_pos["wd"] = pd.to_datetime(df_pos.date).dt.dayofweek.map(
        {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri"})
    print(df_pos.groupby("wd").size().to_string())


if __name__ == "__main__":
    main()
