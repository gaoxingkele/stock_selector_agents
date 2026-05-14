#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 5 种标签 — 右侧交易（双底突破颈线 / 下降趋势线突破）

正样本满足以下任一形态:

A. W 底颈线突破:
   - L_old ∈ [d-60, d-21] 最低
   - L_new ∈ [d-15, d-5] 最低
   - L_new ≥ L_old × 0.95（允许跌破 5% 内）
   - 若 L_new < L_old: vol[L_new] > MA20(vol)[L_new] × 1.5
   - H_mid = max(high) in (L_old_idx, L_new_idx)
   - close[d-1] > H_mid AND close[d] > H_mid（站稳 2 日）

B. 下降趋势线突破:
   - 局部高点 (i 满足: high[i] = max(high[i-5..i+5+1]))
   - 取近 90 日内最近 2 个降序局部高点连线
   - close[d-1] > line(d-1) AND close[d] > line(d)（站稳 2 日）

前瞻:
   - entry = open[d+1]
   - close[d+5/10/20] > entry  AND  min(low[d+1..d+20])/entry ≥ 0.95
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

# A: W 底参数
A_OLD_FAR = 60      # 老底窗口 [d-60, d-21]
A_OLD_NEAR = 21
A_NEW_FAR = 15      # 次底窗口 [d-15, d-5]
A_NEW_NEAR = 5
A_TOLERANCE = 0.05  # 次底允许跌破老底的最大幅度 5%
A_VOL_MULT = 1.5    # 跌破时要求的放量倍数

# B: 趋势线参数
B_LOCAL_FRACTAL = 5       # 局部高点 ±5 日定义
B_TRENDLINE_LOOKBACK = 90 # 近 90 日找局部高点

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
        if not {"open","high","low","close","volume"}.issubset(cols.keys()):
            skipped += 1; continue
        out[code] = {"dates": ds, **cols}
        if verbose and (i+1) % 1000 == 0:
            print(f"  [加载] {i+1}/{len(codes)}", flush=True)
    print(f"[加载] 成功 {len(out)}/{len(codes)}（跳过 {skipped}），耗时 {time.time()-t0:.1f}s")
    return out


# ────────────────────────────────────────────────────────────
#  形态 A: W 底突破
# ────────────────────────────────────────────────────────────

def detect_w_breakout(oh, d_idx):
    n = len(oh["close"])
    if d_idx < A_OLD_FAR:
        return None
    # 注：原 d_idx + WIN_FORWARD >= n 检查移至 evaluate_forward，保证实盘可用
    o = oh["open"]; h = oh["high"]; lo = oh["low"]; c = oh["close"]; v = oh["volume"]

    # 老底
    far_lows = lo[d_idx - A_OLD_FAR : d_idx - A_OLD_NEAR + 1]
    if len(far_lows) == 0:
        return None
    L_old_idx_rel = int(np.argmin(far_lows))
    L_old_idx = d_idx - A_OLD_FAR + L_old_idx_rel
    L_old = float(lo[L_old_idx])

    # 次底
    new_lows = lo[d_idx - A_NEW_FAR : d_idx - A_NEW_NEAR + 1]
    if len(new_lows) == 0:
        return None
    L_new_idx_rel = int(np.argmin(new_lows))
    L_new_idx = d_idx - A_NEW_FAR + L_new_idx_rel
    L_new = float(lo[L_new_idx])

    # 时间分离（>= 7 个交易日）
    if L_new_idx - L_old_idx < 7:
        return None

    # 允许次底低于一底 ≤ 5%（但需放量）
    diff = (L_new - L_old) / L_old
    needs_vol = False
    if diff < 0:
        if diff < -A_TOLERANCE:
            return None
        needs_vol = True
    if needs_vol:
        vol_start = max(0, L_new_idx - 20)
        vol_ma = float(np.mean(v[vol_start:L_new_idx])) if L_new_idx > vol_start else 1
        if vol_ma <= 0 or v[L_new_idx] / vol_ma < A_VOL_MULT:
            return None

    # 颈线 H_mid = max(high) 在两底之间
    if L_new_idx - 1 <= L_old_idx + 1:
        return None
    H_mid_arr = h[L_old_idx + 1 : L_new_idx]
    if len(H_mid_arr) == 0:
        return None
    H_mid_idx_rel = int(np.argmax(H_mid_arr))
    H_mid_idx = L_old_idx + 1 + H_mid_idx_rel
    H_mid = float(h[H_mid_idx])

    # 站稳 2 日突破
    if d_idx < 1:
        return None
    if not (c[d_idx-1] > H_mid and c[d_idx] > H_mid):
        return None

    return {
        "L_old_idx_rel": int(L_old_idx - d_idx),
        "L_new_idx_rel": int(L_new_idx - d_idx),
        "L_old_low": round(L_old, 3),
        "L_new_low": round(L_new, 3),
        "L_diff_pct": round(diff * 100, 2),
        "needs_vol": bool(needs_vol),
        "H_mid_idx_rel": int(H_mid_idx - d_idx),
        "H_mid": round(H_mid, 3),
        "neckline_break_pct": round((c[d_idx] - H_mid) / H_mid * 100, 2),
    }


# ────────────────────────────────────────────────────────────
#  形态 B: 下降趋势线突破
# ────────────────────────────────────────────────────────────

def detect_trendline_breakout(oh, d_idx):
    n = len(oh["close"])
    if d_idx < B_TRENDLINE_LOOKBACK + B_LOCAL_FRACTAL:
        return None
    h = oh["high"]; c = oh["close"]

    # 找局部高点（high[i] = max(high[i-5..i+5+1])）
    start_i = d_idx - B_TRENDLINE_LOOKBACK
    end_i = d_idx - B_LOCAL_FRACTAL  # 要求右侧也有 5 根，所以最多到 d-5
    locals_idx = []
    for i in range(start_i + B_LOCAL_FRACTAL, end_i + 1):
        window = h[i - B_LOCAL_FRACTAL : i + B_LOCAL_FRACTAL + 1]
        if h[i] >= window.max() - 1e-9:
            locals_idx.append(i)

    if len(locals_idx) < 2:
        return None

    # 取最近 2 个局部高点（按时间顺序）
    locals_idx.sort()
    H1_idx, H2_idx = locals_idx[-2], locals_idx[-1]
    H1, H2 = float(h[H1_idx]), float(h[H2_idx])

    # 必须降序
    if H2 >= H1:
        return None

    # 趋势线: y = H1 + slope * (x - H1_idx), slope < 0
    slope = (H2 - H1) / (H2_idx - H1_idx)
    if slope >= 0:
        return None

    def line_at(idx):
        return H1 + slope * (idx - H1_idx)

    # 站稳 2 日
    if d_idx < 1:
        return None
    line_d = line_at(d_idx)
    line_dm1 = line_at(d_idx - 1)
    if not (c[d_idx-1] > line_dm1 and c[d_idx] > line_d):
        return None

    return {
        "H1_idx_rel": int(H1_idx - d_idx),
        "H2_idx_rel": int(H2_idx - d_idx),
        "H1_high": round(H1, 3),
        "H2_high": round(H2, 3),
        "slope_per_day": round(slope, 5),
        "trendline_at_d": round(line_d, 3),
        "trendline_break_pct": round((c[d_idx] - line_d) / line_d * 100, 2),
    }


def evaluate_forward(oh, d_idx):
    o = oh["open"]; lo = oh["low"]; c = oh["close"]
    entry_idx = d_idx + 1
    if entry_idx + WIN_FORWARD >= len(c):
        return None
    entry_open = float(o[entry_idx])
    if entry_open <= 0:
        return None
    fut_low = lo[entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]
    fut_close = c[entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]
    if len(fut_close) < WIN_FORWARD:
        return None
    max_dd = (fut_low.min() - entry_open) / entry_open
    cps = {nn: (fut_close[nn-1] - entry_open) / entry_open for nn in CHECKPOINTS}
    all_above = all(cps[nn] > 0 for nn in CHECKPOINTS)
    dd_ok = max_dd >= DD_LIMIT
    label = int(all_above and dd_ok)
    return {
        "label": label,
        "entry_open": entry_open,
        "max_dd": round(float(max_dd) * 100, 3),
        "r5_close": round(float(cps[5]) * 100, 3),
        "r10_close": round(float(cps[10]) * 100, 3),
        "r20_close": round(float(cps[20]) * 100, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=60)
    ap.add_argument("--sample-codes", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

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
    print(f"[日期] {len(dates)} 个交易日 ({dates[0]} ~ {dates[-1]})")

    ohlcv_all = load_ohlcv_all(de, all_codes)

    print(f"\n[扫描] PIT + W 底 / 趋势线突破 + 前瞻")
    rows = []
    t0 = time.time()
    for i, d in enumerate(dates):
        res = filter_universe(all_codes, d,
                              mv_low=MV_LOW, mv_high=MV_HIGH,
                              pe_max=PE_MAX, pe_field=PE_FIELD)
        pool = res["kept"]

        for code in pool:
            oh = ohlcv_all.get(code)
            if oh is None: continue
            idx = np.searchsorted(oh["dates"], d, side="left")
            if idx >= len(oh["dates"]) or oh["dates"][idx] != d: continue

            wb = detect_w_breakout(oh, idx)
            tl = detect_trendline_breakout(oh, idx)
            if wb is None and tl is None:
                continue

            ev = evaluate_forward(oh, idx)
            if ev is None: continue

            row = {"date": d, "code": code,
                   "is_w_breakout": int(wb is not None),
                   "is_trendline_breakout": int(tl is not None),
                   **ev}
            if wb is not None:
                for k, v in wb.items():
                    row[f"wb_{k}"] = v
            if tl is not None:
                for k, v in tl.items():
                    row[f"tl_{k}"] = v
            rows.append(row)

        if (i+1) % 100 == 0 or i == len(dates) - 1:
            pos = sum(1 for r in rows if r["label"] == 1)
            print(f"  [{i+1}/{len(dates)}] {d}  累计 {len(rows)}  "
                  f"正 {pos} ({pos/max(len(rows),1)*100:.1f}%)  "
                  f"耗时 {time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        print("无候选"); return
    pos_rate = df.label.mean() * 100
    print(f"\n[结果] 触发 {len(df)}, 正样本 {df.label.sum()} ({pos_rate:.2f}%)")

    out = BASE_DIR / "output" / f"right_side_labels_{args.months}m.parquet"
    df.to_parquet(out, index=False)
    print(f"→ {out}")

    print(f"\n=== 形态分类 ===")
    cnt = df.groupby(["is_w_breakout","is_trendline_breakout"]).agg(
        n=("label","count"), pos=("label","sum")).reset_index()
    cnt["rate%"] = (cnt["pos"] / cnt["n"] * 100).round(1)
    print(cnt.to_string(index=False))

    print(f"\n=== 按年分布 ===")
    df["year"] = df.date.str[:4]
    print(df.groupby("year").agg(n=("label","count"),
                                  pos=("label","sum")).to_string())


if __name__ == "__main__":
    main()
