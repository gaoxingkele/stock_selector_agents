#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增量给现有 B 版 npz 追加 3 个 MA 斜率类特征：
  slope_ma10_5d      — MA10 近 5 日线性回归斜率（归一化）
  ma5_ma10_diff      — (MA5 - MA10) / MA10
  slope_ma20_accel   — slope_ma20_5d - slope_ma20_20d（斜率加速度）

输入: output/bottom_features_B_36m.npz
输出: output/bottom_features_B_slope_36m.npz  (X shape 39 features)
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd

import data_engine  # noqa: F401
from config import load_config
from data_engine import DataEngine

BASE_DIR = Path(__file__).parent
SRC_NPZ = BASE_DIR / "output" / "bottom_features_B_36m.npz"
OUT_NPZ = BASE_DIR / "output" / "bottom_features_B_slope_36m.npz"

WIN_LEFT = 15
WIN_RIGHT = 0
T = WIN_LEFT + WIN_RIGHT + 1  # 16

NEW_FEAT_NAMES = ["slope_ma10_5d", "ma5_ma10_diff", "slope_ma20_accel"]


def rolling_slope(arr: np.ndarray, win: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    x = np.arange(win, dtype=float)
    x_c = x - x.mean()
    den = (x_c ** 2).sum()
    for i in range(win - 1, n):
        w = arr[i - win + 1 : i + 1]
        if np.any(np.isnan(w)):
            continue
        y_c = w - w.mean()
        out[i] = (x_c * y_c).sum() / den
    return out


def compute_new_timeseries(close: np.ndarray) -> dict:
    s = pd.Series(close)
    ma5  = s.rolling(5).mean().values
    ma10 = s.rolling(10).mean().values
    ma20 = s.rolling(20).mean().values

    slope_ma10_5d  = rolling_slope(ma10, 5)
    slope_ma20_5d  = rolling_slope(ma20, 5)
    slope_ma20_20d = rolling_slope(ma20, 20)

    # 归一化为 "相对均线值的斜率"
    slope_ma10_5d_n = slope_ma10_5d / np.where(ma10 > 0, ma10, np.nan)
    slope_ma20_5d_n = slope_ma20_5d / np.where(ma20 > 0, ma20, np.nan)
    slope_ma20_20d_n = slope_ma20_20d / np.where(ma20 > 0, ma20, np.nan)

    ma5_ma10_diff = (ma5 - ma10) / np.where(ma10 > 0, ma10, np.nan)
    slope_ma20_accel = slope_ma20_5d_n - slope_ma20_20d_n

    return {
        "slope_ma10_5d":    slope_ma10_5d_n.astype(np.float32),
        "ma5_ma10_diff":    ma5_ma10_diff.astype(np.float32),
        "slope_ma20_accel": slope_ma20_accel.astype(np.float32),
    }


def load_ohlcv_close(de, code):
    df = de._tdx.daily(symbol=code)
    if df is None or len(df) < 50:
        return None
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
    else:
        dates = pd.Series(df.index).apply(
            lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
    for c in ["close","收盘"]:
        if c in df.columns:
            return dates, df[c].astype(float).values
    return None


def main():
    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    print(f"[读] {SRC_NPZ}")
    d = np.load(SRC_NPZ, allow_pickle=True)
    X_old = d["X"]; y = d["y"]; dates = d["date"]; codes = d["code"]
    r5 = d["r5"]; r10 = d["r10"]; r20 = d["r20"]; dd = d["dd"]
    old_names = list(d["feature_names"])
    N, T_old, F_old = X_old.shape
    assert T_old == T, f"T mismatch: {T_old} vs {T}"
    print(f"  原始 X={X_old.shape}  特征数 {F_old}")

    unique_codes = sorted(set(codes.tolist()))
    print(f"  unique codes: {len(unique_codes)}")

    print(f"\n[计算] 3 个新特征时序 (code → 1 次 TDX 读)")
    new_ts = {}  # code -> dict[feat -> np.array]
    code_dates = {}  # code -> np.array of dates
    t0 = time.time()
    skipped = 0
    for i, code in enumerate(unique_codes):
        r = load_ohlcv_close(de, code)
        if r is None:
            skipped += 1; continue
        date_arr, close = r
        new_ts[code] = compute_new_timeseries(close)
        code_dates[code] = date_arr
        if (i+1) % 500 == 0:
            print(f"  {i+1}/{len(unique_codes)}  耗时 {time.time()-t0:.1f}s")
    print(f"[计算] 完成 {len(new_ts)} code (跳过 {skipped})  {time.time()-t0:.1f}s")

    print(f"\n[切窗] 对每个样本切 [{-WIN_LEFT}, {WIN_RIGHT}] 日窗口")
    X_new_extra = np.full((N, T, 3), np.nan, dtype=np.float32)
    miss = 0
    t0 = time.time()
    for idx in range(N):
        code = codes[idx]
        d_str = dates[idx]
        rec = new_ts.get(code)
        if rec is None:
            miss += 1; continue
        dts = code_dates[code]
        di = np.searchsorted(dts, d_str, side="left")
        if di >= len(dts) or dts[di] != d_str:
            miss += 1; continue
        if di < WIN_LEFT or di + WIN_RIGHT >= len(dts):
            miss += 1; continue
        # 切 16 日窗口
        for j, fn in enumerate(NEW_FEAT_NAMES):
            arr = rec[fn]
            X_new_extra[idx, :, j] = arr[di - WIN_LEFT : di + WIN_RIGHT + 1]
        if (idx+1) % 200000 == 0:
            print(f"  {idx+1}/{N}  耗时 {time.time()-t0:.1f}s")
    print(f"[切窗] 完成  缺失 {miss}  耗时 {time.time()-t0:.1f}s")

    # 合并
    X_merged = np.concatenate([X_old, X_new_extra], axis=2)  # (N, 16, 39)
    names_merged = old_names + NEW_FEAT_NAMES

    nan_rate = np.isnan(X_merged).mean() * 100
    print(f"\n[合并] X={X_merged.shape}  新特征 NaN 率 {np.isnan(X_new_extra).mean()*100:.2f}%  总 NaN 率 {nan_rate:.2f}%")

    np.savez_compressed(OUT_NPZ,
        X=X_merged, y=y,
        code=codes, date=dates,
        r5=r5, r10=r10, r20=r20, dd=dd,
        feature_names=np.array(names_merged))
    print(f"→ {OUT_NPZ}  大小 {OUT_NPZ.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
