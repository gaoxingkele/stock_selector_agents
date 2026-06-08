#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
局部底分类器 — P0.2: 特征矩阵构建（A 版，中心对齐窗口 [d-10, d+5]）

输入: output/bottom_labels_36m.parquet
输出: output/bottom_features_A_36m.npz  {X, y, meta}
      X: (N, T=16, F=36) float32
      y: (N,) int8  (0/1)
      meta: dict-like arrays {code, date, r5_peak, r10_peak, r20_peak, max_dd}

特征族（36 个，baseline 版本）:
  KBAR 6 | MA 位置 5 | MA 斜率 2 | 动量 6 | 区间位置 3
  波动 2 | 量能 3 | OBV slope 1 | 震荡 4 | 趋势强度 1 | 回撤 1 | XG 2
"""
import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import data_engine  # noqa: F401
from config import load_config
from data_engine import DataEngine
from xang_signal import compute_xg_series
from pattern_factors import compute_all_extra_features, EXTRA_FEATURE_NAMES

try:
    import talib
    TALIB_OK = True
except ImportError:
    TALIB_OK = False

BASE_DIR = Path(__file__).parent

# 窗口：A 版中心对齐 [d-10, d+5]，B 版因果 [d-15, d+0] —— 都是 16 根 K
DEFAULT_WIN_LEFT = 10
DEFAULT_WIN_RIGHT = 5

BASE_FEATURE_NAMES = [
    # KBAR (6)
    "kmid","klen","kmid2","kup","klow","ksft",
    # MA 位置 (5) - close/MA_N 比例
    "px_over_ma5","px_over_ma10","px_over_ma20","px_over_ma60","px_over_ma120",
    # MA 斜率 (2) - 线性回归斜率除以均线值
    "slope_ma20_20d","slope_ma60_60d",
    # 动量 (6)
    "ret_1d","ret_5d","ret_10d","ret_20d","ret_60d","ret_120d",
    # 区间位置 (3) - 百分位
    "pct_in_20d","pct_in_60d","pct_in_120d",
    # 波动 (2)
    "atr14_over_close","std_ret_20d",
    # 量能 (3)
    "vol_ratio_5_20","vol_ratio_1_20","vol_zscore_20d",
    # OBV slope (1)
    "obv_slope_20d",
    # 震荡 (4)
    "rsi14","kdj_j","cci14","willr14",
    # 趋势强度 (1)
    "adx14",
    # 回撤 (1)
    "px_over_60d_high",
    # XG 元素 (2)
    "bwl","swma_llv_bars",
]


# ═════════════════════════════════════════════════════════════════════
#  特征计算（每只股票一次性算时序）
# ═════════════════════════════════════════════════════════════════════

def rolling_slope(arr: np.ndarray, win: int) -> np.ndarray:
    """每个位置的过去 win 天的线性回归斜率"""
    n = len(arr)
    out = np.full(n, np.nan)
    x = np.arange(win, dtype=float)
    x_mean = x.mean()
    x_centered = x - x_mean
    denom = (x_centered ** 2).sum()
    for i in range(win - 1, n):
        w = arr[i - win + 1 : i + 1]
        if np.any(np.isnan(w)):
            continue
        y_centered = w - w.mean()
        out[i] = (x_centered * y_centered).sum() / denom
    return out


def rolling_percentile(arr: np.ndarray, win: int) -> np.ndarray:
    """每个位置：arr[i] 在过去 win 天（包含当日）内的百分位"""
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(win - 1, n):
        w = arr[i - win + 1 : i + 1]
        out[i] = (w < arr[i]).sum() / win
    return out


def compute_feature_timeseries(open_, high, low, close, vol, extended=False) -> pd.DataFrame:
    """对单只股票计算时间序列特征，返回 DataFrame（index 是 0..n-1）
    extended=True: 额外加 13 个 stockagent-analysis 迁移特征
    """
    n = len(close)
    feat = {}

    # ── KBAR（当日）──
    eps = 1e-12
    o = np.maximum(open_, eps)
    rng = np.maximum(high - low, eps)
    feat["kmid"] = (close - open_) / o
    feat["klen"] = (high - low) / o
    feat["kmid2"] = (close - open_) / rng
    feat["kup"] = (high - np.maximum(open_, close)) / o
    feat["klow"] = (np.minimum(open_, close) - low) / o
    feat["ksft"] = (2 * close - high - low) / o

    # ── 均线 ──
    s = pd.Series(close)
    for win in [5, 10, 20, 60, 120]:
        ma = s.rolling(win, min_periods=win).mean().values
        feat[f"px_over_ma{win}"] = close / np.where(ma > 0, ma, np.nan) - 1.0

    # MA 斜率（20/60 日）
    ma20 = s.rolling(20).mean().values
    ma60 = s.rolling(60).mean().values
    feat["slope_ma20_20d"] = rolling_slope(ma20, 20) / np.where(ma20 > 0, ma20, np.nan)
    feat["slope_ma60_60d"] = rolling_slope(ma60, 60) / np.where(ma60 > 0, ma60, np.nan)

    # ── 动量 ──
    for n_ in [1, 5, 10, 20, 60, 120]:
        shifted = pd.Series(close).shift(n_).values
        feat[f"ret_{n_}d"] = (close / np.where(shifted > 0, shifted, np.nan) - 1.0)

    # ── 区间位置 ──
    for win in [20, 60, 120]:
        feat[f"pct_in_{win}d"] = rolling_percentile(close, win)

    # ── 波动 ──
    if TALIB_OK:
        atr14 = talib.ATR(high, low, close, timeperiod=14)
    else:
        # 降级实现
        tr1 = high[1:] - low[1:]
        tr2 = np.abs(high[1:] - close[:-1])
        tr3 = np.abs(low[1:] - close[:-1])
        tr = np.maximum(np.maximum(tr1, tr2), tr3)
        tr = np.concatenate([[np.nan], tr])
        atr14 = pd.Series(tr).rolling(14).mean().values
    feat["atr14_over_close"] = atr14 / np.where(close > 0, close, np.nan)
    ret1 = pd.Series(close).pct_change().values
    feat["std_ret_20d"] = pd.Series(ret1).rolling(20).std().values

    # ── 量能 ──
    vol_s = pd.Series(vol.astype(float))
    vol_ma5 = vol_s.rolling(5).mean().values
    vol_ma20 = vol_s.rolling(20).mean().values
    vol_std20 = vol_s.rolling(20).std().values
    feat["vol_ratio_5_20"] = vol_ma5 / np.where(vol_ma20 > 0, vol_ma20, np.nan)
    feat["vol_ratio_1_20"] = vol / np.where(vol_ma20 > 0, vol_ma20, np.nan)
    feat["vol_zscore_20d"] = (vol - vol_ma20) / np.where(vol_std20 > 0, vol_std20, np.nan)

    # ── OBV slope ──
    pct = np.concatenate([[0.0], np.diff(close)])
    obv = np.cumsum(np.where(pct > 0, vol, np.where(pct < 0, -vol, 0)))
    feat["obv_slope_20d"] = rolling_slope(obv.astype(float), 20) / (
        np.abs(pd.Series(obv).rolling(20).mean().values) + 1e-6)

    # ── 震荡 ──
    if TALIB_OK:
        feat["rsi14"]  = talib.RSI(close, timeperiod=14)
        k, d = talib.STOCH(high, low, close, fastk_period=9, slowk_period=3, slowd_period=3)
        feat["kdj_j"]  = 3 * k - 2 * d
        feat["cci14"]  = talib.CCI(high, low, close, timeperiod=14)
        feat["willr14"]= talib.WILLR(high, low, close, timeperiod=14)
        feat["adx14"]  = talib.ADX(high, low, close, timeperiod=14)
    else:
        # 最小降级：RSI
        delta = np.diff(close, prepend=close[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        avg_gain = pd.Series(gain).rolling(14).mean().values
        avg_loss = pd.Series(loss).rolling(14).mean().values
        rs = avg_gain / np.where(avg_loss > 0, avg_loss, np.nan)
        feat["rsi14"] = 100 - 100 / (1 + rs)
        feat["kdj_j"]  = np.full(n, np.nan)
        feat["cci14"]  = np.full(n, np.nan)
        feat["willr14"]= np.full(n, np.nan)
        feat["adx14"]  = np.full(n, np.nan)

    # ── 回撤 ──
    high60 = pd.Series(high).rolling(60).max().values
    feat["px_over_60d_high"] = close / np.where(high60 > 0, high60, np.nan) - 1.0

    # ── XG 元素 ──
    try:
        xg_res = compute_xg_series(close, high, low, vol)
        feat["bwl"] = xg_res["bwl"]
        feat["swma_llv_bars"] = xg_res["swma_llv_bars"]
    except Exception:
        feat["bwl"] = np.full(n, np.nan)
        feat["swma_llv_bars"] = np.full(n, np.nan)

    feature_names = list(BASE_FEATURE_NAMES)
    if extended:
        extra = compute_all_extra_features(open_, high, low, close, vol)
        feat.update(extra)
        feature_names += list(EXTRA_FEATURE_NAMES)

    df = pd.DataFrame({k: feat[k] for k in feature_names})
    return df


# ═════════════════════════════════════════════════════════════════════
#  主流程
# ═════════════════════════════════════════════════════════════════════

def load_ohlcv(de, code):
    """返回 dict: dates, open, high, low, close, volume (已升序对齐)"""
    df = de._tdx.daily(symbol=code)
    if df is None or len(df) < 200:
        return None
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
    else:
        dates = pd.Series(df.index).apply(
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
        return None
    return {"dates": dates, **cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="output/bottom_labels_36m.parquet")
    ap.add_argument("--out", default="output/bottom_features_A_36m.npz")
    ap.add_argument("--max-codes", type=int, default=0,
                    help="调试：只处理前 N 个 code（0=全量）")
    ap.add_argument("--win-left", type=int, default=DEFAULT_WIN_LEFT,
                    help="窗口左偏（过去 N 天）")
    ap.add_argument("--win-right", type=int, default=DEFAULT_WIN_RIGHT,
                    help="窗口右偏（未来 N 天）；B 版设 0")
    ap.add_argument("--extended", action="store_true",
                    help="启用扩展特征 (+13 个 channel/量价/K线)")
    args = ap.parse_args()
    WIN_LEFT = args.win_left
    WIN_RIGHT = args.win_right
    T = WIN_LEFT + 1 + WIN_RIGHT
    print(f"[窗口] left={WIN_LEFT}  right={WIN_RIGHT}  T={T}")

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)
    import gap_fill_tushare; gap_fill_tushare.patch_engine(de)  # TDX 卡 4/22，用 tushare 补到最新

    print(f"[读取 labels] {args.labels}")
    labels_df = pd.read_parquet(args.labels)
    print(f"  总行数: {len(labels_df)}  正样本: {labels_df.label.sum()} "
          f"({labels_df.label.mean()*100:.2f}%)")

    codes = sorted(labels_df["code"].unique())
    if args.max_codes > 0:
        codes = codes[:args.max_codes]
        labels_df = labels_df[labels_df.code.isin(codes)].reset_index(drop=True)
        print(f"  调试抽样 {len(codes)} 只，labels 裁剪到 {len(labels_df)} 行")
    print(f"  涉及股票: {len(codes)}")

    # 按 code 分组索引加速
    labels_by_code = {c: g.reset_index(drop=True) for c, g in labels_df.groupby("code")}

    print(f"\n[特征计算] 对每只股票一次性算时序 + 对每个 label 切 16 日窗口")
    X_list = []
    y_list = []
    meta_code, meta_date = [], []
    meta_r5, meta_r10, meta_r20, meta_dd = [], [], [], []

    t0 = time.time()
    n_skip_win = 0
    n_skip_data = 0

    for i, code in enumerate(codes):
        ohlcv = load_ohlcv(de, code)
        if ohlcv is None:
            n_skip_data += len(labels_by_code.get(code, []))
            continue
        feat_df = compute_feature_timeseries(
            ohlcv["open"], ohlcv["high"], ohlcv["low"],
            ohlcv["close"], ohlcv["volume"],
            extended=args.extended)

        # 日期索引
        date_to_idx = {d: k for k, d in enumerate(ohlcv["dates"])}

        grp = labels_by_code.get(code)
        if grp is None:
            continue
        F = feat_df.values  # (n_dates, F)

        for _, row in grp.iterrows():
            d = row["date"]
            idx = date_to_idx.get(d)
            if idx is None:
                n_skip_data += 1; continue
            if idx < WIN_LEFT or idx + WIN_RIGHT >= len(ohlcv["dates"]):
                n_skip_win += 1; continue
            window = F[idx - WIN_LEFT : idx + WIN_RIGHT + 1, :]  # (16, F)
            if window.shape[0] != T:
                n_skip_win += 1; continue
            X_list.append(window.astype(np.float32))
            y_list.append(int(row["label"]))
            meta_code.append(code); meta_date.append(d)
            _r5  = row["r5_peak"]  if "r5_peak"  in row.index else row.get("r5_close", 0)
            _r10 = row["r10_peak"] if "r10_peak" in row.index else row.get("r10_close", 0)
            _r20 = row["r20_peak"] if "r20_peak" in row.index else row.get("r20_close", 0)
            meta_r5.append(_r5); meta_r10.append(_r10)
            meta_r20.append(_r20); meta_dd.append(row.get("max_dd", 0))

        if (i+1) % 200 == 0 or i == len(codes) - 1:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(codes)}] 样本 {len(X_list)}  "
                  f"跳过窗口不足 {n_skip_win}  跳过数据缺失 {n_skip_data}  "
                  f"elapsed {elapsed:.1f}s")

    X = np.stack(X_list, axis=0)  # (N, 16, F)
    y = np.array(y_list, dtype=np.int8)
    meta_code = np.array(meta_code); meta_date = np.array(meta_date)
    meta_r5   = np.array(meta_r5, dtype=np.float32)
    meta_r10  = np.array(meta_r10, dtype=np.float32)
    meta_r20  = np.array(meta_r20, dtype=np.float32)
    meta_dd   = np.array(meta_dd, dtype=np.float32)

    print(f"\n[结果] X shape = {X.shape}  y pos = {y.sum()} ({y.mean()*100:.2f}%)")
    print(f"  跳过窗口不足: {n_skip_win}  跳过数据缺失: {n_skip_data}")
    print(f"  NaN 比例: {np.isnan(X).mean()*100:.2f}%")

    feature_names = list(BASE_FEATURE_NAMES)
    if args.extended:
        feature_names += list(EXTRA_FEATURE_NAMES)

    out = BASE_DIR / args.out
    np.savez_compressed(out,
        X=X, y=y,
        code=meta_code, date=meta_date,
        r5=meta_r5, r10=meta_r10, r20=meta_r20, dd=meta_dd,
        feature_names=np.array(feature_names))
    print(f"→ {out}  大小 {out.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
