#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M1 (breakout): 突破型 持续上涨 — 样本识别 + 特征提取

突破定义 (entry):
  close[t] > max(close[t-20:t])    # 突破 20 bar 收盘高点
  AND vol[t] > mean(vol[t-5:t]) × 1.5    # 量能放大 1.5x

正样本 (与 M2 一致):
  从 entry 开始 MA5 不连续 3 根向下 + 段长 ≥ 7 + 涨幅 ≥ 15% + entry 回撤 ≥ -3%

负样本: 突破 bar 但不满足正样本条件（"假突破"）

cluster_day: breakout 自己的 Top 5 入场日（政策日剔除）

输出:
  output/breakout_samples/samples.parquet
  output/breakout_samples/features_train.parquet
  output/breakout_samples/features_test.parquet
"""
import os, sys, time
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

UPTREND_OUT = Path("output/uptrend_samples")  # 复用 1h 缓存 + universe
HOURLY_DIR = UPTREND_OUT / "hourly"

OUT = Path("output/breakout_samples")
OUT.mkdir(parents=True, exist_ok=True)
SAMPLES_PATH = OUT / "samples.parquet"
FEATURES_TRAIN = OUT / "features_train.parquet"
FEATURES_TEST = OUT / "features_test.parquet"

# 切分（与 M2 一致）
TRAIN_END = pd.Timestamp("2026-01-01")

# 突破参数
BREAKOUT_LOOKBACK = 20    # 突破近 20 bar close 高点
VOL_LOOKBACK = 5
VOL_RATIO = 1.5

# 正样本判定（与 M2 一致）
MIN_BARS = 7
MIN_GAIN_PCT = 15.0
MAX_DD_PCT = -3.0
MAX_CONSEC_MA_DOWN = 3
MA_WINDOW = 5


# 特征列（与 M2 一致）
FEATURE_COLS = [
    'ma5_slope_5', 'ma20_slope_10',
    'dist_ma20', 'dist_ma60',
    'ret_1b', 'ret_3b', 'ret_5b', 'ret_10b', 'ret_20b',
    'pos_10b', 'pos_20b',
    'rsi14', 'atr_pct',
    'macd_dif', 'macd_dea', 'macd_hist',
    'kdj_k', 'kdj_d', 'kdj_j',
    'vol_ratio_5', 'vol_ratio_20', 'vol_z20',
]


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """对一只股票预算所有指标 + breakout 标记。"""
    df = df.copy().sort_values('trade_time').reset_index(drop=True)
    c = df['close']; h = df['high']; l = df['low']; v = df['vol']

    # 突破识别：close > 过去 20 bar 收盘最高 + 量能放大
    rolling_high_20 = c.shift(1).rolling(BREAKOUT_LOOKBACK).max()
    vol_avg_5 = v.shift(1).rolling(VOL_LOOKBACK).mean()
    df['is_breakout'] = (c > rolling_high_20) & (v > vol_avg_5 * VOL_RATIO)

    # MA
    for n in (5, 10, 20, 60):
        df[f'ma{n}'] = c.rolling(n).mean()
    df['ma5_slope_5'] = df['ma5'].pct_change(5) * 100
    df['ma20_slope_10'] = df['ma20'].pct_change(10) * 100
    df['dist_ma20'] = (c - df['ma20']) / df['ma20'] * 100
    df['dist_ma60'] = (c - df['ma60']) / df['ma60'] * 100

    for n in (1, 3, 5, 10, 20):
        df[f'ret_{n}b'] = c.pct_change(n) * 100

    for n in (10, 20):
        hi = c.rolling(n).max()
        lo = c.rolling(n).min()
        df[f'pos_{n}b'] = (c - lo) / (hi - lo + 1e-9)

    # RSI
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss.replace(0, 1e-9)
    df['rsi14'] = 100 - 100 / (1 + rs)

    # ATR
    prev_c = c.shift()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr14'] / c * 100

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df['macd_dif'] = ema12 - ema26
    df['macd_dea'] = df['macd_dif'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = (df['macd_dif'] - df['macd_dea']) * 2

    # KDJ
    low9 = l.rolling(9).min()
    high9 = h.rolling(9).max()
    rsv = (c - low9) / (high9 - low9 + 1e-9) * 100
    df['kdj_k'] = rsv.ewm(alpha=1/3, adjust=False).mean()
    df['kdj_d'] = df['kdj_k'].ewm(alpha=1/3, adjust=False).mean()
    df['kdj_j'] = 3 * df['kdj_k'] - 2 * df['kdj_d']

    # 量能
    df['vol_ma20'] = v.rolling(20).mean()
    df['vol_ratio_5'] = v / (v.rolling(5).mean() + 1e-9)
    df['vol_ratio_20'] = v / (df['vol_ma20'] + 1e-9)
    df['vol_z20'] = (v - df['vol_ma20']) / (v.rolling(20).std() + 1e-9)

    # MA5 上拐（用于段终止判断）
    df['ma5_upturn'] = ((df['ma5'] > df['ma5'].shift(1)) &
                       (df['ma5'].shift(1) <= df['ma5'].shift(2)))

    return df


def detect_breakout_outcome(df: pd.DataFrame, entry_idx: int) -> dict:
    """
    在突破 bar 之后判断段是否合格正样本。
    返回 {label, bars, gain_pct, end_idx, end_close, failed_by_dd, max_intra_dd}
    """
    n = len(df)
    if entry_idx >= n - 1:
        return None
    entry_close = df.loc[entry_idx, 'close']
    j = entry_idx
    consec_down = 0
    end_idx = None
    failed_by_dd = False

    while j < n - 1:
        j += 1
        cur_close = df.loc[j, 'close']
        cur_ma = df.loc[j, 'ma5']
        prev_ma = df.loc[j-1, 'ma5']

        # 买点回撤
        dd_pct = (cur_close - entry_close) / entry_close * 100
        if dd_pct < MAX_DD_PCT:
            failed_by_dd = True
            break

        # MA5 走势
        if pd.isna(cur_ma) or pd.isna(prev_ma):
            continue
        if cur_ma < prev_ma:
            consec_down += 1
        else:
            consec_down = 0
        if consec_down >= MAX_CONSEC_MA_DOWN:
            end_idx = j - consec_down
            break

    if failed_by_dd:
        return {'label': 0, 'failed_reason': 'dd', 'bars': 0, 'gain_pct': 0, 'end_idx': j, 'end_close': df.loc[j, 'close']}

    if end_idx is None:
        end_idx = n - 1  # 数据末尾

    seg_len = end_idx - entry_idx + 1
    end_close = df.loc[end_idx, 'close']
    gain_pct = (end_close - entry_close) / entry_close * 100

    if seg_len >= MIN_BARS and gain_pct >= MIN_GAIN_PCT:
        return {'label': 1, 'bars': seg_len, 'gain_pct': round(gain_pct, 2),
                'end_idx': end_idx, 'end_close': end_close, 'failed_reason': None}
    else:
        return {'label': 0, 'failed_reason': 'len_or_gain',
                'bars': seg_len, 'gain_pct': round(gain_pct, 2),
                'end_idx': end_idx, 'end_close': end_close}


def main():
    t0 = time.time()
    universe = pd.read_parquet(UPTREND_OUT / 'universe.parquet')
    codes = universe['ts_code'].tolist()
    print(f"universe: {len(codes)} non-ST 股")

    # 第一遍：找所有 breakout bar + label
    all_samples = []  # 含正/负样本
    n_no_data = 0
    for i, ts_code in enumerate(codes, 1):
        fp = HOURLY_DIR / f"{ts_code.replace('.', '_')}.parquet"
        if not fp.exists():
            n_no_data += 1
            continue
        try:
            df = pd.read_parquet(fp)
        except Exception:
            continue
        if df.empty or len(df) < 65:
            continue

        df = compute_indicators(df)
        breakouts = df[df['is_breakout']].index.tolist()
        if not breakouts:
            continue
        # 至少 65 bar 历史
        breakouts = [idx for idx in breakouts if idx >= 65]
        for b_idx in breakouts:
            outcome = detect_breakout_outcome(df, b_idx)
            if outcome is None:
                continue
            row = df.iloc[b_idx]
            # 特征值
            feat = {c: row[c] for c in FEATURE_COLS}
            if any(pd.isna(v) or np.isinf(v) for v in feat.values()):
                continue
            feat.update({
                'ts_code': ts_code,
                'trade_time': row['trade_time'],
                'date': pd.to_datetime(row['trade_time']).strftime('%Y%m%d'),
                'entry_close': float(row['close']),
                'label': outcome['label'],
                'gain_pct': outcome['gain_pct'],
                'bars': outcome['bars'],
            })
            all_samples.append(feat)

        if i % 500 == 0 or i == len(codes):
            elapsed = time.time() - t0
            n_pos = sum(1 for s in all_samples if s['label'] == 1)
            print(f"  [{i}/{len(codes)}] samples={len(all_samples)} pos={n_pos}  {elapsed:.0f}s")

    print(f"\n[done] total samples={len(all_samples)}  no_data={n_no_data}")
    df_all = pd.DataFrame(all_samples)
    n_pos = (df_all.label == 1).sum()
    n_neg = (df_all.label == 0).sum()
    print(f"positive: {n_pos} ({n_pos/len(df_all)*100:.2f}%)")
    print(f"negative: {n_neg} ({n_neg/len(df_all)*100:.2f}%)")

    # cluster_day: Top 5 入场日（仅正样本中统计）
    if n_pos > 0:
        pos_dates = df_all.loc[df_all.label == 1, 'date'].value_counts()
        cluster_dates = set(pos_dates.head(5).index)
        print(f"\ncluster dates (top 5 positive): {sorted(cluster_dates)}")
        print(f"  共占正样本 {pos_dates.head(5).sum()}/{n_pos} ({pos_dates.head(5).sum()/n_pos*100:.1f}%)")
        df_all['is_cluster_day'] = df_all.date.isin(cluster_dates)
    else:
        df_all['is_cluster_day'] = False
        cluster_dates = set()

    # 保存全样本（带 label/cluster 信息）作 reference
    df_all.to_parquet(SAMPLES_PATH, index=False)
    print(f"全样本 → {SAMPLES_PATH}")

    # 排除 cluster_day 样本（仅训 non-cluster）
    df_train_pool = df_all[~df_all.is_cluster_day].copy()
    print(f"\n排除 cluster 后样本: {len(df_train_pool)} (pos={df_train_pool.label.sum()})")

    # walk-forward 切分
    df_train_pool['ts_dt'] = pd.to_datetime(df_train_pool['trade_time'])
    train = df_train_pool[df_train_pool['ts_dt'] < TRAIN_END].drop(columns=['ts_dt'])
    test = df_train_pool[df_train_pool['ts_dt'] >= TRAIN_END].drop(columns=['ts_dt'])
    print(f"train {len(train)} (pos_rate {train.label.mean()*100:.2f}%)")
    print(f"test  {len(test)} (pos_rate {test.label.mean()*100:.2f}%)")

    train.to_parquet(FEATURES_TRAIN, index=False)
    test.to_parquet(FEATURES_TEST, index=False)
    print(f"saved → {FEATURES_TRAIN}\n        {FEATURES_TEST}")
    print(f"total elapsed: {(time.time()-t0)/60:.1f}min")


if __name__ == '__main__':
    main()
