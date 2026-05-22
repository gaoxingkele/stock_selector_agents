#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M1: 1h MA5 上拐形态 — 特征提取 + 训练集构建

逻辑：
  1. 加载 samples_with_ctx.parquet 拿到正样本 (ts_code, entry_time)
  2. 遍历每只股票 1h 数据，找所有 MA5 上拐 bar
  3. 排除 cluster_day (Top 5 政策日) 的 bar — 仅训 non-cluster
  4. 正样本：距离任一 non-cluster 样本 entry_time ±2 bar
  5. 负样本：其余 MA5 上拐 bar（"形似但失败"难例）
  6. 提取 1h 技术特征（27 个）
  7. walk-forward 切分：
       train = 2024-05-19 ~ 2025-12-31
       test  = 2026-01-01 ~ 2026-05-19

输出：
  output/uptrend_samples/features_train.parquet
  output/uptrend_samples/features_test.parquet
"""
import os, sys
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

OUT = Path("output/uptrend_samples")
HOURLY_DIR = OUT / "hourly"

SAMPLES_PATH = OUT / "samples_with_ctx.parquet"
FEATURES_TRAIN = OUT / "features_train.parquet"
FEATURES_TEST = OUT / "features_test.parquet"

# walk-forward 切分
TRAIN_END = pd.Timestamp("2026-01-01")  # 严格 <
TEST_START = pd.Timestamp("2026-01-01")

# 负样本筛选：MA5 上拐但段长 <7 或涨幅 <15% 或 entry dd<-3%
MIN_BARS = 7
MIN_GAIN_PCT = 15.0
MAX_DD_PCT = -3.0
MA_WINDOW = 5
LABEL_TOL = 2   # ±2 bar 容差


# ═══════════════════════════════════════════════════════════════════
# 1. 技术指标计算
# ═══════════════════════════════════════════════════════════════════
def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """对一只股票的全部 1h 数据预算所有技术特征。"""
    df = df.copy().sort_values('trade_time').reset_index(drop=True)
    if len(df) < 65:  # 至少要 60+ bar 历史
        return df

    c = df['close']
    h = df['high']
    l = df['low']
    v = df['vol']

    # MA
    for n in (5, 10, 20, 60):
        df[f'ma{n}'] = c.rolling(n).mean()

    # MA 斜率（pct change over N bars）
    df['ma5_slope_5'] = df['ma5'].pct_change(5) * 100
    df['ma20_slope_10'] = df['ma20'].pct_change(10) * 100

    # 距离 MA
    df['dist_ma20'] = (c - df['ma20']) / df['ma20'] * 100
    df['dist_ma60'] = (c - df['ma60']) / df['ma60'] * 100

    # 历史涨幅
    for n in (1, 3, 5, 10, 20):
        df[f'ret_{n}b'] = c.pct_change(n) * 100

    # close 在过去 N bar 高低区间的位置 (0~1)
    for n in (10, 20):
        hi = c.rolling(n).max()
        lo = c.rolling(n).min()
        df[f'pos_{n}b'] = (c - lo) / (hi - lo + 1e-9)

    # RSI(14)
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss.replace(0, 1e-9)
    df['rsi14'] = 100 - 100 / (1 + rs)

    # ATR(14) + ATR%
    prev_c = c.shift()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr14'] / c * 100

    # MACD (12,26,9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df['macd_dif'] = ema12 - ema26
    df['macd_dea'] = df['macd_dif'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = (df['macd_dif'] - df['macd_dea']) * 2

    # KDJ (9, 3, 3)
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

    # MA5 上拐标记 (用于筛 bar)
    df['ma5_upturn'] = ((df['ma5'] > df['ma5'].shift(1)) &
                       (df['ma5'].shift(1) <= df['ma5'].shift(2)))

    return df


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


# ═══════════════════════════════════════════════════════════════════
# 2. 主流程
# ═══════════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    samples = pd.read_parquet(SAMPLES_PATH)
    print(f"loaded {len(samples)} samples")

    # 只用 non-cluster 正样本做监督
    pos = samples[~samples.is_cluster_day].copy()
    print(f"non-cluster positives: {len(pos)}")

    # 整理 cluster 日期黑名单 (排除其作为负样本)
    cluster_dates = set(samples.loc[samples.is_cluster_day, 'entry_date'].unique())
    print(f"cluster dates (excluded): {len(cluster_dates)} dates")

    # 整理每只股票的 entry_time 正样本时间戳（+/- LABEL_TOL bar 内算正）
    pos_by_stock = {}
    for ts_code, grp in pos.groupby('ts_code'):
        pos_by_stock[ts_code] = pd.to_datetime(grp['entry_time']).tolist()

    rows = []
    universe = pd.read_parquet(OUT / 'universe.parquet')
    codes = universe['ts_code'].tolist()
    n_pos = n_neg = 0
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

        df = compute_features(df)
        upturn = df[df['ma5_upturn']].copy()
        if len(upturn) == 0:
            continue

        # 上拐 bar 的日期排除 cluster 日
        upturn['_date'] = pd.to_datetime(upturn['trade_time']).dt.strftime('%Y%m%d')
        upturn = upturn[~upturn['_date'].isin(cluster_dates)]

        # 标签：距离正样本 entry_time ±LABEL_TOL bar
        # 用 bar idx 算距离（同一股票内 idx 连续）
        bar_ts_to_idx = {t: i for i, t in enumerate(df['trade_time'].tolist())}
        pos_idx_set = set()
        for et in pos_by_stock.get(ts_code, []):
            et_str = et if isinstance(et, str) else et.strftime('%Y-%m-%d %H:%M:%S')
            if et_str in bar_ts_to_idx:
                p = bar_ts_to_idx[et_str]
                for d in range(-LABEL_TOL, LABEL_TOL + 1):
                    pos_idx_set.add(p + d)

        for _, r in upturn.iterrows():
            cur_idx = bar_ts_to_idx.get(r['trade_time'])
            if cur_idx is None or cur_idx < 60:
                continue  # 历史不足
            label = 1 if cur_idx in pos_idx_set else 0

            # 提取特征 + 关键字段
            feat = {c: r[c] for c in FEATURE_COLS}
            # NaN/inf 检查
            if any(pd.isna(v) or np.isinf(v) for v in feat.values()):
                continue
            feat.update({
                'ts_code': ts_code,
                'trade_time': r['trade_time'],
                'date': r['_date'],
                'label': label,
            })
            rows.append(feat)
            if label == 1:
                n_pos += 1
            else:
                n_neg += 1

        if i % 500 == 0:
            elapsed = time.time() - t0
            print(f"  [{i}/{len(codes)}] pos={n_pos} neg={n_neg} no_data={n_no_data}  {elapsed:.0f}s")

    print(f"\n[final] pos={n_pos} neg={n_neg}  pos_rate={n_pos/(n_pos+n_neg)*100:.2f}%")
    feats = pd.DataFrame(rows)
    feats['ts_dt'] = pd.to_datetime(feats['trade_time'])

    # 切分
    train = feats[feats['ts_dt'] < TRAIN_END].drop(columns=['ts_dt'])
    test = feats[feats['ts_dt'] >= TEST_START].drop(columns=['ts_dt'])
    print(f"train: {len(train)} (pos={train.label.sum()}, pos_rate={train.label.mean()*100:.2f}%)")
    print(f"test : {len(test)} (pos={test.label.sum()}, pos_rate={test.label.mean()*100:.2f}%)")

    train.to_parquet(FEATURES_TRAIN, index=False)
    test.to_parquet(FEATURES_TEST, index=False)
    print(f"saved → {FEATURES_TRAIN}\n        {FEATURES_TEST}")
    print(f"total elapsed: {(time.time()-t0)/60:.1f}min")


if __name__ == '__main__':
    main()
