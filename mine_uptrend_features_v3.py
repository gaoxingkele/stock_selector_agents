#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3: 加基本面 + 结构特征

在 M1 1h 技术特征基础上扩展：
  - PE_TTM / 总市值（亿）/ 流通市值占比  ← daily_basic
  - 60-day max_dd（基于 1h 数据，~250 bar 回看）
  - 行业 label-encoded
  - 板块 enum: 主板/创业板/科创板/北交所
  - 上市天数（log）
  - n_funds_holding（基金持仓数，截止段起点前最近季报）

输出: features_train_v3.parquet / features_test_v3.parquet
"""
import os, sys, time
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from fundamentals_cache import get_basic_at_date

OUT = Path("output/uptrend_samples")
HOURLY_DIR = OUT / "hourly"
FEATURES_TRAIN_V1 = OUT / "features_train.parquet"
FEATURES_TEST_V1 = OUT / "features_test.parquet"
FEATURES_TRAIN_V3 = OUT / "features_train_v3.parquet"
FEATURES_TEST_V3 = OUT / "features_test_v3.parquet"


def _market_enum(market: str) -> int:
    m = (market or '').strip()
    return {'主板': 0, '创业板': 1, '科创板': 2, '北交所': 3}.get(m, -1)


def _latest_qend_before(date_str: str) -> str:
    dt = datetime.strptime(date_str, '%Y%m%d')
    from datetime import timedelta
    avail_dt = dt - timedelta(days=60)
    y, m = avail_dt.year, avail_dt.month
    if m >= 12:   return f"{y}0930"
    elif m >= 9:  return f"{y}0630"
    elif m >= 6:  return f"{y}0331"
    elif m >= 3:  return f"{y-1}1231"
    else:         return f"{y-1}0930"


def _symbol_strip_suffix(s):
    if isinstance(s, str) and '.' in s:
        return s.split('.')[0]
    return s


def main():
    t0 = time.time()
    # 1. 加载 v1 特征
    train_v1 = pd.read_parquet(FEATURES_TRAIN_V1)
    test_v1 = pd.read_parquet(FEATURES_TEST_V1)
    print(f"v1 train {len(train_v1)}  test {len(test_v1)}")

    feats = pd.concat([train_v1.assign(_split='train'),
                       test_v1.assign(_split='test')], ignore_index=True)
    print(f"merged {len(feats)} rows")

    # 2. 加 60-bar / 240-bar max_dd（基于 1h 数据）
    print("\n[2] computing max_dd from 1h history...")
    max_dd_60 = []
    max_dd_240 = []
    last_code = None
    last_df = None
    last_idx = None
    for i, r in feats.iterrows():
        if r['ts_code'] != last_code:
            fp = HOURLY_DIR / f"{r['ts_code'].replace('.', '_')}.parquet"
            try:
                last_df = pd.read_parquet(fp).sort_values('trade_time').reset_index(drop=True)
                last_idx = {t: j for j, t in enumerate(last_df['trade_time'].tolist())}
            except Exception:
                last_df = None
                last_idx = None
            last_code = r['ts_code']
        if last_df is None:
            max_dd_60.append(np.nan); max_dd_240.append(np.nan); continue
        j = last_idx.get(r['trade_time'])
        if j is None:
            max_dd_60.append(np.nan); max_dd_240.append(np.nan); continue
        for win, arr in [(60, max_dd_60), (240, max_dd_240)]:
            start = max(0, j - win)
            window_c = last_df.iloc[start:j+1]['close']
            if len(window_c) < 5:
                arr.append(np.nan); continue
            running_max = window_c.cummax()
            dd = (window_c - running_max) / running_max * 100
            arr.append(float(dd.min()))
        if (i + 1) % 100000 == 0:
            print(f"  [{i+1}/{len(feats)}] {(time.time()-t0):.0f}s")
    feats['max_dd_60b'] = max_dd_60
    feats['max_dd_240b'] = max_dd_240

    # 3. 加 PE / 市值 / 流通比 — daily_basic at bar.date
    print(f"\n[3] joining daily_basic (PE / MV)...")
    unique_dates = sorted(feats['date'].unique())
    print(f"  {len(unique_dates)} unique dates")
    date_to_basic = {}
    for i, d in enumerate(unique_dates, 1):
        df = get_basic_at_date(d)
        if df is None or df.empty:
            continue
        date_to_basic[d] = {r['ts_code']: (r.get('pe_ttm'), r.get('total_mv'), r.get('circ_mv'))
                            for _, r in df.iterrows()}
        if i % 100 == 0:
            print(f"  [{i}/{len(unique_dates)}] loaded")

    pe_arr = []; mv_arr = []; cmv_ratio_arr = []
    for _, r in feats.iterrows():
        b = date_to_basic.get(r['date'], {}).get(r['ts_code'])
        if b is None:
            pe_arr.append(np.nan); mv_arr.append(np.nan); cmv_ratio_arr.append(np.nan); continue
        pe, total_mv, circ_mv = b
        pe_arr.append(pe)
        mv_arr.append(total_mv)
        cmv_ratio_arr.append((circ_mv / total_mv) if (total_mv and circ_mv) else np.nan)
    feats['pe_ttm'] = pe_arr
    feats['total_mv_wan'] = mv_arr
    feats['circ_ratio'] = cmv_ratio_arr
    feats['mv_yi'] = feats['total_mv_wan'] / 10000.0
    feats['log_mv'] = np.log(feats['mv_yi'].clip(lower=0.01))

    # 4. 加行业 + 板块 + 上市天数
    print(f"\n[4] joining industry / market / list_date...")
    universe = pd.read_parquet(OUT / 'universe.parquet')[['ts_code', 'industry', 'market', 'list_date']]
    industry_codes = {ind: i for i, ind in enumerate(sorted(universe['industry'].dropna().unique()))}
    universe['industry_id'] = universe['industry'].map(industry_codes).fillna(-1).astype(int)
    universe['market_id'] = universe['market'].apply(_market_enum)
    # 上市天数（截至 bar 日期）
    universe['list_dt'] = pd.to_datetime(universe['list_date'], format='%Y%m%d', errors='coerce')
    feats['bar_dt'] = pd.to_datetime(feats['date'], format='%Y%m%d')

    feats = feats.merge(universe[['ts_code', 'industry_id', 'market_id', 'list_dt']],
                        on='ts_code', how='left')
    feats['list_days'] = (feats['bar_dt'] - feats['list_dt']).dt.days.fillna(-1)
    feats['log_list_days'] = np.log1p(feats['list_days'].clip(lower=0))
    feats = feats.drop(columns=['list_dt', 'bar_dt'])

    # 5. 加 n_funds_holding（持仓数）
    print(f"\n[5] joining n_funds_holding from samples_with_ctx...")
    samples = pd.read_parquet(OUT / 'samples_with_ctx.parquet')
    # 但这是基于 entry_date 算的，我们对所有 upturn bar 算的不一样
    # 简化：用上一个完整季报的 fund_portfolio cache 对每个 bar.date 算
    qends = sorted({_latest_qend_before(d) for d in unique_dates})
    fund_by_qend = {}
    for qe in qends:
        fp = OUT / f"fund_portfolio_{qe}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        df_uniq = df[['ts_code', 'symbol']].drop_duplicates()
        df_uniq['ts_code_norm'] = df_uniq['symbol'].apply(
            lambda s: s if isinstance(s, str) and '.' in s else None)
        df_uniq = df_uniq.dropna(subset=['ts_code_norm'])
        grp = df_uniq.groupby('ts_code_norm').agg(n_funds=('ts_code', 'nunique'))
        fund_by_qend[qe] = grp['n_funds'].to_dict()
    print(f"  fund quarters loaded: {list(fund_by_qend.keys())}")

    n_funds_arr = []
    for _, r in feats.iterrows():
        qe = _latest_qend_before(r['date'])
        n = fund_by_qend.get(qe, {}).get(r['ts_code'], 0)
        n_funds_arr.append(n)
    feats['n_funds_holding'] = n_funds_arr
    feats['log_n_funds'] = np.log1p(feats['n_funds_holding'])

    # 6. 切分并保存
    train = feats[feats['_split'] == 'train'].drop(columns=['_split'])
    test = feats[feats['_split'] == 'test'].drop(columns=['_split'])
    print(f"\ntrain {len(train)}  test {len(test)}")
    print(f"train pos_rate {train.label.mean()*100:.2f}%, test pos_rate {test.label.mean()*100:.2f}%")

    train.to_parquet(FEATURES_TRAIN_V3, index=False)
    test.to_parquet(FEATURES_TEST_V3, index=False)
    print(f"saved → {FEATURES_TRAIN_V3}\n        {FEATURES_TEST_V3}")
    print(f"total elapsed: {(time.time()-t0)/60:.1f}min")


if __name__ == '__main__':
    main()
