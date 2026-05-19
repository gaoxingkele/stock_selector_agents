#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增量补丁：只补 samples_with_ctx.parquet 的 n_funds_holding 列。
依赖 mine_uptrend_samples.py 已实现的 _load_fund_holdings / _latest_qend_before。
"""
import os, sys
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
import pandas as pd
from mine_uptrend_samples import (
    SAMPLES_CTX_PATH, _load_fund_holdings, _latest_qend_before
)

df = pd.read_parquet(SAMPLES_CTX_PATH)
print(f"loaded {len(df)} samples")

fund_count = _load_fund_holdings(df)
print(f"fund_count covers {len(fund_count)} stocks across quarters")

def lookup(row):
    qe = _latest_qend_before(row['entry_date'])
    return fund_count.get(row['ts_code'], {}).get(qe, {}).get('n_funds', 0)

df['n_funds_holding'] = df.apply(lookup, axis=1)
print(f"n_funds > 0: {(df['n_funds_holding'] > 0).sum()} / {len(df)}")
print(f"median n_funds (when >0): {df.loc[df['n_funds_holding']>0, 'n_funds_holding'].median()}")
df.to_parquet(SAMPLES_CTX_PATH, index=False)
print(f"saved → {SAMPLES_CTX_PATH}")
