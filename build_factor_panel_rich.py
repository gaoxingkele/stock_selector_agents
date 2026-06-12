#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
①扩因子面板：富特征版(40因子)供 FactorGCL，全市场。

复用 build_feature_matrix.compute_feature_timeseries 的 36 个 qlib/talib 特征
(kmid/ma/ret/pct_in/atr/vol/rsi/kdj/cci/willr/adx/bwl...) + v10 的 4 个 L2 分量
(tail_n/wvma_s/dv_n/dd_n) = 40 特征 + 前向 ret5。全市场 ~5000 股 × 近端窗口。
输出 output/factor_panel_rich.parquet
"""
import os, sys, time
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
import numpy as np
import pandas as pd
from config import load_config
from data_engine import DataEngine
from build_feature_matrix import compute_feature_timeseries, BASE_FEATURE_NAMES
from factor_lib import calc_l2_factors, _norm_l2, compose_wvma_score_v8, _wvma, WVMA_WIN
import gap_fill_tushare

BASE = Path(__file__).parent
WIN_DAYS = 150; MIN_BARS = 130; MAX_CODES = 5600
OUT = BASE / "output" / "factor_panel_rich.parquet"
L2 = ["tail_n","wvma_s","dv_n","dd_n"]


def liquid_universe(cap):
    gap = pd.read_parquet(BASE/"output"/"tushare_gap_daily.parquet")
    recent = gap[gap.date >= gap.date.max()-pd.Timedelta(days=30)]
    amt = recent.groupby("code")["amount"].mean().sort_values(ascending=False)
    codes = [c for c in amt.index if not str(c).startswith(("8","4","92"))]
    # 排除退市/ST/非在市(否则训练学到崩盘股死猫跳→推荐陷阱)
    try:
        import tushare as ts
        ts.set_token(load_config().tushare_token)
        b = ts.pro_api().stock_basic(list_status="L", fields="ts_code,name")
        tradable = {r.ts_code.split('.')[0] for r in b.itertuples()
                    if not any(t in str(r.name) for t in ("ST", "退", "*"))}
        codes = [c for c in codes if c in tradable]
    except Exception:
        pass
    return codes[:cap]


def main():
    de = DataEngine(load_config()); gap_fill_tushare.patch_engine(de, verbose=False)
    codes = liquid_universe(MAX_CODES)
    ref = de._tdx.daily(symbol="600000")
    alld = pd.to_datetime(ref.index).strftime("%Y%m%d").values
    sig = alld[-(WIN_DAYS+6):-6]
    print(f"universe {len(codes)} | 信号日 {sig[0]}..{sig[-1]} ({len(sig)})")
    sigset = set(sig)
    rows=[]; t0=time.time()
    for i,code in enumerate(codes):
        try:
            d=de._tdx.daily(symbol=code)
            if d is None or len(d)<MIN_BARS: continue
            ds=pd.to_datetime(d.index).strftime("%Y%m%d").values
            o,h,l,c,v=(d[x].astype(float).values for x in ["open","high","low","close","volume"])
        except Exception: continue
        try:
            feat=compute_feature_timeseries(o,h,l,c,v)   # 36 特征, 与 ds 对齐
        except Exception: continue
        fv=feat[BASE_FEATURE_NAMES].values
        for j,sd in enumerate(ds):
            if sd not in sigset or j<120 or j+5>=len(c): continue
            f2=calc_l2_factors(c[:j+1])
            tl=f2.get("tail_left_5pct_60d")
            if tl is None or not np.isfinite(tl): continue
            tn,ddn,dvn=_norm_l2(tl,f2.get("max_dd_60d"),f2.get("downside_vol_20d"))
            wv=_wvma(c[:j+1],v[:j+1],WVMA_WIN)
            row={bn:fv[j,k] for k,bn in enumerate(BASE_FEATURE_NAMES)}
            row.update({"date":sd,"code":code,"tail_n":tn,"dd_n":ddn,"dv_n":dvn,
                        "wvma_s":compose_wvma_score_v8(wv) if np.isfinite(wv) else np.nan,
                        "ret5":(c[j+5]-c[j])/c[j]*100 if c[j]>0 else np.nan})
            rows.append(row)
        if (i+1)%500==0: print(f"  [{i+1}/{len(codes)}] {len(rows)}行 {time.time()-t0:.0f}s")
    df=pd.DataFrame(rows).dropna(subset=["ret5"])
    feat_cols=BASE_FEATURE_NAMES+L2
    df=df.dropna(subset=feat_cols)
    df.to_parquet(OUT,index=False)
    print(f"富面板 {df.shape}, {df.date.nunique()}日, {df.code.nunique()}股, {len(feat_cols)}因子 → {OUT}")
    print(f"耗时 {time.time()-t0:.0f}s")


if __name__=="__main__":
    main()
