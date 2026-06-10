#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
#5 全市场(选股前)v10 因子面板：解锁 P1b 动态调权的正确验证。

P1b 在选中股面板上无收益(因子残余排序力≈0, [[dynamic_weight_no_benefit]])。正确验证需
【全市场选股前】面板——因子在全截面才有排序力。本脚本对流动性 universe × 近端窗口
逐股逐日算 v10 的 4 个可从价量导出分量 + 前向 T+5 收益，存面板供动态调权 A/B 复测。

分量(同 v10 口径变换)：tail_n / wvma_s / dv_n / dd_n (qsv6 0.10 兜底略去)。
输出 output/v10_factor_panel_fullmkt.parquet [date,code,tail_n,wvma_s,dv_n,dd_n,ret5]
"""
import os, sys
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import time
from pathlib import Path
import numpy as np
import pandas as pd
from config import load_config
from data_engine import DataEngine
from factor_lib import calc_l2_factors, _norm_l2, compose_wvma_score_v8, _wvma, WVMA_WIN
import gap_fill_tushare

BASE = Path(__file__).parent
WIN_DAYS = 150          # 回看交易日数(信号日窗口)
MIN_BARS = 80
MAX_CODES = 5600        # 全市场 universe (CPU 也能跑, 大不了慢一点)
OUT = BASE / "output" / "v10_factor_panel_fullmkt.parquet"


def liquid_universe(de, cap):
    """用 gap 缓存(全市场)取有近端成交的代码，按近20日成交额排序取 Top cap。"""
    gap = pd.read_parquet(BASE / "output" / "tushare_gap_daily.parquet")
    recent = gap[gap.date >= gap.date.max() - pd.Timedelta(days=30)]
    amt = recent.groupby("code")["amount"].mean().sort_values(ascending=False)
    codes = [c for c in amt.index if not str(c).startswith(("8","4","92"))]  # 去北交所
    return codes[:cap]


def main():
    cfg = load_config()
    de = DataEngine(cfg); gap_fill_tushare.patch_engine(de, verbose=False)
    codes = liquid_universe(de, MAX_CODES)
    print(f"[1/3] universe {len(codes)} 只 (流动性 Top{MAX_CODES})")

    # 交易日轴(用 600000)
    ref = de._tdx.daily(symbol="600000")
    all_dates = pd.to_datetime(ref.index).strftime("%Y%m%d").values
    # 信号日窗口：留 5 日前向，end = 倒数第6
    sig_dates = all_dates[-(WIN_DAYS+6):-6]
    print(f"[2/3] 信号日窗口 {sig_dates[0]}..{sig_dates[-1]} ({len(sig_dates)} 日)")

    rows = []
    t0 = time.time()
    for i, code in enumerate(codes):
        try:
            d = de._tdx.daily(symbol=code)
            if d is None or len(d) < MIN_BARS: continue
            ds = pd.to_datetime(d.index).strftime("%Y%m%d").values
            cl = d["close"].astype(float).values
            vol = d["volume"].astype(float).values
        except Exception:
            continue
        dpos = {x: j for j, x in enumerate(ds)}
        for sd in sig_dates:
            j = dpos.get(sd)
            if j is None or j < 60 or j+5 >= len(cl): continue
            f = calc_l2_factors(cl[:j+1])
            tl = f.get("tail_left_5pct_60d"); md = f.get("max_dd_60d"); dvv = f.get("downside_vol_20d")
            if tl is None or not np.isfinite(tl): continue
            tn, ddn, dvn = _norm_l2(tl, md, dvv)
            wv = _wvma(cl[:j+1], vol[:j+1], WVMA_WIN)
            ws = compose_wvma_score_v8(wv) if np.isfinite(wv) else np.nan
            entry = cl[j]
            ret5 = (cl[j+5] - entry) / entry * 100 if entry > 0 else np.nan
            rows.append({"date": sd, "code": code, "tail_n": tn, "wvma_s": ws,
                         "dv_n": dvn, "dd_n": ddn, "ret5": ret5})
        if (i+1) % 200 == 0:
            print(f"  [{i+1}/{len(codes)}] 累计 {len(rows)} 行 {time.time()-t0:.0f}s")

    df = pd.DataFrame(rows).dropna()
    df.to_parquet(OUT, index=False)
    print(f"[3/3] 面板 {df.shape}, {df.date.nunique()} 日, {df.code.nunique()} 股 → {OUT}")
    print(f"  耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
