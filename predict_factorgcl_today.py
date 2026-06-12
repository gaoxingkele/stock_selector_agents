#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FactorGCL L1 选股器 — 日度实盘预测入口。

给定 as-of 日(默认最新交易日), 构建全市场 40 因子特征 → 加载 factorgcl_model.pt 打分
→ 输出当日 FactorGCL Top picks。落 output/factorgcl_scores_<date>.parquet(供 forward_eval 跟踪)
+ output/factorgcl_picks_<date>.md。

用法: python predict_factorgcl_today.py [--date 20260611] [--toppct 0.05]
依赖: gap 数据已刷新到 as-of(gap_fill_tushare); 模型 factorgcl_model.pt(train_factorgcl.py)。
"""
import os, sys, time, argparse
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass
from pathlib import Path
import numpy as np, pandas as pd
from config import load_config
from data_engine import DataEngine
from build_feature_matrix import compute_feature_timeseries, BASE_FEATURE_NAMES
from factor_lib import calc_l2_factors, _norm_l2, compose_wvma_score_v8, _wvma, WVMA_WIN
import gap_fill_tushare, factorgcl_infer as fi

BASE = Path(__file__).parent
MIN_BARS = 130


def tradable_codes():
    """tushare 在市(L) 且名称无 ST/退/* 的代码集; 失败返回 None(不过滤)。"""
    try:
        import tushare as ts
        ts.set_token(load_config().tushare_token)
        b = ts.pro_api().stock_basic(list_status="L", fields="ts_code,name")
        return {r.ts_code.split('.')[0] for r in b.itertuples()
                if not any(t in str(r.name) for t in ("ST", "退", "*"))}
    except Exception:
        return None


def liquid_universe(cap=5600):
    gap = pd.read_parquet(BASE/"output"/"tushare_gap_daily.parquet")
    recent = gap[gap.date >= gap.date.max()-pd.Timedelta(days=30)]
    amt = recent.groupby("code")["amount"].mean().sort_values(ascending=False)
    codes = [c for c in amt.index if not str(c).startswith(("8","4","92"))]
    tradable = tradable_codes()
    if tradable is not None:
        n0 = len(codes); codes = [c for c in codes if c in tradable]
        print(f"  [universe] 排除退市/ST/非在市: {n0} → {len(codes)}")
    return codes[:cap]


def name_map():
    try:
        import tushare as ts
        ts.set_token(load_config().tushare_token)
        d = ts.pro_api().stock_basic(fields="ts_code,name,industry")
        return {r.ts_code.split(".")[0]: (r.name, r.industry) for r in d.itertuples()}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="", help="as-of 日 YYYYMMDD, 默认最新")
    ap.add_argument("--toppct", type=float, default=0.05)
    args = ap.parse_args()
    t0 = time.time()

    de = DataEngine(load_config()); gap_fill_tushare.patch_engine(de, verbose=False)
    ref = de._tdx.daily(symbol="600000")
    alld = pd.to_datetime(ref.index).strftime("%Y%m%d").values
    asof = args.date or alld[-1]
    print(f"[预测] as-of = {asof}")
    if asof not in set(alld):
        print(f"  ⚠️ {asof} 非交易日/无数据, 可选最近: {alld[-3:]}"); return

    bundle = fi.load_bundle(BASE/"output"/"factorgcl_model.pt")
    FC = bundle["feat_cols"]
    codes = liquid_universe()
    print(f"[特征] universe {len(codes)} 只, 构建 as-of 特征...")
    rows, rcodes = [], []
    for i, code in enumerate(codes):
        try:
            d = de._tdx.daily(symbol=code)
            if d is None or len(d) < MIN_BARS: continue
            ds = pd.to_datetime(d.index).strftime("%Y%m%d").values
            pos = np.where(ds == asof)[0]
            if len(pos) == 0: continue
            j = int(pos[0])
            if j < 120: continue
            o,h,l,c,v = (d[x].astype(float).values for x in ["open","high","low","close","volume"])
            feat = compute_feature_timeseries(o,h,l,c,v)
            f2 = calc_l2_factors(c[:j+1]); tl=f2.get("tail_left_5pct_60d")
            if tl is None or not np.isfinite(tl): continue
            tn,ddn,dvn = _norm_l2(tl,f2.get("max_dd_60d"),f2.get("downside_vol_20d"))
            wv = _wvma(c[:j+1],v[:j+1],WVMA_WIN)
            row = {bn: feat[bn].values[j] for bn in BASE_FEATURE_NAMES}
            row.update({"tail_n":tn,"dd_n":ddn,"dv_n":dvn,
                        "wvma_s":compose_wvma_score_v8(wv) if np.isfinite(wv) else np.nan})
            if any(not np.isfinite(row.get(k, np.nan)) for k in FC): continue
            rows.append(row); rcodes.append(code)
        except Exception: continue
        if (i+1) % 800 == 0: print(f"  [{i+1}/{len(codes)}] 有效 {len(rows)}")
    feat_df = pd.DataFrame(rows)
    dates = np.array([asof]*len(rcodes)); cds = np.array(rcodes)
    print(f"[打分] {len(feat_df)} 只有效, FactorGCL 推理...")
    sc = fi.score(bundle, feat_df, dates, cds)
    out = pd.DataFrame({"date":asof,"code":cds,"factorgcl_score":sc}).sort_values("factorgcl_score",ascending=False).reset_index(drop=True)
    fp = BASE/"output"/f"factorgcl_scores_{asof}.parquet"; out.to_parquet(fp,index=False)

    nm = name_map()
    n_top = max(1,int(len(out)*args.toppct))
    top = out.head(n_top)
    lines = [f"# FactorGCL L1 选股 — {asof}", "",
             f"- universe {len(out)} 只, Top {args.toppct:.0%} = {n_top} 只", "",
             "## Top 20 picks", "", "| 排名 | 代码 | 名称 | 行业 | 分数 |", "|---:|---|---|---|---:|"]
    for r in top.head(20).itertuples():
        n,ind = nm.get(r.code, ("?","?"))
        lines.append(f"| {r.Index+1} | {r.code} | {n} | {ind} | {r.factorgcl_score:+.3f} |")
    (BASE/"output"/f"factorgcl_picks_{asof}.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"\n=== FactorGCL Top 10 ({asof}) ===")
    for r in top.head(10).itertuples():
        n,ind = nm.get(r.code, ("?","?"))
        print(f"  {r.Index+1:2d}. {r.code} {n:<8s} {ind:<8s} 分 {r.factorgcl_score:+.3f}")
    print(f"\n→ {fp}")
    print(f"→ output/factorgcl_picks_{asof}.md | 耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
