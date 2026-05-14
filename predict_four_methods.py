#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四方法日度预测 — LBC / XG-bull / 双底 / Chanlun 各自 Top-N

流程:
  1. 加载 PIT 股票池 (mv∈[30,1000亿] + PE<60 + 非 ST)
  2. 用 Tushare 拉 cutoff 当日全市场数据（补 TDX 尾部）
  3. 对每只股票：
     (a) 算 49 维 × 16 天特征矩阵
     (b) 检测 XG=True → xg-bull 候选
     (c) 检测 双底形态 → dblbtm 候选
     (d) 跑 CChan → 如果当前向上一笔刚起步（1-3 日内）→ chanlun 候选
  4. 用对应模型预测概率，各自 Top 20
  5. 与 LBC Top 20 交叉比较，与主力资金叠加
"""
import argparse
import os
import pickle
import sys
import io
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except Exception:
    pass

import numpy as np
import pandas as pd

# 加 chan 路径
sys.path.insert(0, str(Path(__file__).parent / "chan"))

import data_engine  # noqa
from config import load_config
from data_engine import DataEngine
from fundamentals_cache import filter_universe
from build_feature_matrix import (BASE_FEATURE_NAMES,
                                   compute_feature_timeseries)
from pattern_factors import EXTRA_FEATURE_NAMES, compute_all_extra_features
from xang_signal import compute_xg_series
from build_double_bottom_labels import detect_double_bottom

# 缠论
from Chan import CChan
from ChanConfig import CChanConfig
from Common.CEnum import KL_TYPE, BSP_TYPE, DATA_FIELD
from Common.CTime import CTime
from KLine.KLine_Unit import CKLine_Unit

BASE_DIR = Path(__file__).parent
WIN_LEFT = 15
T = 16

MV_LOW = 30e8
MV_HIGH = 1000e8
PE_MAX = 60.0
PE_FIELD = "pe_ttm"


def fetch_tushare_snapshot(cutoff: str) -> Dict[str, Dict]:
    import tushare as ts
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()
    df = pro.daily(trade_date=cutoff)
    if df is None or len(df) == 0:
        return {}
    out = {}
    for _, r in df.iterrows():
        c6 = str(r["ts_code"]).split(".")[0]
        out[c6] = {"date": r["trade_date"],
                   "open": float(r["open"]), "high": float(r["high"]),
                   "low":  float(r["low"]),  "close": float(r["close"]),
                   "volume": float(r["vol"])}
    return out


def merge_tushare_tail(ohlcv, bar):
    if bar is None:
        return ohlcv
    dates = ohlcv["dates"]
    if len(dates) > 0 and dates[-1] >= bar["date"]:
        return ohlcv
    return {
        "dates":  np.append(dates, bar["date"]),
        "open":   np.append(ohlcv["open"],  bar["open"]),
        "high":   np.append(ohlcv["high"],  bar["high"]),
        "low":    np.append(ohlcv["low"],   bar["low"]),
        "close":  np.append(ohlcv["close"], bar["close"]),
        "volume": np.append(ohlcv["volume"], bar["volume"]),
    }


def load_ohlcv(de, code):
    try:
        df = de._tdx.daily(symbol=code)
    except Exception:
        return None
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
    if not {"open","high","low","close"}.issubset(cols.keys()):
        return None
    if "volume" not in cols:
        cols["volume"] = np.ones(len(dates), dtype=float)
    return {"dates": dates, **cols}


def check_chanlun_recent(oh, cutoff: str, max_days_after_start=3):
    """
    跑 CChan 看最后一根向上 bi 的起点是否在 cutoff 前 1-3 交易日内。
    返回 (is_candidate, category, bi_start_date) or (False, None, None)
    """
    dates = oh["dates"]
    idx = np.searchsorted(dates, cutoff, side="left")
    if idx >= len(dates) or dates[idx] != cutoff:
        return False, None, None
    # 取足够历史
    start_idx = max(0, idx - 500)
    klu_list = []
    for i in range(start_idx, idx + 1):
        d = dates[i]
        y, m, day = int(d[:4]), int(d[4:6]), int(d[6:8])
        klu_list.append(CKLine_Unit({
            DATA_FIELD.FIELD_TIME: CTime(y, m, day, 0, 0),
            DATA_FIELD.FIELD_OPEN: float(oh["open"][i]),
            DATA_FIELD.FIELD_HIGH: float(oh["high"][i]),
            DATA_FIELD.FIELD_LOW:  float(oh["low"][i]),
            DATA_FIELD.FIELD_CLOSE: float(oh["close"][i]),
        }))
    if len(klu_list) < 100:
        return False, None, None

    config = CChanConfig({
        "bi_strict": True, "trigger_step": True,
        "divergence_rate": float("inf"), "min_zs_cnt": 1,
        "bs_type": "1,1p,2,2s", "macd_algo": "peak",
        "zs_algo": "normal", "print_warning": False,
    })
    try:
        chan = CChan(code="x", config=config, lv_list=[KL_TYPE.K_DAY])
        for klu in klu_list:
            chan.trigger_load({KL_TYPE.K_DAY: [klu]})
    except Exception:
        return False, None, None

    kl = chan[0]
    if len(kl.bi_list) == 0:
        return False, None, None
    last_bi = list(kl.bi_list)[-1]
    if last_bi.is_down():
        return False, None, None
    # 起点日期
    start_klu = last_bi.begin_klc.lst[0]
    t = start_klu.time
    bi_start = f"{t.year:04d}{t.month:02d}{t.day:02d}"
    # 起点必须在 cutoff 前 1-3 交易日
    bi_start_idx = np.searchsorted(dates, bi_start, side="left")
    delay = idx - bi_start_idx
    if delay < 1 or delay > max_days_after_start:
        return False, None, None

    # 离开中枢（A 类）or T1/T2（B 类）
    category = None
    bi_idx_val = last_bi.idx
    # A 类
    if len(kl.zs_list) > 0:
        for zs in kl.zs_list.zs_lst:
            if zs.end_bi is None:
                continue
            if bi_idx_val <= zs.end_bi.idx:
                continue
            if bi_idx_val - zs.end_bi.idx > 3:
                continue
            if float(last_bi.get_end_val()) > float(zs.high):
                category = "A_leave_zs"
                break
    # B 类
    if category is None:
        if bi_idx_val in kl.bs_point_lst.bsp_store_flat_dict:
            bsp = kl.bs_point_lst.bsp_store_flat_dict[bi_idx_val]
            if bsp.is_buy and set(bsp.type) & {BSP_TYPE.T1, BSP_TYPE.T1P,
                                                 BSP_TYPE.T2, BSP_TYPE.T2S}:
                category = "B_t1t2_no_zs"
    if category is None:
        return False, None, None
    return True, category, bi_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--out-dir", default="output/lbc_history")
    args = ap.parse_args()

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)
    out_dir = BASE_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    print("[加载模型]")
    with open(BASE_DIR / "output" / "bottom_baseline_model_xgbull.pkl", "rb") as f:
        m_xg = pickle.load(f)
    with open(BASE_DIR / "output" / "bottom_baseline_model_dblbtm.pkl", "rb") as f:
        m_db = pickle.load(f)
    with open(BASE_DIR / "output" / "bottom_baseline_model_chanlun.pkl", "rb") as f:
        m_cl = pickle.load(f)

    # 股票池
    import json
    sl_path = BASE_DIR / "output" / "stock_list.json"
    sl_data = json.loads(sl_path.read_text(encoding="utf-8"))["data"]
    all_codes = list(sl_data.keys())
    all_codes = [c for c in all_codes
                 if c.startswith(("60","00","30","688")) and not c.startswith("920")]
    all_codes = [c for c in all_codes
                 if not any(flag in str(sl_data.get(c,{}).get("name",""))
                            for flag in ["ST","*ST","退"])]
    print(f"[池] 基础 {len(all_codes)} 只")

    # Step 0
    res = filter_universe(all_codes, args.cutoff,
                          mv_low=MV_LOW, mv_high=MV_HIGH,
                          pe_max=PE_MAX, pe_field=PE_FIELD)
    pool = res["kept"]
    print(f"[Step 0] → {len(pool)} 只")

    # Tushare 补尾
    print(f"[Tushare] 拉取 {args.cutoff} 全市场快照...")
    ts_snap = fetch_tushare_snapshot(args.cutoff)
    print(f"  {len(ts_snap)} 只")

    # 扫描
    print(f"\n[扫描] 对 {len(pool)} 只应用 XG / 双底 / Chanlun 检测")
    xg_rows, db_rows, cl_rows = [], [], []
    t0 = time.time()
    n_done = 0
    for i, code in enumerate(pool):
        oh = load_ohlcv(de, code)
        if oh is None:
            continue
        # 合并 Tushare 当日
        bar = ts_snap.get(code)
        if bar is not None:
            oh = merge_tushare_tail(oh, bar)

        # 定位 cutoff
        idx = np.searchsorted(oh["dates"], args.cutoff, side="left")
        if idx >= len(oh["dates"]) or oh["dates"][idx] != args.cutoff:
            continue
        if idx < WIN_LEFT + 100:
            continue

        # === 特征（16 日基础 + 49 维扩展）===
        feat_df_base = compute_feature_timeseries(
            oh["open"], oh["high"], oh["low"], oh["close"], oh["volume"],
            extended=True)
        F = feat_df_base.values  # (n, 49)
        window = F[idx - WIN_LEFT : idx + 1, :]  # (16, 49)
        if window.shape[0] != T:
            continue
        x_flat = window.astype(np.float32).flatten()
        x_flat = np.where(np.isnan(x_flat), 0.0, x_flat)

        # === (b) XG 检测 ===
        try:
            xg_res = compute_xg_series(oh["close"], oh["high"], oh["low"], oh["volume"])
            is_xg = bool(xg_res["xg"][idx])
            if is_xg:
                prob = float(m_xg["lgb"].predict(x_flat.reshape(1, -1))[0])
                xg_rows.append({"code": code, "p": prob, "rec_close": float(oh["close"][idx])})
        except Exception:
            pass

        # === (c) 双底检测 ===
        try:
            shape = detect_double_bottom(oh, idx)
            if shape is not None:
                prob = float(m_db["lgb"].predict(x_flat.reshape(1, -1))[0])
                db_rows.append({"code": code, "p": prob, "rec_close": float(oh["close"][idx]),
                                "ll_uplift_pct": shape["ll_uplift_pct"],
                                "ll_time_gap": shape["ll_time_gap"],
                                "shadow_pct": shape["L_old_shadow_pct"],
                                "vol_ratio": shape["L_old_vol_ratio"]})
        except Exception:
            pass

        # === (d) Chanlun 检测 ===
        try:
            is_cl, cat, bi_start = check_chanlun_recent(oh, args.cutoff, 3)
            if is_cl:
                prob = float(m_cl["lgb"].predict(x_flat.reshape(1, -1))[0])
                cl_rows.append({"code": code, "p": prob, "rec_close": float(oh["close"][idx]),
                                "category": cat, "bi_start": bi_start})
        except Exception:
            pass

        n_done += 1
        if n_done % 200 == 0:
            print(f"  {n_done}/{len(pool)}  XG={len(xg_rows)} DB={len(db_rows)} CL={len(cl_rows)}  "
                  f"耗时 {time.time()-t0:.1f}s")

    print(f"\n[扫描完成] 耗时 {time.time()-t0:.1f}s")
    print(f"  XG 候选: {len(xg_rows)}")
    print(f"  双底候选: {len(db_rows)}")
    print(f"  Chanlun 候选: {len(cl_rows)}")

    # Top N
    for rows, tag in [(xg_rows, "xgbull"), (db_rows, "dblbtm"), (cl_rows, "chanlun")]:
        if not rows:
            print(f"  {tag}: 无候选")
            continue
        df = pd.DataFrame(rows).sort_values("p", ascending=False).head(args.top_n)
        df["name"] = df["code"].map(lambda c: sl_data.get(c, {}).get("name", ""))
        out = out_dir / f"signal_{tag}_{args.cutoff}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\n  → {out}")
        print(df.to_string(index=False))

    # LBC Top 20 + moneyflow
    lbc_fp = out_dir / f"lbc_signal_{args.cutoff}.csv"
    mf_fp = out_dir / f"moneyflow_{args.cutoff}.csv"
    lbc_set = set()
    if lbc_fp.exists():
        lbc_df = pd.read_csv(lbc_fp, dtype={"code": str})
        lbc_df["code"] = lbc_df["code"].str.zfill(6)
        lbc_set = set(lbc_df["code"].head(args.top_n).tolist())
    mf_pos = set()
    if mf_fp.exists():
        mf_df = pd.read_csv(mf_fp, dtype={"code": str})
        mf_df["code"] = mf_df["code"].str.zfill(6)
        if "sum3d" in mf_df.columns:
            mf_pos = set(mf_df[mf_df["sum3d"] > 0]["code"].tolist())

    print(f"\n\n=== 交叉分析 ===")
    print(f"LBC Top 20: {len(lbc_set)}  3日主力净流入: {len(mf_pos)}")
    for rows, tag in [(xg_rows, "XG-bull"), (db_rows, "双底"), (cl_rows, "Chanlun")]:
        if not rows:
            continue
        df = pd.DataFrame(rows).sort_values("p", ascending=False).head(args.top_n)
        set_top = set(df["code"].tolist())
        over_lbc = set_top & lbc_set
        over_mf  = set_top & mf_pos
        triple   = set_top & lbc_set & mf_pos
        print(f"\n{tag} Top {args.top_n}:")
        print(f"  与 LBC Top 20 重合: {len(over_lbc)}  {sorted(over_lbc)}")
        print(f"  与主力净流入重合: {len(over_mf)}  {sorted(over_mf)}")
        print(f"  三重共振: {len(triple)}  {sorted(triple)}")


if __name__ == "__main__":
    main()
