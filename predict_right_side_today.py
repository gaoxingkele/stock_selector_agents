#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[已弃用 — 2026-04-30 生产管线移除]

右侧交易方法 - 实盘 / 历史单日预测

弃用原因:
  - 5y 回测 α(big5) +1.0pp ≈ 0
  - 04-24 跟踪复盘 T+3 胜率仅 35% (5 方法最差)
  - 日均候选 572 只过宽, 淹没式信号无 alpha

保留脚本用于历史训练数据复用 (right_side_labels_60m.parquet 仍是 V3 元学习器
特征输入), 但生产管线 (track_picks_daily / score_moneyflow / sector/concept_resonance)
不再调用本脚本生成的 signal_rightside_*.csv。

如需保留趋势线突破能力，已嵌入到 L1 形态轮 (trendline_scorer.py)。

---
原说明:
对 cutoff 日全市场扫描:
  - W 底突破: 颈线突破 2 日站稳
  - 下降趋势线突破: 站稳 2 日

用 LGB-rightside 模型评分，输出 Top 20 + 主力资金流。
"""
import argparse
import json
import os
import pickle
import sys
import io
import time
from pathlib import Path

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except Exception:
    pass

import numpy as np
import pandas as pd

import data_engine  # noqa
from config import load_config
from data_engine import DataEngine
from fundamentals_cache import filter_universe
from build_feature_matrix import compute_feature_timeseries
from build_right_side_labels import detect_w_breakout, detect_trendline_breakout

BASE_DIR = Path(__file__).parent
WIN_LEFT = 15
T = 16
MV_LOW = 30e8; MV_HIGH = 1000e8; PE_MAX = 60.0; PE_FIELD = "pe_ttm"


def fetch_tushare_snapshot_range(start: str, end: str):
    """拉指定区间多日全市场快照，返回 dict[code] -> list[bar]"""
    import tushare as ts
    cfg = load_config()
    ts.set_token(cfg.tushare_token); pro = ts.pro_api()
    out = {}
    # tushare trade_cal
    cal = pro.trade_cal(start_date=start, end_date=end)
    cal = cal[cal.is_open == 1]
    days = sorted(cal.cal_date.tolist())
    for d in days:
        df = pro.daily(trade_date=d)
        if df is None or len(df) == 0:
            continue
        for _, r in df.iterrows():
            c6 = str(r["ts_code"]).split(".")[0]
            out.setdefault(c6, []).append({
                "date": r["trade_date"],
                "open": float(r["open"]), "high": float(r["high"]),
                "low":  float(r["low"]),  "close": float(r["close"]),
                "volume": float(r["vol"])})
    return out


def merge_tushare_tail_multi(oh, bars):
    """合并多日 Tushare bar；按日期排序，跳过已存在的"""
    if not bars: return oh
    bars = sorted(bars, key=lambda x: x["date"])
    last_existing = oh["dates"][-1] if len(oh["dates"]) > 0 else "00000000"
    new_bars = [b for b in bars if b["date"] > last_existing]
    if not new_bars:
        return oh
    return {
        "dates":  np.concatenate([oh["dates"], np.array([b["date"] for b in new_bars])]),
        "open":   np.concatenate([oh["open"],  np.array([b["open"] for b in new_bars])]),
        "high":   np.concatenate([oh["high"],  np.array([b["high"] for b in new_bars])]),
        "low":    np.concatenate([oh["low"],   np.array([b["low"] for b in new_bars])]),
        "close":  np.concatenate([oh["close"], np.array([b["close"] for b in new_bars])]),
        "volume": np.concatenate([oh["volume"], np.array([b["volume"] for b in new_bars])]),
    }


def load_ohlcv(de, code):
    try:
        df = de._tdx.daily(symbol=code)
    except Exception:
        return None
    if df is None or len(df) < 200: return None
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
    if not {"open","high","low","close","volume"}.issubset(cols.keys()):
        return None
    return {"dates": dates, **cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--out-dir", default="output/lbc_history")
    ap.add_argument("--use-tushare", action="store_true", default=True)
    args = ap.parse_args()

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    print(f"[加载模型]")
    with open(BASE_DIR / "output" / "bottom_baseline_model_rightside.pkl", "rb") as f:
        m = pickle.load(f)

    sl_path = BASE_DIR / "output" / "stock_list.json"
    sl_data = json.loads(sl_path.read_text(encoding="utf-8"))["data"]
    all_codes = list(sl_data.keys())
    all_codes = [c for c in all_codes
                 if c.startswith(("60","00","30","688")) and not c.startswith("920")]
    all_codes = [c for c in all_codes
                 if not any(flag in str(sl_data.get(c,{}).get("name",""))
                            for flag in ["ST","*ST","退"])]
    print(f"[池] 基础 {len(all_codes)} 只")

    res = filter_universe(all_codes, args.cutoff,
                          mv_low=MV_LOW, mv_high=MV_HIGH,
                          pe_max=PE_MAX, pe_field=PE_FIELD)
    pool = res["kept"]
    print(f"[Step 0] {len(pool)} 只")

    ts_snap = {}
    if args.use_tushare:
        # 拉 cutoff 前 5 个日历日 ~ cutoff 的全市场（覆盖 04-23/04-24 等多日补尾）
        from datetime import datetime, timedelta
        start = (datetime.strptime(args.cutoff, "%Y%m%d") - timedelta(days=7)).strftime("%Y%m%d")
        print(f"[Tushare] 拉取 {start}~{args.cutoff} 多日全市场快照...")
        ts_snap = fetch_tushare_snapshot_range(start, args.cutoff)
        print(f"  {len(ts_snap)} 只 (含每只 {sum(len(v) for v in ts_snap.values())//max(len(ts_snap),1)} 天数据)")

    print(f"\n[扫描]")
    rows = []
    t0 = time.time()
    n_scanned = 0
    n_done = 0
    for code in pool:
        n_scanned += 1
        if n_scanned % 200 == 0:
            print(f"  扫描 {n_scanned}/{len(pool)}  候选 {len(rows)}  耗时 {time.time()-t0:.1f}s")
        oh = load_ohlcv(de, code)
        if oh is None: continue
        bars = ts_snap.get(code)
        if bars:
            oh = merge_tushare_tail_multi(oh, bars)
        idx = np.searchsorted(oh["dates"], args.cutoff, side="left")
        if idx >= len(oh["dates"]) or oh["dates"][idx] != args.cutoff:
            continue
        if idx < WIN_LEFT + 100:
            continue

        wb = detect_w_breakout(oh, idx)
        tl = detect_trendline_breakout(oh, idx)
        if wb is None and tl is None:
            continue

        # 特征
        try:
            feat_df = compute_feature_timeseries(
                oh["open"], oh["high"], oh["low"], oh["close"], oh["volume"],
                extended=True)
            window = feat_df.iloc[idx - WIN_LEFT : idx + 1].values.astype(np.float32)
            if window.shape[0] != T:
                continue
            x_flat = window.flatten()
            x_flat = np.where(np.isnan(x_flat), 0.0, x_flat)
            prob = float(m["lgb"].predict(x_flat.reshape(1, -1))[0])
        except Exception:
            continue

        row = {"code": code, "p": prob, "rec_close": float(oh["close"][idx]),
               "is_w": int(wb is not None), "is_tl": int(tl is not None)}
        if wb is not None:
            row.update({"L_old_low": wb["L_old_low"], "L_new_low": wb["L_new_low"],
                        "L_diff_pct": wb["L_diff_pct"], "neckline": wb["H_mid"],
                        "neckline_break_pct": wb["neckline_break_pct"]})
        if tl is not None:
            row.update({"trendline_at_d": tl["trendline_at_d"],
                        "trendline_break_pct": tl["trendline_break_pct"],
                        "tl_slope": tl["slope_per_day"]})
        rows.append(row)
        n_done += 1

    print(f"\n[完成] 扫描 {n_scanned}, 命中检测 {n_done}, 候选 {len(rows)}, 耗时 {time.time()-t0:.1f}s")
    if len(rows) == 0:
        print("无候选，退出")
        return

    df = pd.DataFrame(rows).sort_values("p", ascending=False)
    df["name"] = df["code"].map(lambda c: sl_data.get(c, {}).get("name", ""))

    out_dir = BASE_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"signal_rightside_{args.cutoff}.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"→ {out_csv}")

    # Top N 显示
    top = df.head(args.top_n)
    print(f"\n=== Top {args.top_n} ===")
    cols = ["code","name","rec_close","p","is_w","is_tl"]
    if "neckline_break_pct" in df.columns: cols.append("neckline_break_pct")
    if "trendline_break_pct" in df.columns: cols.append("trendline_break_pct")
    print(top[cols].to_string(index=False))


if __name__ == "__main__":
    main()
