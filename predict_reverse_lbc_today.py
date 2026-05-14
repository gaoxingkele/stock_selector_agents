#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D3 - cutoff-day reverse LBC risk inference.

Creates output/lbc_history/reverse_lbc_signals_<cutoff>.csv. The file is a
separate veto/risk view and does not rewrite D1/D2 generated signal files.
"""
import argparse
import json
import os
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import data_engine  # noqa: F401
from build_feature_matrix import BASE_FEATURE_NAMES, compute_feature_timeseries
from config import load_config
from data_engine import DataEngine

BASE_DIR = Path(__file__).parent


def load_ohlcv(de: DataEngine, code: str):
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
            lambda x: pd.to_datetime(x).strftime("%Y%m%d")
        ).values
    cmap = {
        "open": "open", "high": "high", "low": "low", "close": "close",
        "volume": "volume", "vol": "volume",
        "开盘": "open", "最高": "high", "最低": "low", "收盘": "close", "成交量": "volume",
    }
    cols = {}
    for col in df.columns:
        if col in cmap:
            cols[cmap[col]] = df[col].astype(float).values
    if "volume" not in cols and "amount" in df.columns:
        cols["volume"] = df["amount"].astype(float).values
    if not {"open", "high", "low", "close", "volume"}.issubset(cols):
        return None
    return {"dates": dates, **cols}


def fetch_tushare_tail(cutoff: str):
    for key in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"]:
        os.environ.pop(key, None)
    os.environ["NO_PROXY"] = "*"

    import tushare as ts

    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()
    cal = pro.trade_cal(start_date="20240101", end_date=cutoff)
    cal = cal[cal.is_open == 1]
    trading_days = sorted(cal.cal_date.astype(str).tolist())
    tail_days = [d for d in trading_days if d <= cutoff]
    snapshots = {}
    for d in tail_days[-10:]:
        df = pro.daily(trade_date=d)
        if df is None or len(df) == 0:
            continue
        day_map = {}
        for _, r in df.iterrows():
            code = str(r["ts_code"]).split(".")[0].zfill(6)
            day_map[code] = {
                "date": str(r["trade_date"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["vol"]),
            }
        snapshots[d] = day_map
    return snapshots, trading_days


def patch_tail(ohlcv, code: str, snapshots):
    if not snapshots:
        return ohlcv, 0
    out = {k: np.array(v, copy=True) for k, v in ohlcv.items()}
    patched = 0
    have = set(out["dates"].astype(str).tolist())
    for day in sorted(snapshots):
        if day in have:
            continue
        bar = snapshots[day].get(code)
        if bar is None:
            continue
        out["dates"] = np.append(out["dates"], day)
        for k in ["open", "high", "low", "close", "volume"]:
            out[k] = np.append(out[k], bar[k])
        have.add(day)
        patched += 1
    order = np.argsort(out["dates"])
    for k in out:
        out[k] = out[k][order]
    return out, patched


def find_cutoff_index(ohlcv, cutoff):
    idx = np.searchsorted(ohlcv["dates"], cutoff, side="left")
    if idx >= len(ohlcv["dates"]) or ohlcv["dates"][idx] != cutoff:
        return None
    return idx


def load_candidates(cutoff, candidate_file):
    if candidate_file:
        fp = BASE_DIR / candidate_file
    else:
        meta_fp = BASE_DIR / "output" / "lbc_history" / f"meta_signal_{cutoff}.csv"
        lbc_fp = BASE_DIR / "output" / "lbc_history" / f"lbc_signal_{cutoff}.csv"
        fp = meta_fp if meta_fp.exists() else lbc_fp
    if not fp.exists():
        raise FileNotFoundError(fp)
    df = pd.read_csv(fp, dtype={"code": str})
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df, fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default=None, help="YYYYMMDD; default today")
    ap.add_argument("--model", default="output/reverse_lbc_model.pkl")
    ap.add_argument("--candidate-file", default=None)
    ap.add_argument("--out-dir", default="output/lbc_history")
    ap.add_argument("--use-tushare", action="store_true")
    ap.add_argument("--max-codes", type=int, default=0)
    args = ap.parse_args()

    cutoff = args.cutoff or datetime.now().strftime("%Y%m%d")
    model_path = BASE_DIR / args.model
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["lgb"]
    win_left = int(bundle.get("win_left", 15))
    val_thresholds = bundle.get("val_thresholds", {})
    feature_names = list(bundle["feature_names"])
    if feature_names != list(BASE_FEATURE_NAMES):
        raise ValueError("reverse model feature set does not match BASE_FEATURE_NAMES")

    cand_df, cand_path = load_candidates(cutoff, args.candidate_file)
    if args.max_codes > 0:
        cand_df = cand_df.head(args.max_codes).copy()
    print(f"[candidates] {len(cand_df):,} from {cand_path}")

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    snapshots = {}
    if args.use_tushare:
        print(f"[tushare] fetching recent bars through {cutoff}")
        snapshots, _ = fetch_tushare_tail(cutoff)
        print(f"  days fetched={len(snapshots)}")

    rows = []
    skipped = {"data": 0, "cutoff": 0, "window": 0}
    patched_total = 0
    t0 = time.time()
    for i, r in cand_df.iterrows():
        code = str(r["code"]).zfill(6)
        ohlcv = load_ohlcv(de, code)
        if ohlcv is None:
            skipped["data"] += 1
            continue
        ohlcv, patched = patch_tail(ohlcv, code, snapshots)
        patched_total += patched
        idx = find_cutoff_index(ohlcv, cutoff)
        if idx is None:
            skipped["cutoff"] += 1
            continue
        if idx < win_left:
            skipped["window"] += 1
            continue
        feat_df = compute_feature_timeseries(
            ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"], ohlcv["volume"],
            extended=False,
        )
        window = feat_df.values[idx - win_left: idx + 1, :]
        if window.shape != (win_left + 1, len(feature_names)):
            skipped["window"] += 1
            continue
        x = window.astype(np.float32).reshape(1, -1)
        np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        risk_p = float(model.predict(x)[0])
        row = r.to_dict()
        row["risk_p"] = risk_p
        row["risk_source_cutoff"] = cutoff
        rows.append(row)
        if (len(rows) % 200) == 0:
            print(f"  valid={len(rows):,}/{len(cand_df):,} elapsed={time.time() - t0:.1f}s")

    out = pd.DataFrame(rows)
    if len(out) > 0:
        out["risk_rank"] = out["risk_p"].rank(ascending=False, method="min").astype(int)
        out["risk_pct"] = out["risk_p"].rank(ascending=True, pct=True)
        top1_thr = float(val_thresholds.get("top1", np.nan))
        top5_thr = float(val_thresholds.get("top5", np.nan))
        out["veto_top1"] = out["risk_p"] >= top1_thr if np.isfinite(top1_thr) else False
        out["veto_top5"] = out["risk_p"] >= top5_thr if np.isfinite(top5_thr) else False
        sort_cols = ["veto_top5", "risk_p"]
        out = out.sort_values(sort_cols, ascending=[False, False]).reset_index(drop=True)

    out_dir = BASE_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"reverse_lbc_signals_{cutoff}.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("[result]")
    print(f"  valid={len(out):,} skipped={skipped} patched_bars={patched_total}")
    if len(out) > 0:
        print(
            f"  risk_p mean={out['risk_p'].mean():.4f} max={out['risk_p'].max():.4f} "
            f"veto_top5={int(out['veto_top5'].sum())}"
        )
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
