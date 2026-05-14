#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D3 - reverse LBC risk labels.

Build labels aligned to output/bottom_features_B_36m.npz:
  label = min(low[d+1..d+5]) / open[d+1] - 1 <= -10%

The output NPZ keeps the same row order as the feature matrix so training can
reuse X directly without rebuilding features.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data_engine  # noqa: F401
from config import load_config
from data_engine import DataEngine

BASE_DIR = Path(__file__).parent


def load_ohlcv(de: DataEngine, code: str):
    try:
        df = de._tdx.daily(symbol=code)
    except Exception:
        return None, "read_error"
    if df is None or len(df) < 20:
        return None, "too_short"

    if "date" in df.columns:
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
    else:
        dates = pd.Series(df.index).apply(
            lambda x: pd.to_datetime(x).strftime("%Y%m%d")
        ).values

    cmap = {
        "open": "open", "high": "high", "low": "low", "close": "close",
        "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
    }
    cols = {}
    for col in df.columns:
        if col in cmap:
            cols[cmap[col]] = df[col].astype(float).values

    if not {"open", "close"}.issubset(cols):
        return None, "missing_open_close"
    if "low" not in cols:
        cols["low"] = cols["close"].copy()
        mode = "close_fallback"
    else:
        mode = "low"

    return {"dates": dates, **cols}, mode


def build_labels_for_code(ohlcv, sample_dates, horizon: int, threshold: float):
    dates = ohlcv["dates"]
    open_ = ohlcv["open"]
    low = ohlcv["low"]

    y = np.full(len(sample_dates), -1, dtype=np.int8)
    dd5 = np.full(len(sample_dates), np.nan, dtype=np.float32)
    entry_open = np.full(len(sample_dates), np.nan, dtype=np.float32)

    for i, d in enumerate(sample_dates):
        idx = np.searchsorted(dates, d, side="left")
        if idx >= len(dates) or dates[idx] != d:
            continue
        entry_idx = idx + 1
        end_idx = entry_idx + horizon
        if end_idx > len(dates):
            continue
        eo = float(open_[entry_idx])
        if eo <= 0 or not np.isfinite(eo):
            continue
        future_low = low[entry_idx:end_idx]
        if len(future_low) != horizon or np.any(~np.isfinite(future_low)):
            continue
        drawdown = float(np.min(future_low) / eo - 1.0)
        y[i] = int(drawdown <= threshold)
        dd5[i] = drawdown
        entry_open[i] = eo

    return y, dd5, entry_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="output/bottom_features_B_36m.npz")
    ap.add_argument("--out", default="output/reverse_lbc_labels_36m.npz")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=-0.10)
    ap.add_argument("--max-codes", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    feat_path = BASE_DIR / args.features
    print(f"[load] {feat_path}")
    feat = np.load(feat_path, allow_pickle=True)
    codes = feat["code"].astype(str)
    dates = feat["date"].astype(str)
    n = len(codes)
    print(f"  rows={n:,} codes={len(np.unique(codes)):,}")

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    y = np.full(n, -1, dtype=np.int8)
    valid = np.zeros(n, dtype=bool)
    dd5 = np.full(n, np.nan, dtype=np.float32)
    entry_open = np.full(n, np.nan, dtype=np.float32)
    used_low = np.zeros(n, dtype=bool)

    df_idx = pd.DataFrame({"code": codes, "date": dates, "row": np.arange(n)})
    grouped = list(df_idx.groupby("code", sort=True))
    if args.max_codes > 0:
        grouped = grouped[:args.max_codes]
        print(f"  debug max_codes={args.max_codes}")

    skip_reasons = {}
    n_close_fallback_codes = 0
    for i, (code, grp) in enumerate(grouped, start=1):
        ohlcv, mode = load_ohlcv(de, code)
        if ohlcv is None:
            skip_reasons[mode] = skip_reasons.get(mode, 0) + len(grp)
            continue
        if mode == "close_fallback":
            n_close_fallback_codes += 1

        rows = grp["row"].to_numpy()
        yy, ddraw, eo = build_labels_for_code(
            ohlcv, grp["date"].to_numpy(), args.horizon, args.threshold
        )
        ok = yy >= 0
        y[rows[ok]] = yy[ok]
        valid[rows[ok]] = True
        dd5[rows[ok]] = ddraw[ok]
        entry_open[rows[ok]] = eo[ok]
        used_low[rows[ok]] = mode == "low"

        if i % 200 == 0 or i == len(grouped):
            print(
                f"  [{i}/{len(grouped)}] valid={int(valid.sum()):,} "
                f"pos={int((y == 1).sum()):,} elapsed={time.time() - t0:.1f}s"
            )

    valid_n = int(valid.sum())
    pos_n = int((y[valid] == 1).sum()) if valid_n else 0
    low_valid_n = int((valid & used_low).sum())
    out_path = BASE_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        y=y,
        valid=valid,
        dd5=dd5,
        entry_open=entry_open,
        used_low=used_low,
        code=codes,
        date=dates,
        horizon=np.array(args.horizon, dtype=np.int16),
        threshold=np.array(args.threshold, dtype=np.float32),
        source_features=np.array(str(feat_path)),
    )

    print("\n[result]")
    print(f"  valid={valid_n:,}/{n:,} pos={pos_n:,} rate={pos_n / max(valid_n, 1):.4%}")
    print(f"  low-based labels={low_valid_n:,}/{valid_n:,}")
    print(f"  close-fallback codes={n_close_fallback_codes}")
    print(f"  skipped={skip_reasons}")
    print(f"-> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
