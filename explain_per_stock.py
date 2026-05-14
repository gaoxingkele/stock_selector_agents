#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对 Top-20 每只票输出"为什么入选" — 逐票 SHAP 分解

用法:
  python explain_per_stock.py --signal output/lbc_history/lbc_signal_20260424.csv --cutoff 20260424
"""
import argparse
import os
import pickle
import sys
import io
from pathlib import Path

import numpy as np
import pandas as pd

# 清理代理 + 强制 UTF-8 输出
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except Exception:
    pass

import data_engine  # noqa
from config import load_config
from data_engine import DataEngine
from build_feature_matrix import BASE_FEATURE_NAMES, compute_feature_timeseries

BASE_DIR = Path(__file__).parent
WIN_LEFT = 15
T = 16


def fetch_tushare_latest(codes, cutoff):
    """单票拉 Tushare 近 200 日，用于补 TDX 尾部"""
    import time
    import tushare as ts
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()
    start = (pd.to_datetime(cutoff) - pd.Timedelta(days=280)).strftime("%Y%m%d")
    out = {}
    for c in codes:
        ts_code = c + ('.SH' if c.startswith(('60','68')) else '.SZ')
        retry = 0
        while retry < 3:
            try:
                df = pro.daily(ts_code=ts_code, start_date=start, end_date=cutoff)
                if df is not None and len(df) > 0:
                    df = df.sort_values("trade_date").reset_index(drop=True)
                    out[c] = df
                break
            except Exception:
                retry += 1
                time.sleep(2)
        time.sleep(0.15)
    return out


def ohlcv_from_tushare(df):
    dates = df["trade_date"].values
    return {
        "dates": dates,
        "open":  df["open"].astype(float).values,
        "high":  df["high"].astype(float).values,
        "low":   df["low"].astype(float).values,
        "close": df["close"].astype(float).values,
        "volume": df["vol"].astype(float).values,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signal", default="output/lbc_history/lbc_signal_20260424.csv")
    ap.add_argument("--cutoff", default="20260424")
    ap.add_argument("--model", default="output/bottom_baseline_model_B.pkl")
    ap.add_argument("--top-k", type=int, default=6, help="每股列出 Top K 贡献特征")
    args = ap.parse_args()

    print(f"[模型] {args.model}")
    with open(BASE_DIR / args.model, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["lgb"]
    col_names = bundle["col_names"]

    sig = pd.read_csv(args.signal, dtype={"code": str})
    sig["code"] = sig["code"].str.zfill(6)
    codes = sig["code"].tolist()
    print(f"[标的] {len(codes)} 只")

    # 直接用 Tushare 单票拉数据（保证最新日覆盖）
    print(f"[Tushare] 拉取每只 280 日历史至 {args.cutoff}")
    ts_data = fetch_tushare_latest(codes, args.cutoff)
    print(f"  成功 {len(ts_data)}/{len(codes)}")

    # 每只股票算特征 + SHAP
    rows = []
    for _, r in sig.iterrows():
        c = r["code"]
        df = ts_data.get(c)
        if df is None or len(df) < 150:
            rows.append({"code": c, "err": "no data"}); continue

        ohlcv = ohlcv_from_tushare(df)
        feat_df = compute_feature_timeseries(
            ohlcv["open"], ohlcv["high"], ohlcv["low"],
            ohlcv["close"], ohlcv["volume"], extended=False)
        if len(feat_df) < T:
            rows.append({"code": c, "err": "window short"}); continue

        # 取 cutoff 对应位置
        idx = np.searchsorted(ohlcv["dates"], args.cutoff, side="right") - 1
        if idx < 0 or ohlcv["dates"][idx] != args.cutoff:
            rows.append({"code": c, "err": f"no cutoff bar {args.cutoff}"}); continue
        if idx < WIN_LEFT:
            rows.append({"code": c, "err": "history short"}); continue

        window = feat_df.iloc[idx - WIN_LEFT : idx + 1].values.astype(np.float32)
        x_flat = np.where(np.isnan(window.flatten()), 0.0, window.flatten())

        # 推理 + SHAP
        p = float(model.predict(x_flat.reshape(1, -1))[0])
        shap = model.predict(x_flat.reshape(1, -1), pred_contrib=True)[0, :-1]  # 去掉 bias

        # top k 正贡献特征
        order = np.argsort(-shap)
        top_k = order[:args.top_k]
        contribs = []
        for i in top_k:
            contribs.append({
                "col": col_names[i],
                "value": float(x_flat[i]),
                "shap": float(shap[i]),
            })
        # 底部推低
        bot = order[-3:][::-1]
        neg = [{"col": col_names[i], "value": float(x_flat[i]), "shap": float(shap[i])}
               for i in bot]
        rows.append({"code": c, "p": p, "top": contribs, "neg": neg})

    # 写报告
    sig_map = {r["code"]: r for _, r in sig.iterrows()}
    out = BASE_DIR / "output" / "lbc_history" / f"lbc_explain_{args.cutoff}.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# LBC Top-20 逐股因子分解 ({args.cutoff})\n\n")
        f.write(f"方法: LGB 模型对每只票做 SHAP 分解，列出 Top-{args.top_k} 推高预测的 feature-time 对\n\n")
        f.write("特征简写 (d{+-N} = 相对 cutoff 的第 N 天):\n")
        f.write("- `ret_1d/5d` = 1/5 日收益, `px_over_ma5/10` = 相对 MA5/10 偏离\n")
        f.write("- `pct_in_20d` = 20 日分位, `klen/klow/kup` = K 线振幅/下影/上影\n")
        f.write("- `bwl/swma_llv_bars` = XG 参数, `kmid/kmid2/ksft` = K 线结构\n\n")

        for r in rows:
            c = r["code"]
            sr = sig_map.get(c, {})
            rank = sr.get("rank", "?")
            name = sr.get("name", "")
            p = r.get("p", "?")
            f.write(f"## #{rank} {c} {name}  (p={p:.4f})\n\n")
            if "err" in r:
                f.write(f"- 错误: {r['err']}\n\n"); continue
            f.write("**Top 推高预测的因子**:\n\n")
            f.write("| 时点 | 特征 | 值 | SHAP |\n|---|---|---:|---:|\n")
            for c_ in r["top"]:
                tm, ft = c_["col"].split("__", 1)
                f.write(f"| {tm} | {ft} | {c_['value']:+.4f} | **{c_['shap']:+.4f}** |\n")
            f.write("\n**压低预测的因子**:\n\n")
            f.write("| 时点 | 特征 | 值 | SHAP |\n|---|---|---:|---:|\n")
            for c_ in r["neg"]:
                tm, ft = c_["col"].split("__", 1)
                f.write(f"| {tm} | {ft} | {c_['value']:+.4f} | {c_['shap']:+.4f} |\n")
            f.write("\n")

    print(f"\n→ {out}")

    # 控制台精简摘要
    print(f"\n=== 每只 Top-{args.top_k} 正贡献特征摘要 ===\n")
    for r in rows:
        c = r["code"]
        if "err" in r:
            print(f"{c}: {r['err']}"); continue
        sr = sig_map.get(c, {})
        name = sr.get("name", "")
        print(f"\n#{sr.get('rank'):>2} {c} {name}  p={r['p']:.3f}")
        for c_ in r["top"]:
            tm, ft = c_["col"].split("__", 1)
            print(f"   {tm:>5} {ft:<20} val={c_['value']:+.3f}  SHAP={c_['shap']:+.3f}")


if __name__ == "__main__":
    main()
