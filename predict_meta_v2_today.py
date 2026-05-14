#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Meta v2 (M2: 11 维 5d window) 实盘推理
"""
import argparse
import os, sys, io
import pickle
from pathlib import Path

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
if sys.stdout.encoding != 'utf-8':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE_DIR = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()

    print(f"[Meta V2] 推理 {args.cutoff}")

    # 读 LBC 候选（含 lbc_prob）
    lbc_fp = BASE_DIR / "output" / "lbc_history" / f"lbc_signal_{args.cutoff}.csv"
    lbc_df = pd.read_csv(lbc_fp, dtype={"code": str})
    lbc_df["code"] = lbc_df["code"].str.zfill(6)
    print(f"  LBC 候选: {len(lbc_df)}")

    # 加载其他方法 (含日期，用于 5d 检查)
    cutoff_dt = datetime.strptime(args.cutoff, "%Y%m%d")
    five_days = timedelta(days=8)
    method_codes_0d = {}  # method -> set of code (在 cutoff 当日触发)
    method_codes_5d = {}  # method -> set of code (在 ±5d 触发)

    for name, fp_name in [
        ("xg", "signal_xgbull"),
        ("db", "precursor_dblbtm"),
        ("cl", "precursor_chanlun"),
        ("rs", "signal_rightside"),
    ]:
        # 0d: 用今日的 signal_*.csv
        fp_today = BASE_DIR / "output" / "lbc_history" / f"{fp_name}_{args.cutoff}.csv"
        if fp_today.exists():
            df = pd.read_csv(fp_today, dtype={"code": str})
            df["code"] = df["code"].str.zfill(6)
            method_codes_0d[name] = set(df["code"].tolist())
        else:
            method_codes_0d[name] = set()

        # 5d: 扫描 ±5 日的所有历史 signal CSV
        codes_5d = set()
        for delta in range(-5, 6):
            d_str = (cutoff_dt + timedelta(days=delta)).strftime("%Y%m%d")
            fp_d = BASE_DIR / "output" / "lbc_history" / f"{fp_name}_{d_str}.csv"
            if fp_d.exists():
                df_d = pd.read_csv(fp_d, dtype={"code": str})
                codes_5d.update(df_d["code"].astype(str).str.zfill(6).tolist())
        method_codes_5d[name] = codes_5d
        print(f"  {name}: 0d={len(method_codes_0d[name])}, 5d={len(codes_5d)}")

    # 加载 v2 模型
    with open(BASE_DIR / "output" / "meta_model_v2.pkl", "rb") as f:
        meta_v2 = pickle.load(f)
    feats_v2 = meta_v2["feature_names"]
    print(f"  Meta V2 feature_names: {feats_v2}")

    # 构造 12 维特征（v2 是 M3 with mf；这里我们用 M2 (11 维) 作为优先模型）
    # 但保存的 pkl 是 M3。先按 12 维构造，让 M3 模型预测。
    # mf_proxy 我们没有日度数据，先填 0
    rows = []
    for _, r in lbc_df.iterrows():
        c = r["code"]
        d_0 = {n: (1 if c in method_codes_0d[n] else 0) for n in ("xg","db","cl","rs")}
        d_5 = {n: (1 if c in method_codes_5d[n] else 0) for n in ("xg","db","cl","rs")}
        n_0 = sum(d_0.values()); n_5 = sum(d_5.values())
        feat = [
            float(r["p"]),                     # lbc_prob
            d_0["xg"], d_0["db"], d_0["cl"], d_0["rs"], n_0,
            d_5["xg"], d_5["db"], d_5["cl"], d_5["rs"], n_5,
            0.0,                                # mf_proxy (历史值缺失，置 0)
        ]
        meta_p = float(meta_v2["lgb"].predict(np.array(feat).reshape(1, -1))[0])
        rows.append({"code": c, "name": r.get("name", ""),
                     "rec_close": float(r["rec_close"]),
                     "lbc_p": float(r["p"]),
                     "n0d": n_0, "n5d": n_5,
                     "xg_5d": d_5["xg"], "db_5d": d_5["db"],
                     "cl_5d": d_5["cl"], "rs_5d": d_5["rs"],
                     "meta_v2_p": meta_p})

    df = pd.DataFrame(rows).sort_values("meta_v2_p", ascending=False)
    out_fp = BASE_DIR / "output" / "lbc_history" / f"meta_v2_signal_{args.cutoff}.csv"
    df.to_csv(out_fp, index=False, encoding="utf-8-sig")
    print(f"\n→ {out_fp}")

    print(f"\n=== Meta V2 Top {args.top_n} ===")
    cols = ["code","name","rec_close","lbc_p","n0d","n5d","xg_5d","db_5d","cl_5d","rs_5d","meta_v2_p"]
    print(df.head(args.top_n)[cols].to_string(index=False))

    # 与 v1 对比
    v1_fp = BASE_DIR / "output" / "lbc_history" / f"meta_signal_{args.cutoff}.csv"
    if v1_fp.exists():
        v1 = pd.read_csv(v1_fp, dtype={"code": str})
        v1["code"] = v1["code"].str.zfill(6)
        v1_top = set(v1.head(args.top_n)["code"].tolist())
        v2_top = set(df.head(args.top_n)["code"].tolist())
        common = v1_top & v2_top
        print(f"\n=== V1 vs V2 Top {args.top_n} ===")
        print(f"  重合: {len(common)}")
        print(f"  V2 新加入: {sorted(v2_top - v1_top)}")
        print(f"  V2 移除: {sorted(v1_top - v2_top)}")


if __name__ == "__main__":
    main()
