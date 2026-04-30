#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Meta V3 (M4: 14 维，含 sector + concept + real_mf) 实盘推理

注意：实盘推理时 sector/concept/real_mf 需要从对应数据源即时计算
"""
import argparse
import os, sys, io
import pickle
import time
from pathlib import Path
from datetime import datetime, timedelta

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
if sys.stdout.encoding != 'utf-8':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass

from collections import defaultdict
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()

    print(f"[Meta V3] 推理 {args.cutoff}")

    # 加载 LBC 候选
    lbc_fp = BASE_DIR / "output" / "lbc_history" / f"lbc_signal_{args.cutoff}.csv"
    lbc_df = pd.read_csv(lbc_fp, dtype={"code": str})
    lbc_df["code"] = lbc_df["code"].str.zfill(6)
    pool_codes = set(lbc_df["code"].tolist())
    print(f"  LBC 候选: {len(lbc_df)}")

    # 加载 V3_60m 模型 (5y 训练; 5y Top 20 命中 18.5% > V3_36m 17.5% > V4-mini 13.3%)
    with open(BASE_DIR / "output" / "meta_model_v3_60m.pkl", "rb") as f:
        meta = pickle.load(f)
    model = meta["lgb"]
    feats = meta["feature_names"]
    print(f"  V3 model {len(feats)} 维: {feats}")

    # 加载 4 方法的 5d 命中（基于 5 年 labels parquet 直接查）
    method_dates = {}  # method -> dict[code -> sorted dates]
    for name, fp_name in [
        ("xg", "xg_bull_labels_60m.parquet"),
        ("db", "double_bottom_labels_60m.parquet"),
        ("cl", "chanlun_labels_60m.parquet"),
        ("rs", "right_side_labels_60m.parquet"),
    ]:
        fp = BASE_DIR / "output" / fp_name
        if not fp.exists():
            method_dates[name] = {}; continue
        df = pd.read_parquet(fp)
        df["code"] = df["code"].astype(str).str.zfill(6)
        df["date"] = df["date"].astype(str)
        method_dates[name] = {c: pd.to_datetime(g["date"], format="%Y%m%d").sort_values().values
                              for c, g in df.groupby("code")}
    print(f"  方法 dict 加载完成")

    # 当日触发集合 (用 04-24 当日的 signal CSV)
    method_today = {}
    for name, fp_name in [
        ("xg", "signal_xgbull"),
        ("db", "precursor_dblbtm"),
        ("cl", "precursor_chanlun"),
        ("rs", "signal_rightside"),
    ]:
        fp = BASE_DIR / "output" / "lbc_history" / f"{fp_name}_{args.cutoff}.csv"
        if fp.exists():
            df = pd.read_csv(fp, dtype={"code": str})
            method_today[name] = set(df["code"].astype(str).str.zfill(6).tolist())
        else:
            method_today[name] = set()

    # 行业 / 概念
    basic = pd.read_csv(BASE_DIR / "output" / "stock_basic_industry.csv", dtype={"symbol": str})
    basic["code"] = basic["symbol"].str.zfill(6)
    code_ind = dict(zip(basic["code"], basic["industry"].fillna("")))

    cm = pd.read_parquet(BASE_DIR / "output" / "concept_members.parquet")
    cm["code"] = cm["code6"].str.zfill(6)
    BLACKLIST = {"标普道琼斯A股","深股通","沪股通","MSCI概念","转融券标的",
                  "融资标的股","融券标的股","QFII重仓","机构重仓","大宗交易",
                  "百元股","破净股","新晋成份股","AH股"}
    cm = cm[~cm["concept_name"].isin(BLACKLIST)]
    code_concepts = cm.groupby("code")["concept_id"].apply(set).to_dict()
    concept_size = cm.groupby("concept_id")["code"].nunique().to_dict()

    # 真实 moneyflow 的 5d 累计
    print(f"  加载 moneyflow rolling")
    mf = pd.read_parquet(BASE_DIR / "output" / "moneyflow_history_36m.parquet")
    mf["date"] = mf["trade_date"].astype(str)
    mf["code"] = mf["code"].astype(str).str.zfill(6)
    mf = mf.sort_values(["code","date"]).reset_index(drop=True)
    mf["mf_5d_sum"] = mf.groupby("code")["main_net"].transform(
        lambda x: x.rolling(5, min_periods=1).sum())
    mf["mf_20d_abs"] = mf.groupby("code")["main_net"].transform(
        lambda x: x.abs().rolling(20, min_periods=5).sum())
    mf["real_mf_score"] = (mf["mf_5d_sum"] / (mf["mf_20d_abs"] + 100)).clip(-2, 2)
    mf_lookup = dict(zip(zip(mf["date"], mf["code"]), mf["real_mf_score"]))

    # 计算每只候选的 V3 输入
    cutoff_dt = pd.to_datetime(args.cutoff, format="%Y%m%d")
    pd_5d = pd.Timedelta(days=8)

    # 当日所有方法命中股 (用于 sector / concept 共振)
    all_today_hits = (method_today["xg"] | method_today["db"]
                      | method_today["cl"] | method_today["rs"])
    today_by_industry = defaultdict(set)
    today_by_concept = defaultdict(set)
    for c in all_today_hits:
        ind = code_ind.get(c, "")
        if ind: today_by_industry[ind].add(c)
        for ci in code_concepts.get(c, ()):
            today_by_concept[ci].add(c)

    rows = []
    for _, r in lbc_df.iterrows():
        c = r["code"]
        # 5d binary
        d_0 = {n: (1 if c in method_today[n] else 0) for n in ("xg","db","cl","rs")}
        # ±5d 看历史 dates
        d_5 = {}
        for n in ("xg","db","cl","rs"):
            arr = method_dates[n].get(c)
            if arr is None or len(arr) == 0:
                d_5[n] = 0
            else:
                mask = (arr >= cutoff_dt - pd_5d) & (arr <= cutoff_dt + pd_5d)
                d_5[n] = 1 if mask.any() else 0
        n_0 = sum(d_0.values()); n_5 = sum(d_5.values())
        # sector
        ind = code_ind.get(c, "")
        sector_co = len(today_by_industry.get(ind, set()) - {c}) if ind else 0
        # concept density (max)
        my_cs = code_concepts.get(c, set())
        best_density = 0.0
        for ci in my_cs:
            size = concept_size.get(ci, 0)
            if size < 5 or size > 500: continue
            hits = today_by_concept.get(ci, set())
            density = len(hits - {c}) / size
            if density > best_density:
                best_density = density
        # real_mf
        rmf = mf_lookup.get((args.cutoff, c), 0.0)

        # 14 维特征
        feat = [
            float(r["p"]),
            d_0["xg"], d_0["db"], d_0["cl"], d_0["rs"], n_0,
            d_5["xg"], d_5["db"], d_5["cl"], d_5["rs"], n_5,
            sector_co, best_density, rmf,
        ]
        meta_p = float(model.predict(np.array(feat).reshape(1, -1))[0])
        rows.append({"code": c, "name": r.get("name", ""),
                     "rec_close": float(r["rec_close"]),
                     "lbc_p": float(r["p"]),
                     "n0d": n_0, "n5d": n_5,
                     "sector_co": sector_co,
                     "concept_density": round(best_density, 3),
                     "real_mf": round(rmf, 4),
                     "meta_v3_p": meta_p})

    df = pd.DataFrame(rows).sort_values("meta_v3_p", ascending=False)
    out_fp = BASE_DIR / "output" / "lbc_history" / f"meta_v3_signal_{args.cutoff}.csv"
    df.to_csv(out_fp, index=False, encoding="utf-8-sig")
    print(f"\n→ {out_fp}")

    print(f"\n=== Meta V3 Top {args.top_n} ===")
    print(df.head(args.top_n).to_string(index=False))

    # 与 V2 比较
    v2_fp = BASE_DIR / "output" / "lbc_history" / f"meta_v2_signal_{args.cutoff}.csv"
    if v2_fp.exists():
        v2 = pd.read_csv(v2_fp, dtype={"code": str})
        v2["code"] = v2["code"].str.zfill(6)
        v2_top = set(v2.head(args.top_n)["code"])
        v3_top = set(df.head(args.top_n)["code"])
        print(f"\n=== V2 vs V3 Top {args.top_n} ===")
        print(f"  重合: {len(v2_top & v3_top)}")
        print(f"  V3 新加入: {sorted(v3_top - v2_top)}")
        print(f"  V3 移除:   {sorted(v2_top - v3_top)}")


if __name__ == "__main__":
    main()
