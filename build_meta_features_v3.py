#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D2.5 任务 A2 + A3 + A4 - Meta V3 (15 维)

在 V2 12 维基础上 + 3 维:
  13. sector_co_hits_5d  - 同行业 ±5d 内被任一方法命中的其他股数
  14. concept_max_density - 同概念中该股属于"最热"概念的密度
  15. real_mf_score      - 真实主力 5d 累计净流入 / 该股 20d |流入|

输出: output/meta_features_v3_36m.npz
"""
import sys, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE_DIR = Path(__file__).parent


def main():
    print("[1/7] 加载 V2 元特征 + 元数据")
    d = np.load(BASE_DIR / "output" / "meta_features_v2_36m.npz", allow_pickle=True)
    X_v2 = d["X"].astype(np.float32)
    y = d["y"].astype(np.int8)
    dates = d["date"].astype(str)
    codes = np.array([str(c).zfill(6) for c in d["code"]])
    feat_v2 = list(d["feature_names"])
    N = len(y)
    print(f"  N={N}, V2 dim={X_v2.shape[1]}")

    print("\n[2/7] 加载行业映射")
    basic = pd.read_csv(BASE_DIR / "output" / "stock_basic_industry.csv", dtype={"symbol": str})
    basic["code"] = basic["symbol"].str.zfill(6)
    code_ind = dict(zip(basic["code"], basic["industry"].fillna("")))
    print(f"  {len(code_ind)} 股 / {basic.industry.nunique()} 行业")

    print("\n[3/7] 加载概念-股映射")
    cm = pd.read_parquet(BASE_DIR / "output" / "concept_members.parquet")
    cm["code"] = cm["code6"].str.zfill(6)
    BLACKLIST = {"标普道琼斯A股","深股通","沪股通","MSCI概念","转融券标的",
                  "融资标的股","融券标的股","QFII重仓","机构重仓","大宗交易",
                  "百元股","破净股","新晋成份股","AH股"}
    cm = cm[~cm["concept_name"].isin(BLACKLIST)]
    code_concepts = cm.groupby("code")["concept_id"].apply(set).to_dict()
    concept_size = cm.groupby("concept_id")["code"].nunique().to_dict()
    print(f"  {len(code_concepts)} 股 / {cm.concept_id.nunique()} 概念（剔除黑名单）")

    print("\n[4/7] 加载 4 方法触发记录")
    all_hits = []
    for name, fp_name in [
        ("xg", "xg_bull_labels_60m.parquet"),
        ("db", "double_bottom_labels_60m.parquet"),
        ("cl", "chanlun_labels_60m.parquet"),
        ("rs", "right_side_labels_60m.parquet"),
    ]:
        fp = BASE_DIR / "output" / fp_name
        if not fp.exists(): continue
        df = pd.read_parquet(fp)
        df = df[["date","code"]].copy()
        df["code"] = df["code"].astype(str).str.zfill(6)
        df["date"] = df["date"].astype(str)
        df["method"] = name
        all_hits.append(df)
    all_hits_df = pd.concat(all_hits, ignore_index=True).drop_duplicates(["date","code","method"])
    all_hits_df["industry"] = all_hits_df["code"].map(code_ind).fillna("")
    print(f"  {len(all_hits_df)} 条 (date, code, method)")

    print("\n[5/7] 构建按日的 ±5d 行业/概念命中索引")
    t0 = time.time()
    # Per day, set of (industry, code) and (concept_id, code)
    hits_by_day_ind = defaultdict(lambda: defaultdict(set))   # date -> ind -> set(codes)
    hits_by_day_con = defaultdict(lambda: defaultdict(set))   # date -> concept_id -> set(codes)

    for _, r in all_hits_df.iterrows():
        d_ = r["date"]; c = r["code"]; ind = r["industry"]
        if ind:
            hits_by_day_ind[d_][ind].add(c)
        for ci in code_concepts.get(c, ()):
            hits_by_day_con[d_][ci].add(c)
    print(f"  日索引构建完成 {time.time()-t0:.1f}s")

    # ±5d 累积（只对 LBC 出现的日期做）
    all_lbc_dates = sorted(set(dates.tolist()))
    print(f"  LBC 日期数 {len(all_lbc_dates)}")
    # 也需要其他 method 日期来做窗口聚合
    all_method_dates = sorted(set(all_hits_df["date"].tolist()) | set(all_lbc_dates))
    md_idx = {d: i for i, d in enumerate(all_method_dates)}

    # 对每个 LBC 日期 d, 累积窗口 [d-5d, d+5d] 的命中
    hits_5d_ind = {}   # date -> dict[ind -> set]
    hits_5d_con = {}   # date -> dict[concept -> set]
    pd_5d = pd.Timedelta(days=8)
    dt_method = pd.to_datetime(all_method_dates, format="%Y%m%d")
    for d_ in all_lbc_dates:
        d_dt = pd.to_datetime(d_, format="%Y%m%d")
        # 窗口内的方法日期
        mask = (dt_method >= d_dt - pd_5d) & (dt_method <= d_dt + pd_5d)
        window_days = [all_method_dates[i] for i in np.where(mask)[0]]
        ind_acc = defaultdict(set); con_acc = defaultdict(set)
        for wd in window_days:
            for ind, cs in hits_by_day_ind.get(wd, {}).items():
                ind_acc[ind].update(cs)
            for ci, cs in hits_by_day_con.get(wd, {}).items():
                con_acc[ci].update(cs)
        hits_5d_ind[d_] = dict(ind_acc)
        hits_5d_con[d_] = dict(con_acc)
    print(f"  ±5d 累积完成 {time.time()-t0:.1f}s")

    print("\n[6/7] 加载真实历史 moneyflow + 计算每股 rolling 指标")
    t0 = time.time()
    mf = pd.read_parquet(BASE_DIR / "output" / "moneyflow_history_36m.parquet")
    mf["date"] = mf["trade_date"].astype(str)
    mf["code"] = mf["code"].astype(str).str.zfill(6)
    mf = mf.sort_values(["code","date"]).reset_index(drop=True)
    print(f"  {len(mf)} 行")

    # 每股 rolling 5d 主力净流入 + 20d |流入| 累计
    mf["mf_5d_sum"] = mf.groupby("code")["main_net"].transform(
        lambda x: x.rolling(5, min_periods=1).sum())
    mf["mf_20d_abs"] = mf.groupby("code")["main_net"].transform(
        lambda x: x.abs().rolling(20, min_periods=5).sum())
    mf["real_mf_score"] = (mf["mf_5d_sum"] / (mf["mf_20d_abs"] + 100)).clip(-2, 2)
    mf_lookup = dict(zip(zip(mf["date"], mf["code"]), mf["real_mf_score"]))
    print(f"  rolling 计算完成 {time.time()-t0:.1f}s")

    print("\n[7/7] 对每个 LBC 样本计算 3 维新特征")
    t0 = time.time()
    sector_co_hits = np.zeros(N, dtype=np.float32)
    concept_max_density = np.zeros(N, dtype=np.float32)
    real_mf = np.zeros(N, dtype=np.float32)

    for i in range(N):
        c = codes[i]; d_ = dates[i]
        # sector
        ind = code_ind.get(c, "")
        if ind:
            hits = hits_5d_ind.get(d_, {}).get(ind, set())
            sector_co_hits[i] = len(hits - {c})
        # concept density (max across the stock's concepts)
        my_cs = code_concepts.get(c, set())
        if my_cs:
            con_window = hits_5d_con.get(d_, {})
            best = 0.0
            for ci in my_cs:
                size = concept_size.get(ci, 0)
                if size < 5 or size > 500: continue
                hits = con_window.get(ci, set())
                density = (len(hits - {c})) / size
                if density > best:
                    best = density
            concept_max_density[i] = best
        # real_mf
        real_mf[i] = mf_lookup.get((d_, c), 0.0)
        if (i+1) % 200000 == 0:
            print(f"  {i+1}/{N}  耗时 {time.time()-t0:.1f}s")
    print(f"  完成 {time.time()-t0:.1f}s")

    # 拼 V3
    X_new = np.column_stack([sector_co_hits, concept_max_density, real_mf]).astype(np.float32)
    X_v3 = np.column_stack([X_v2, X_new])
    feat_v3 = feat_v2 + ["sector_co_hits_5d", "concept_max_density", "real_mf_score"]
    print(f"\n[结果] V3 X shape = {X_v3.shape}, 特征数 = {len(feat_v3)}")

    # 统计
    print(f"\n  新特征统计 (在 LBC 正样本中):")
    pos = y == 1
    for col, vals in [("sector_co_hits_5d", sector_co_hits),
                       ("concept_max_density", concept_max_density),
                       ("real_mf_score", real_mf)]:
        print(f"    {col}: mean={vals[pos].mean():.4f}, "
              f"全样本 mean={vals.mean():.4f}, 正/全 比={vals[pos].mean()/(vals.mean()+1e-9):.2f}")

    out = BASE_DIR / "output" / "meta_features_v3_36m.npz"
    np.savez_compressed(out,
        X=X_v3, y=y, code=codes, date=dates,
        feature_names=np.array(feat_v3))
    print(f"\n→ {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
