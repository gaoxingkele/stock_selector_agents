#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D 5y (60m) 历史版本 × 分桶对比

对比 LBC单独 / V1 / V2(36m) / V2(60m) / V3(36m) / V3(60m) / V4-mini(60m)
在以下分桶下的 Top 20/日 表现:
  - 历史市值 (PIT mv)
  - 历史 PE (PIT pe)
  - 概念板块 (concept density)
  - 行业 (sector co_hits)
  - 跨行业龙头 (mv 排名前 5)

输出: output/pipeline_d_versions_60m_compare.md
"""
import sys
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent

MV_BINS=[0,30,50,100,300,1000,1e5]; MV_L=["<30","30-50","50-100","100-300","300-1000",">1000"]
PE_BINS=[0,15,25,40,60,100,1e9]; PE_L=["亏损/PE<15","15-25","25-40","40-60","60-100",">100"]
CONCEPT_L=["弱<5%","中5-15%","强15-30%","超强>30%"]
SECTOR_L=["孤立<2","中2-5","强5-15","行情>15"]


def add_bins(df):
    df["mv_bin"] = pd.cut(df["mv_yi"], bins=MV_BINS, labels=MV_L, right=False)
    df["pe_bin"] = pd.cut(df["pe"], bins=PE_BINS, labels=PE_L, right=False)
    df["concept_bin"] = pd.cut(df["concept"], bins=[-1,0.05,0.15,0.30,1], labels=CONCEPT_L)
    df["sector_bin"] = pd.cut(df["sector_co"], bins=[-1,2,5,15,1000], labels=SECTOR_L)
    return df


def topN_per_date(df, score_col, top_n=20):
    df = df.sort_values(["date", score_col], ascending=[True, False])
    df["rank"] = df.groupby("date").cumcount() + 1
    return df[df["rank"] <= top_n].copy()


def main():
    print("[1/4] 加载 V4-mini 60m 回测 (含分数 + mv/PE/concept/sector + label/r5/r10/r20)")
    base = pd.read_csv(BASE / "output" / "v4_mini_backtest_60m.csv", dtype={"code": str})
    base["code"] = base["code"].str.zfill(6)
    base["date"] = base["date"].astype(str)
    print(f"  {len(base)} 行, 日期 {base.date.min()}..{base.date.max()}")

    print("[2/4] 加载 V3 60m 元特征 (用于对所有元模型预测)")
    d = np.load(BASE / "output" / "meta_features_v3_60m.npz", allow_pickle=True)
    Xv3 = d["X"].astype(np.float32)
    dates = d["date"].astype(str)
    codes = np.array([str(c).zfill(6) for c in d["code"]])
    feat_v3 = list(d["feature_names"])
    print(f"  V3 60m: N={len(dates)} dim={Xv3.shape[1]} feats={feat_v3}")

    print("[3/4] 加载所有元模型")
    with open(BASE / "output" / "meta_model.pkl", "rb") as f:
        v1 = pickle.load(f)
    with open(BASE / "output" / "meta_model_v2.pkl", "rb") as f:
        v2_36 = pickle.load(f)
    with open(BASE / "output" / "meta_model_v2_60m.pkl", "rb") as f:
        v2_60 = pickle.load(f)
    with open(BASE / "output" / "meta_model_v3.pkl", "rb") as f:
        v3_36 = pickle.load(f)
    with open(BASE / "output" / "meta_model_v3_60m.pkl", "rb") as f:
        v3_60 = pickle.load(f)

    # V1 feature mapping (no _0d suffix)
    V1_MAP = {"xg_hit":"xg_hit_0d","db_hit":"db_hit_0d","cl_hit":"cl_hit_0d",
              "rs_hit":"rs_hit_0d","n_hits":"n_hits_0d"}
    v1_idx = [feat_v3.index(V1_MAP.get(f, f)) for f in v1["feature_names"]]
    v2_36_idx = [feat_v3.index(f) for f in v2_36["feature_names"]]
    v2_60_idx = [feat_v3.index(f) for f in v2_60["feature_names"]]
    v3_36_idx = v3_36["feature_idx_in_v3"]
    v3_60_idx = v3_60["feature_idx_in_v3"]

    print("  → 5 模型预测中...")
    v1_p    = v1["lgb"].predict(Xv3[:, v1_idx], num_threads=4)
    v2_36_p = v2_36["lgb"].predict(Xv3[:, v2_36_idx], num_threads=4)
    v2_60_p = v2_60["lgb"].predict(Xv3[:, v2_60_idx], num_threads=4)
    v3_36_p = v3_36["lgb"].predict(Xv3[:, v3_36_idx], num_threads=4)
    v3_60_p = v3_60["lgb"].predict(Xv3[:, v3_60_idx], num_threads=4)
    print(f"  mean p: V1={v1_p.mean():.4f} V2-36={v2_36_p.mean():.4f} "
          f"V2-60={v2_60_p.mean():.4f} V3-36={v3_36_p.mean():.4f} V3-60={v3_60_p.mean():.4f}")

    pred_df = pd.DataFrame({
        "code": codes, "date": dates,
        "v1_p": v1_p,
        "v2_36_p": v2_36_p, "v2_60_p": v2_60_p,
        "v3_36_p": v3_36_p, "v3_60_p": v3_60_p,
    })
    base = base.merge(pred_df, on=["date","code"], how="left")
    base = add_bins(base)
    print(f"  合并后 {len(base)} 行 (V4-mini 已 PIT/ST 过滤)")

    print("[4/4] 各模型 Top 20 每日 + 多维度分桶分析")
    versions = {
        "LBC_alone":   "lbc_prob",
        "V1_meta":     "v1_p",
        "V2_36m":      "v2_36_p",
        "V2_60m":      "v2_60_p",
        "V3_36m":      "v3_36_p",
        "V3_60m":      "v3_60_p",
        "V4_mini_60m": "v4_score",
    }

    md = ["# Pipeline D 5y (60m) 历史版本 × 分桶对比", "",
          "对比 7 个版本 (LBC单独/D1/V2-36/V2-60/V3-36/V3-60/V4-mini 60m)",
          "在 4 维度 (市值/PE/概念/行业) + 跨行业龙头下的 Top 20/日 表现。",
          f"\n**数据**: {base.date.min()} ~ {base.date.max()}, "
          f"{base.date.nunique()} 个交易日, V4-mini 评分池 {len(base)} 行", ""]

    print(f"\n=== 各版本总体 Top 20/日 ===")
    md.append("## 各版本总体 Top 20 表现\n")
    md.append("| 版本 | n | 命中率 | r5 | r10 | r20 | max_dd |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for ver, col in versions.items():
        top = topN_per_date(base.dropna(subset=[col]), col, 20)
        hit = top.label.mean() * 100
        line = (f"| {ver:<11} | {len(top)} | {hit:.1f}% | "
                f"{top.r5.mean():+.2f}% | {top.r10.mean():+.2f}% | "
                f"{top.r20.mean():+.2f}% | {top.max_dd.mean():+.2f}% |")
        print(line)
        md.append(line)

    # 4 维度分桶
    DIMS = [
        ("mv_bin",      "市值分桶",     MV_L),
        ("pe_bin",      "PE 分桶",      PE_L),
        ("concept_bin", "概念密度分桶", CONCEPT_L),
        ("sector_bin",  "行业共振分桶", SECTOR_L),
    ]
    for dim_col, dim_name, cats in DIMS:
        md.append(f"\n## {dim_name} (Top 20/日, 命中率 %)\n")
        head = "| 版本 | " + " | ".join(cats) + " |"
        md.append(head)
        md.append("|" + "---|" * (head.count("|")-1))

        print(f"\n=== {dim_name} 命中率 ===")
        for ver, col in versions.items():
            top = topN_per_date(base.dropna(subset=[col]), col, 20)
            grp = top.groupby(dim_col, observed=True)["label"].agg(["count","mean"]).reset_index()
            grp["mean"] = (grp["mean"] * 100).round(1)
            row = f"| {ver:<11} | "
            for cat in cats:
                rec = grp[grp[dim_col] == cat]
                row += f"{rec.iloc[0]['mean']:.1f} | " if len(rec)>0 else "- | "
            print(row)
            md.append(row)

        md.append(f"\n### {dim_name} (r20 平均收益 %)\n")
        md.append(head)
        md.append("|" + "---|" * (head.count("|")-1))
        for ver, col in versions.items():
            top = topN_per_date(base.dropna(subset=[col]), col, 20)
            grp = top.groupby(dim_col, observed=True)["r20"].mean().reset_index()
            row = f"| {ver:<11} | "
            for cat in cats:
                rec = grp[grp[dim_col] == cat]
                row += f"{rec.iloc[0]['r20']:+.2f} | " if len(rec)>0 else "- | "
            md.append(row)

    # 跨行业龙头分析: 每日 mv 排名前 5
    md.append("\n## 跨行业龙头 vs 非龙头 (Top 20 中 mv 前 5)\n")
    md.append("逻辑: 在每日 V4-mini Top 20 内, 取 mv 排名前 5 视为'龙头', 其余为'非龙头'.\n")
    md.append("| 类型 | n | 命中率 | r5 | r10 | r20 | max_dd |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")

    print(f"\n=== 跨行业龙头分析 ===")
    for ver, col in versions.items():
        top = topN_per_date(base.dropna(subset=[col]), col, 20)
        top_mv = top.dropna(subset=["mv_yi"]).copy()
        if len(top_mv) == 0: continue
        top_mv["mv_rank"] = top_mv.groupby("date")["mv_yi"].rank(ascending=False, method="min")
        leader = top_mv[top_mv["mv_rank"] <= 5]
        if len(leader) == 0: continue
        nonl = top_mv[top_mv["mv_rank"] > 5]
        md.append(f"| {ver} - 龙头 | {len(leader)} | {leader.label.mean()*100:.1f}% | "
                  f"{leader.r5.mean():+.2f}% | {leader.r10.mean():+.2f}% | "
                  f"{leader.r20.mean():+.2f}% | {leader.max_dd.mean():+.2f}% |")
        md.append(f"| {ver} - 非龙头 | {len(nonl)} | {nonl.label.mean()*100:.1f}% | "
                  f"{nonl.r5.mean():+.2f}% | {nonl.r10.mean():+.2f}% | "
                  f"{nonl.r20.mean():+.2f}% | {nonl.max_dd.mean():+.2f}% |")
        print(f"  {ver}: 龙头 hit={leader.label.mean()*100:.1f}% r20={leader.r20.mean():+.2f}% / "
              f"非龙头 hit={nonl.label.mean()*100:.1f}% r20={nonl.r20.mean():+.2f}%")

    out = BASE / "output" / "pipeline_d_versions_60m_compare.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
