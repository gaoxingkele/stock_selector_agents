#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D 历史版本分桶对比 (3 年)

对比 LBC单独 / D1V1 / D1V2 / D1V3 / V4-mini 在不同分桶下的最优组合:
  - 历史市值 (PIT mv)
  - 历史 PE (PIT pe)
  - 概念板块 (concept density)
  - 行业 (sector co_hits)
  - 板块龙头 (sector_co_hits 高 + 个股市值最大)

输出: output/pipeline_d_versions_compare.md
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent

MV_BINS=[0,30,50,100,300,1000,1e5]; MV_L=["<30","30-50","50-100","100-300","300-1000",">1000"]
PE_BINS=[0,15,25,40,60,100,1e9]; PE_L=["亏损/PE<15","15-25","25-40","40-60","60-100",">100"]


def add_bins(df):
    df["mv_bin"] = pd.cut(df["mv_yi"], bins=MV_BINS, labels=MV_L, right=False)
    df["pe_bin"] = pd.cut(df["pe"], bins=PE_BINS, labels=PE_L, right=False)
    df["concept_bin"] = pd.cut(df["concept"], bins=[-1,0.05,0.15,0.30,1],
                                 labels=["弱<5%","中5-15%","强15-30%","超强>30%"])
    df["sector_bin"] = pd.cut(df["sector_co"], bins=[-1,2,5,15,1000],
                                labels=["孤立<2","中2-5","强5-15","行情>15"])
    return df


def metrics_table(top, by, label_col="label"):
    g = top.groupby(by, observed=True).agg(
        n=(label_col, "count"),
        hit=(label_col, "mean"),
        r5=("r5","mean"), r10=("r10","mean"), r20=("r20","mean"),
        dd=("max_dd","mean")).reset_index()
    g["hit_rate%"] = (g["hit"] * 100).round(1)
    return g[[by, "n", "hit_rate%", "r5", "r10", "r20", "dd"]].round(2)


def topN_per_date(df, score_col, top_n=20):
    df = df.sort_values(["date", score_col], ascending=[True, False])
    df["rank"] = df.groupby("date").cumcount() + 1
    return df[df["rank"] <= top_n].copy()


def main():
    print("[1/3] 加载 V4-mini 回测 (含 lbc_prob, sector_co, concept, etc.)")
    base = pd.read_csv(BASE / "output" / "v4_mini_backtest_36m.csv", dtype={"code": str})
    base["code"] = base["code"].str.zfill(6)

    # 加载 V3 元特征 + meta_v3 预测概率
    print("[2/3] 加载 V3 model & meta_v3_p")
    import pickle
    d = np.load(BASE / "output" / "meta_features_v3_36m.npz", allow_pickle=True)
    Xv3 = d["X"].astype(np.float32)
    dates = d["date"].astype(str)
    codes = np.array([str(c).zfill(6) for c in d["code"]])
    feat_v3 = list(d["feature_names"])

    with open(BASE / "output" / "meta_model.pkl", "rb") as f:
        v1 = pickle.load(f)
    with open(BASE / "output" / "meta_model_v2.pkl", "rb") as f:
        v2 = pickle.load(f)
    with open(BASE / "output" / "meta_model_v3.pkl", "rb") as f:
        v3 = pickle.load(f)

    # 预测各版本概率
    # V1 feature_names 用 xg_hit/db_hit/cl_hit/rs_hit/n_hits（无 _0d 后缀），等同于 V3 的 _0d
    V1_FEATURE_MAP = {"xg_hit":"xg_hit_0d","db_hit":"db_hit_0d","cl_hit":"cl_hit_0d",
                       "rs_hit":"rs_hit_0d","n_hits":"n_hits_0d"}
    v1_idx = [feat_v3.index(V1_FEATURE_MAP.get(f, f)) for f in v1["feature_names"]]
    v2_idx = [feat_v3.index(f) for f in v2["feature_names"]]
    v3_idx = v3["feature_idx_in_v3"]

    v1_p = v1["lgb"].predict(Xv3[:, v1_idx], num_threads=4)
    v2_p = v2["lgb"].predict(Xv3[:, v2_idx], num_threads=4)
    v3_p = v3["lgb"].predict(Xv3[:, v3_idx], num_threads=4)
    print(f"  V1 mean p={v1_p.mean():.4f}, V2={v2_p.mean():.4f}, V3={v3_p.mean():.4f}")

    # 拼到 base
    pred_df = pd.DataFrame({
        "code": codes.astype(str), "date": dates.astype(str),
        "v1_p": v1_p, "v2_p": v2_p, "v3_p": v3_p,
    })
    base["date"] = base["date"].astype(str)
    base["code"] = base["code"].astype(str).str.zfill(6)
    base = base.merge(pred_df, on=["date","code"], how="left")
    base = add_bins(base)

    print("[3/3] 各模型 Top 20 每日，按市值/PE/概念/行业分桶")
    versions = {
        "LBC_alone":   "lbc_prob",
        "V1_meta":     "v1_p",
        "V2_meta":     "v2_p",
        "V3_meta":     "v3_p",
        "V4_mini":     "v4_score",
    }

    out_md_lines = ["# Pipeline D 历史版本 × 分桶对比", "",
                     "对比 5 个版本（LBC单独 / D1V1 / D1V2 / D1V3 / V4-mini）",
                     "在 4 个维度（市值 / PE / 概念密度 / 行业共振）下的 Top 20 命中率与收益。", ""]

    print(f"\n=== 每个版本总体表现 (Top 20/日) ===")
    out_md_lines.append("## 各版本总体 Top 20 表现\n")
    out_md_lines.append("| 版本 | Top20 命中率 | r5 | r10 | r20 | max_dd |")
    out_md_lines.append("|---|---:|---:|---:|---:|---:|")
    for ver, score_col in versions.items():
        top = topN_per_date(base.dropna(subset=[score_col]), score_col, 20)
        hit = top.label.mean()*100
        r5 = top.r5.mean(); r10 = top.r10.mean(); r20 = top.r20.mean(); dd = top.max_dd.mean()
        line = f"| {ver:<10} | {hit:.1f}% | {r5:+.2f}% | {r10:+.2f}% | {r20:+.2f}% | {dd:+.2f}% |"
        print(line)
        out_md_lines.append(line)

    # 按维度分桶
    DIMS = [
        ("mv_bin", "市值分桶"),
        ("pe_bin", "PE 分桶"),
        ("concept_bin", "概念密度分桶"),
        ("sector_bin", "行业共振分桶"),
    ]
    for dim_col, dim_name in DIMS:
        out_md_lines.append(f"\n## {dim_name} (Top 20/日，命中率 %)\n")
        head = "| 版本 | " + " | ".join(MV_L if dim_col=="mv_bin" else
                                          PE_L if dim_col=="pe_bin" else
                                          ["弱<5%","中5-15%","强15-30%","超强>30%"] if dim_col=="concept_bin" else
                                          ["孤立<2","中2-5","强5-15","行情>15"]) + " |"
        out_md_lines.append(head)
        out_md_lines.append("|" + "---|" * (head.count("|")-1))

        print(f"\n=== {dim_name} (命中率 %) ===")
        for ver, score_col in versions.items():
            top = topN_per_date(base.dropna(subset=[score_col]), score_col, 20)
            grp = top.groupby(dim_col, observed=True)["label"].agg(["count","mean"]).reset_index()
            grp["mean"] = (grp["mean"] * 100).round(1)
            row = f"| {ver:<10} | "
            for cat in (MV_L if dim_col=="mv_bin" else
                        PE_L if dim_col=="pe_bin" else
                        ["弱<5%","中5-15%","强15-30%","超强>30%"] if dim_col=="concept_bin" else
                        ["孤立<2","中2-5","强5-15","行情>15"]):
                rec = grp[grp[dim_col] == cat]
                if len(rec) > 0:
                    row += f"{rec.iloc[0]['mean']:.1f} | "
                else:
                    row += "- | "
            print(row)
            out_md_lines.append(row)

        # r20 收益版
        out_md_lines.append(f"\n### {dim_name} (r20 平均收益 %)\n")
        out_md_lines.append(head)
        out_md_lines.append("|" + "---|" * (head.count("|")-1))
        for ver, score_col in versions.items():
            top = topN_per_date(base.dropna(subset=[score_col]), score_col, 20)
            grp = top.groupby(dim_col, observed=True)["r20"].mean().reset_index()
            row = f"| {ver:<10} | "
            for cat in (MV_L if dim_col=="mv_bin" else
                        PE_L if dim_col=="pe_bin" else
                        ["弱<5%","中5-15%","强15-30%","超强>30%"] if dim_col=="concept_bin" else
                        ["孤立<2","中2-5","强5-15","行情>15"]):
                rec = grp[grp[dim_col] == cat]
                if len(rec) > 0:
                    row += f"{rec.iloc[0]['r20']:+.2f} | "
                else:
                    row += "- | "
            out_md_lines.append(row)

    # 跨行业龙头分析（行业内市值最大）
    out_md_lines.append(f"\n## 跨行业龙头分析\n")
    out_md_lines.append("逻辑: 在每个 (date, sector) 组里取市值最大的票视为'龙头'，")
    out_md_lines.append("看 V4-mini Top 20 中龙头票占比 + 龙头 vs 非龙头表现差异。\n")

    # 简化：取该日 Top 20 中市值排前 5 的
    top_v4 = topN_per_date(base.dropna(subset=["v4_score"]), "v4_score", 20)
    top_v4["mv_rank"] = top_v4.groupby("date")["mv_yi"].rank(ascending=False, method="min")
    top_v4["leader"] = (top_v4["mv_rank"] <= 5).astype(int)

    leaders = top_v4[top_v4["leader"] == 1]
    nonleaders = top_v4[top_v4["leader"] == 0]
    out_md_lines.append("| 类型 | n | 命中率 | r5 | r10 | r20 | max_dd |")
    out_md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, sub in [("龙头(每日 mv 前5)", leaders), ("非龙头", nonleaders)]:
        if len(sub) == 0: continue
        hit = sub.label.mean()*100
        out_md_lines.append(f"| {label} | {len(sub)} | {hit:.1f}% | "
                              f"{sub.r5.mean():+.2f}% | {sub.r10.mean():+.2f}% | "
                              f"{sub.r20.mean():+.2f}% | {sub.max_dd.mean():+.2f}% |")
        print(f"  {label}: hit={hit:.1f}% r20={sub.r20.mean():+.2f}%")

    out_fp = BASE / "output" / "pipeline_d_versions_compare.md"
    out_fp.write_text("\n".join(out_md_lines), encoding="utf-8")
    print(f"\n→ {out_fp}")


if __name__ == "__main__":
    main()
