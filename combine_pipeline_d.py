#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D 综合融合 — D1 Meta + D2 Sector + D3 Reverse-LBC + 资金流

四阶段漏斗:
  Stage 1: D3 硬否决（risk_p >= val_top1 → 直接 SKIP）
  Stage 2: D1 Meta 排序（meta_p >= 0.3 入池）
  Stage 3: 加分（D2 板块 + 资金流）+ 软扣分（D3 软风险）
  Stage 4: 分档输出 (S+/A/B/C/D-veto)
"""
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE_DIR = Path(__file__).parent

# 风险阈值（来自 D3 训练保存）
VAL_TOP1_RISK = 0.895122    # 硬否决
VAL_TOP5_RISK = 0.771053    # 软扣分


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()

    out_dir = BASE_DIR / "output" / "lbc_history"

    # 加载四个模块输出 — 优先 v2 Meta，回退 v1
    meta_v2_fp = out_dir / f"meta_v2_signal_{args.cutoff}.csv"
    meta_v1_fp = out_dir / f"meta_signal_{args.cutoff}.csv"
    if meta_v2_fp.exists():
        print(f"[加载] D1 Meta V2 ({meta_v2_fp.name})")
        meta = pd.read_csv(meta_v2_fp, dtype={"code": str})
        meta["code"] = meta["code"].str.zfill(6)
        # 用 meta_v2_p 作为 meta_p
        meta = meta.rename(columns={"meta_v2_p": "meta_p"})
        meta["meta_version"] = "v2_M2_5d"
        # 只保留必要列
        keep_cols = ["code", "name", "rec_close", "lbc_p", "meta_p", "n0d", "n5d", "meta_version"]
        meta = meta[[c for c in keep_cols if c in meta.columns]]
        # 兼容 v1 字段
        meta["n_hits"] = meta.get("n5d", meta.get("n0d", 0))
        meta["xg"] = 0; meta["db"] = 0; meta["cl"] = 0; meta["rs"] = 0
    else:
        print(f"[加载] D1 Meta V1 ({meta_v1_fp.name})")
        meta = pd.read_csv(meta_v1_fp, dtype={"code": str})
        meta["code"] = meta["code"].str.zfill(6)
        meta["meta_version"] = "v1"
    print(f"  {len(meta)} 候选")

    print(f"[加载] D2 板块共振")
    sec = pd.read_csv(out_dir / f"sector_overlay_{args.cutoff}.csv", dtype={"code": str})
    sec["code"] = sec["code"].str.zfill(6)

    print(f"[加载] D3 反向 LBC 风险")
    risk = pd.read_csv(out_dir / f"reverse_lbc_signals_{args.cutoff}.csv", dtype={"code": str})
    risk["code"] = risk["code"].str.zfill(6)

    print(f"[加载] 资金流分")
    mf = pd.read_csv(BASE_DIR / "output" / "moneyflow_grids" / "_score.csv", dtype={"code": str})
    mf["code"] = mf["code"].str.zfill(6)

    # 合并
    df = meta.merge(
        sec[["code", "industry", "sector_n", "sector_resonance_score"]],
        on="code", how="left"
    ).merge(
        risk[["code", "risk_p", "veto_top1", "veto_top5"]],
        on="code", how="left"
    ).merge(
        mf[["code", "score"]].rename(columns={"score": "mf_score"}),
        on="code", how="left"
    )

    # 缺失填充
    df["sector_n"] = df["sector_n"].fillna(1)
    df["sector_resonance_score"] = df["sector_resonance_score"].fillna(0)
    df["risk_p"] = df["risk_p"].fillna(0.5)
    df["veto_top1"] = df["veto_top1"].fillna(False)
    df["veto_top5"] = df["veto_top5"].fillna(False)
    df["mf_score"] = df["mf_score"].fillna(15)  # 中性默认

    # ── Stage 1: D3 硬否决 ──
    df["hard_veto"] = df["veto_top1"]

    # ── Stage 2: D1 Meta 阈值 ──
    df["meta_pass"] = df["meta_p"] >= 0.3

    # ── Stage 3: 综合分 ──
    # 正向加分: meta×100 + sector×0.3 + mf×0.5
    # 负向扣分: risk_p > 0.5 时按 (risk_p-0.5)*50 扣
    risk_penalty = np.where(df["risk_p"] > 0.5,
                              (df["risk_p"] - 0.5) * 50,
                              0)
    df["risk_penalty"] = risk_penalty.round(2)

    df["final_score"] = (
        df["meta_p"] * 100
        + df["sector_resonance_score"] * 0.3
        + df["mf_score"] * 0.5
        - df["risk_penalty"]
    ).round(2)

    # ── Stage 4: 分档 ──
    def classify(r):
        if r["hard_veto"]:
            return "X-veto"  # 硬否决
        if not r["meta_pass"]:
            return "X-low"
        if r["veto_top5"]:
            base_tier = "?"
            if   r["final_score"] >= 100: base_tier = "B"   # 最多到 B
            elif r["final_score"] >= 80:  base_tier = "C"
            else: base_tier = "D"
            return base_tier + "*"  # 加 * 表示有软风险
        # 无风险路径
        if r["final_score"] >= 130: return "S+"
        if r["final_score"] >= 110: return "A"
        if r["final_score"] >= 90:  return "B"
        if r["final_score"] >= 70:  return "C"
        return "D"

    df["tier"] = df.apply(classify, axis=1)

    df = df.sort_values("final_score", ascending=False)

    # 输出
    out_csv = out_dir / f"pipeline_d_combined_{args.cutoff}.csv"
    cols_save = ["code","name","industry","tier","final_score","meta_version",
                 "meta_p","n_hits","sector_resonance_score","mf_score",
                 "risk_p","risk_penalty","veto_top1","veto_top5",
                 "lbc_p","xg","db","cl","rs"]
    df[[c for c in cols_save if c in df.columns]].to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n→ {out_csv}")

    # 控制台显示
    print(f"\n=== 分档统计 ===")
    print(df["tier"].value_counts().sort_index().to_string())

    print(f"\n=== Top 20 综合最强 ===")
    cols_show = ["code","name","industry","tier","final_score",
                  "meta_p","n_hits","sector_resonance_score","mf_score","risk_p"]
    print(df.head(args.top_n)[cols_show].to_string(index=False))

    print(f"\n=== D3 硬否决（被排除的）===")
    veto = df[df["tier"] == "X-veto"][["code","name","industry","meta_p","risk_p","mf_score"]]
    print(f"共 {len(veto)} 只")
    if len(veto) > 0:
        print(veto.head(10).to_string(index=False))

    print(f"\n=== Meta 高分但被 D3 软风险降级 (tier 带 *) ===")
    soft = df[df["tier"].astype(str).str.endswith("*")][["code","name","tier","meta_p","risk_p","mf_score"]]
    print(f"共 {len(soft)} 只")
    if len(soft) > 0:
        print(soft.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
