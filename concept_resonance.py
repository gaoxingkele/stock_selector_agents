#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D2.5 任务 A3 - 概念共振分

对每只候选股 ↓
  - 取所属所有概念（avg 8 个）
  - 对每个概念，统计同概念有多少其他股被任一方法命中
  - concept_resonance_score = 取最强共振概念的命中数

规则:
  max_co_hit >= 5: +30 分（强热点）
  >= 3: +20
  >= 2: +10
  否则 0

输出:
  output/lbc_history/concept_overlay_<cutoff>.csv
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


def load_all_picks(cutoff):
    rows = []
    for fname, mname, head_n in [
        (f"lbc_signal_{cutoff}.csv",        "LBC",          50),
        (f"signal_xgbull_{cutoff}.csv",     "XG-bull",      None),
        (f"precursor_dblbtm_{cutoff}.csv",  "DB_precursor", 50),
        (f"precursor_chanlun_{cutoff}.csv", "CL_precursor", 50),
    ]:
        fp = BASE_DIR / "output" / "lbc_history" / fname
        if not fp.exists(): continue
        df = pd.read_csv(fp, dtype={"code": str})
        df["code"] = df["code"].str.zfill(6)
        if head_n: df = df.head(head_n)
        for c in df["code"]:
            rows.append({"code": c, "method": mname})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    args = ap.parse_args()

    print(f"[加载] 概念-股关系")
    cm = pd.read_parquet(BASE_DIR / "output" / "concept_members.parquet")
    cm["code"] = cm["code6"].str.zfill(6)
    print(f"  {len(cm)} 关系, {cm.code.nunique()} 股, {cm.concept_id.nunique()} 概念")

    # 排除大盘股泛标签（密度信号无效，几乎所有大票都有）
    BLACKLIST = {"标普道琼斯A股", "深股通", "沪股通", "MSCI概念",
                  "转融券标的", "融资标的股", "融券标的股",
                  "QFII重仓", "机构重仓", "大宗交易",
                  "百元股", "破净股", "新晋成份股",
                  "AH股"}
    before = cm["concept_id"].nunique()
    cm = cm[~cm["concept_name"].isin(BLACKLIST)]
    print(f"  剔除黑名单后: {cm['concept_id'].nunique()}/{before} 概念, {len(cm)} 关系")

    # 计算每个概念的总股数（用于密度计算）
    concept_size = cm.groupby("concept_id")["code"].nunique().to_dict()

    print(f"\n[加载 picks] cutoff={args.cutoff}")
    picks = load_all_picks(args.cutoff)
    if len(picks) == 0:
        print("无 picks"); return
    pick_codes = set(picks["code"].unique())
    print(f"  {len(picks)} 条候选, {len(pick_codes)} 去重")

    # 计算每只候选的概念共振
    print(f"\n[共振计算]")
    cand_concepts = cm[cm["code"].isin(pick_codes)]
    concept_pick_count = cand_concepts.groupby("concept_id").agg(
        n_in_concept=("code", "nunique"),
        codes_in_concept=("code", lambda x: ",".join(sorted(set(x)))),
        concept_name=("concept_name", "first")
    ).reset_index()
    # 加密度（命中数 / 概念总股数）
    concept_pick_count["concept_size"] = concept_pick_count["concept_id"].map(concept_size)
    concept_pick_count["density"] = (concept_pick_count["n_in_concept"]
                                      / concept_pick_count["concept_size"]).round(4)

    print(f"  Top 15 热点概念（按密度排序，过滤 size<200 的小众概念）:")
    hot = concept_pick_count[concept_pick_count["concept_size"] >= 5]
    hot = hot.sort_values(["density","n_in_concept"], ascending=False)
    print(hot.head(15)[["concept_id","concept_name","n_in_concept","concept_size","density"]].to_string(index=False))

    # 3) 对每只候选股，找其最强共振概念（按密度）
    rows = []
    for c in pick_codes:
        my_concepts = cm[cm["code"] == c]["concept_id"].tolist()
        if not my_concepts:
            rows.append({"code": c, "max_density": 0, "best_n_co": 0,
                         "best_concept": "", "best_concept_name": "",
                         "n_concepts_owned": 0})
            continue
        sub = concept_pick_count[concept_pick_count["concept_id"].isin(my_concepts)]
        # 过滤过大概念 (size > 500) 以及过小（< 5）
        sub = sub[(sub["concept_size"] >= 5) & (sub["concept_size"] <= 500)]
        if len(sub) == 0:
            rows.append({"code": c, "max_density": 0, "best_n_co": 0,
                         "best_concept": "", "best_concept_name": "",
                         "n_concepts_owned": len(my_concepts)})
            continue
        best = sub.loc[sub["density"].idxmax()]
        rows.append({
            "code": c,
            "max_density": float(best["density"]),
            "best_n_co": int(best["n_in_concept"]),
            "best_concept": best["concept_id"],
            "best_concept_name": best["concept_name"],
            "n_concepts_owned": len(my_concepts),
        })

    df = pd.DataFrame(rows)
    # 评分：按密度 + 绝对数双约束
    def score(r):
        d = r["max_density"]; n = r["best_n_co"]
        if d >= 0.30 and n >= 5: return 30  # 板块行情明确
        if d >= 0.20 and n >= 4: return 25
        if d >= 0.15 and n >= 3: return 20
        if d >= 0.10 and n >= 2: return 10
        return 0
    df["concept_resonance_score"] = df.apply(score, axis=1)

    # 加方法标签
    by_code = picks.groupby("code").agg(
        methods=("method", lambda x: ",".join(sorted(set(x)))),
        n_methods=("method", "nunique"),
    ).reset_index()
    df = df.merge(by_code, on="code", how="left")

    # 加股票名
    import json
    sl = json.loads((BASE_DIR / "output" / "stock_list.json").read_text(encoding="utf-8"))["data"]
    df["name"] = df["code"].map(lambda c: sl.get(c, {}).get("name", ""))

    df = df.sort_values("concept_resonance_score", ascending=False)

    out = BASE_DIR / "output" / "lbc_history" / f"concept_overlay_{args.cutoff}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n→ {out}")

    print(f"\n=== 概念共振分布 ===")
    print(df["concept_resonance_score"].value_counts().sort_index().to_string())

    print(f"\n=== Top 30 概念共振股 ===")
    print(df.head(30)[["code","name","methods","n_methods","best_concept_name",
                        "best_n_co","max_density","concept_resonance_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
