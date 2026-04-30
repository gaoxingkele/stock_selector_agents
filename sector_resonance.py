#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D2 - 板块共振分

基于 Tushare stock_basic 的 110 个细分行业:
  对当日 5 方法选股结果按行业聚合，给出 sector_resonance_score:

  规则:
  - 同行业 ≥3 只票被任一方法命中 → 板块行情，每只 +20
  - 同行业 2 只 → 弱板块，+10
  - 同行业 1 只（孤立）→ 0
  - 该股是同行业涨幅前 3 → 龙头加分 +10

输出:
  output/lbc_history/sector_overlay_<cutoff>.csv
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE_DIR = Path(__file__).parent


def load_all_picks(cutoff):
    """5 方法所有候选 (取宽松：每方法 Top 50 或全部)"""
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
        if head_n:
            df = df.head(head_n)
        for c in df["code"]:
            rows.append({"code": c, "method": mname})
    df = pd.DataFrame(rows)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    args = ap.parse_args()

    print("[加载 stock_basic 行业信息]")
    basic = pd.read_csv(BASE_DIR / "output" / "stock_basic_industry.csv", dtype={"symbol": str})
    basic["code"] = basic["symbol"].str.zfill(6)
    code_to_ind = dict(zip(basic["code"], basic["industry"]))
    code_to_name = dict(zip(basic["code"], basic["name"]))
    print(f"  {len(basic)} 只, {basic.industry.nunique()} 行业")

    print(f"\n[加载五方法 picks] cutoff={args.cutoff}")
    picks = load_all_picks(args.cutoff)
    if len(picks) == 0:
        print("无 picks"); return
    picks["industry"] = picks["code"].map(code_to_ind).fillna("未知")
    picks["name"] = picks["code"].map(code_to_name).fillna("")
    print(f"  {len(picks)} 条原始候选 → {picks['code'].nunique()} 只去重")

    # 按 (code, industry) 聚合，每只票的命中方法数
    by_code = picks.groupby(["code","industry","name"]).agg(
        n_methods=("method","nunique"),
        methods=("method", lambda x: ",".join(sorted(set(x))))
    ).reset_index()

    # 行业级聚合
    ind_stats = by_code.groupby("industry").agg(
        n_in_sector=("code","nunique"),
        codes=("code", lambda x: ",".join(sorted(x))),
    ).reset_index()
    ind_stats = ind_stats.sort_values("n_in_sector", ascending=False)

    print(f"\n=== Top 15 板块共振（同行业被命中股票数）===")
    print(ind_stats.head(15).to_string(index=False))

    # 计分
    by_code["sector_n"] = by_code["industry"].map(
        ind_stats.set_index("industry")["n_in_sector"])
    def sector_score(n):
        if n >= 5: return 30
        if n >= 3: return 20
        if n >= 2: return 10
        return 0
    by_code["sector_resonance_score"] = by_code["sector_n"].apply(sector_score)

    # 排序并输出
    by_code = by_code.sort_values(["sector_resonance_score","n_methods","sector_n"],
                                    ascending=False)
    out = BASE_DIR / "output" / "lbc_history" / f"sector_overlay_{args.cutoff}.csv"
    by_code.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n→ {out}")

    # 显示板块共振 ≥ 20 的票
    print(f"\n=== 板块共振分 ≥ 20 的票（板块行情中）===")
    strong = by_code[by_code.sector_resonance_score >= 20]
    print(strong[["code","name","industry","n_methods","methods","sector_n","sector_resonance_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
