#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline C 五方法批量回测 (2024-09 起 ~ 数据末端)

5 个独立选股方法对比 + 共振分析:
  1. LBC          (continuous prob)         → 取每日 Top 20 by lbc_prob
  2. XG-bull      (binary 0d hit)           → 所有当日命中
  3. 双底前驱 DB  (binary 0d hit)           → 所有当日命中
  4. Chanlun  CL  (binary 0d hit)           → 所有当日命中
  5. 右侧交易 RS  (binary 0d hit)           → 所有当日命中

共振组合:
  · 2 法共振、3 法共振、4 法共振、5 法共振
  · LBC+任一 / DB+任一 等关键组合

多角度分析:
  历史市值 / 历史 PE / 概念密度 / 行业共振 / 跨行业龙头(mv 前 5)

数据源:
  · output/v4_mini_backtest_60m.csv   (PIT 过滤后含 mv/PE/concept/sector + label/r5/r10/r20)
  · output/meta_features_v3_60m.npz   (5 方法 binary flags + lbc_prob)

输出: output/pipeline_c_methods_compare.md
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent

START_DATE = "20240901"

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


def stats(sub):
    """统一指标:
       - win5: r5 > 0 比例 (短期胜率)
       - big5: r5 > 3% 比例 (强反弹率)
       - win20: r20 > 0 (中期胜率)
       - big20: r20 > 5% (强中期反弹率)
       - r5/r10/r20: 平均收益
       - dd: 平均最大回撤
       - lbc_hit: LBC bottom label 命中率 (仅供 LBC 方法参考)
    """
    if len(sub) == 0:
        return dict(n=0, win5=0.0, big5=0.0, win20=0.0, big20=0.0,
                    r5=0.0, r10=0.0, r20=0.0, dd=0.0, lbc_hit=0.0)
    return dict(
        n=len(sub),
        win5=(sub.r5 > 0).mean()*100,
        big5=(sub.r5 > 3).mean()*100,
        win20=(sub.r20 > 0).mean()*100,
        big20=(sub.r20 > 5).mean()*100,
        r5=sub.r5.mean(),
        r10=sub.r10.mean(),
        r20=sub.r20.mean(),
        dd=sub.max_dd.mean(),
        lbc_hit=sub.label.mean()*100,
    )


def topN_lbc(df, top_n=20):
    df = df.sort_values(["date", "lbc_prob"], ascending=[True, False])
    df["rank"] = df.groupby("date").cumcount() + 1
    return df[df["rank"] <= top_n].copy()


def main():
    print(f"[1/4] 加载 V4-mini 60m 回测 (PIT 过滤后)")
    base = pd.read_csv(BASE / "output" / "v4_mini_backtest_60m.csv", dtype={"code": str})
    base["code"] = base["code"].str.zfill(6)
    base["date"] = base["date"].astype(str)
    base = base[base["date"] >= START_DATE].copy()
    print(f"  {len(base)} 行 (≥{START_DATE})")
    print(f"  日期: {base.date.min()} ~ {base.date.max()}, {base.date.nunique()} 日")

    print(f"[2/4] 加载 V3 60m 元特征 (含 5 方法 binary)")
    d = np.load(BASE / "output" / "meta_features_v3_60m.npz", allow_pickle=True)
    feat_v3 = list(d["feature_names"])
    dates = d["date"].astype(str)
    codes = np.array([str(c).zfill(6) for c in d["code"]])

    keep_idx = np.where(dates >= START_DATE)[0]
    print(f"  V3 60m 全样本 {len(dates)} → 截取 ≥{START_DATE} 后 {len(keep_idx)}")

    cols_to_take = ["xg_hit_0d","db_hit_0d","cl_hit_0d","rs_hit_0d","n_hits_0d"]
    col_idx = {c: feat_v3.index(c) for c in cols_to_take}
    Xs = d["X"][keep_idx]
    flag_df = pd.DataFrame({c: Xs[:, col_idx[c]].astype(np.int8) for c in cols_to_take})
    flag_df["date"] = dates[keep_idx]
    flag_df["code"] = codes[keep_idx]

    print(f"[3/4] 合并 V4-mini 评估字段 + 5 方法 flag")
    base = base.merge(flag_df, on=["date","code"], how="left")
    for c in cols_to_take:
        base[c] = base[c].fillna(0).astype(np.int8)
    base = add_bins(base)
    print(f"  合并后 {len(base)} 行, "
          f"XG hits={int(base.xg_hit_0d.sum())}, DB={int(base.db_hit_0d.sum())}, "
          f"CL={int(base.cl_hit_0d.sum())}, RS={int(base.rs_hit_0d.sum())}")

    print(f"[4/4] 多角度分析")
    md = ["# Pipeline C 5 方法多角度批量回测", "",
          f"**数据段**: {base.date.min()} ~ {base.date.max()} "
          f"({base.date.nunique()} 个交易日, PIT 过滤后 {len(base)} 评分行)",
          "",
          "5 方法定义:",
          "- **LBC**: 取每日 Top 20 by `lbc_prob` (continuous)",
          "- **XG-bull / 双底前驱 / Chanlun / 右侧交易**: 所有当日 binary 命中股",
          "- **共振**: ≥2 方法同时命中 (XG+DB+CL+RS)",
          "",
          "⚠️ **关于 Chanlun 数据**: `chanlun_labels_60m.parquet` 只收录已被未来数据确认的笔起点 ",
          "(10116/12652 ≈ 80% 标签正) — 故 `cl_hit_0d=1` 本身已隐含未来确认信息。",
          "生产中需 +2 日延迟确认，T+0 不可入场，下表 Chanlun 指标存在 selection bias。",
          ""]

    # baseline 全样本 (PIT 过滤池) 作为 alpha 对照基准
    bs = stats(base)
    md.append(f"\n**基线 (PIT 全样本)**: n={bs['n']}, win5={bs['win5']:.1f}%, "
              f"win20={bs['win20']:.1f}%, big5={bs['big5']:.1f}%, "
              f"big20={bs['big20']:.1f}%, r5={bs['r5']:+.2f}%, "
              f"r10={bs['r10']:+.2f}%, r20={bs['r20']:+.2f}%, dd={bs['dd']:+.2f}%\n")
    print(f"\n基线 (PIT 全样本): win5={bs['win5']:.1f}%, big5={bs['big5']:.1f}%, "
          f"r5={bs['r5']:+.2f}%, r20={bs['r20']:+.2f}%")

    # ======================== A. 各方法总体 ========================
    md.append("## A. 各方法总体表现\n")
    md.append("注: `win5/win20` = T+5 / T+20 收益 > 0 比例 (统一胜率); "
              "`big5/big20` = T+5>3% / T+20>5% 比例 (强反弹率); `lbc_hit` 仅 LBC 有意义。\n")
    md.append("`α(big5)` = 该方法 big5 - 基线 big5 (pp); `α(r20)` = 该方法 r20 - 基线 r20 (pp)。\n")
    md.append("| 方法 | 候选 n | 日均 | win5 | win20 | big5 | big20 | r5 | r10 | r20 | dd | α(big5) | α(r20) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    methods = []  # (name, sub_df)
    lbc_top = topN_lbc(base, 20)
    methods.append(("LBC_top20", lbc_top))
    for name, col in [("XG-bull","xg_hit_0d"), ("双底前驱","db_hit_0d"),
                       ("Chanlun","cl_hit_0d"), ("右侧交易","rs_hit_0d")]:
        sub = base[base[col] == 1].copy()
        methods.append((name, sub))

    n_days = base.date.nunique()
    for name, sub in methods:
        s = stats(sub)
        a_big5 = s['big5'] - bs['big5']
        a_r20 = s['r20'] - bs['r20']
        md.append(f"| {name} | {s['n']} | {s['n']/n_days:.1f} | "
                  f"{s['win5']:.1f}% | {s['win20']:.1f}% | "
                  f"{s['big5']:.1f}% | {s['big20']:.1f}% | "
                  f"{s['r5']:+.2f}% | {s['r10']:+.2f}% | {s['r20']:+.2f}% | "
                  f"{s['dd']:+.2f}% | {a_big5:+.1f}pp | {a_r20:+.2f}pp |")
        print(f"  {name:<10}  n={s['n']:>6}  日均={s['n']/n_days:5.1f}  "
              f"win5={s['win5']:5.1f}%  big5={s['big5']:5.1f}%  "
              f"r20={s['r20']:+5.2f}%  α(big5)={a_big5:+5.1f}pp")

    # ======================== B. 共振组合 ========================
    base["n0d"] = (base["xg_hit_0d"] + base["db_hit_0d"]
                    + base["cl_hit_0d"] + base["rs_hit_0d"]).astype(int)

    md.append("\n## B. 0d 当日多方法共振\n")
    md.append("| 共振等级 | n | 日均 | win5 | win20 | big5 | big20 | r5 | r10 | r20 | dd |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(f"\n=== 0d 共振 ===")
    for k in [2, 3, 4]:
        sub = base[base.n0d >= k].copy()
        s = stats(sub)
        md.append(f"| ≥{k} 方法 | {s['n']} | {s['n']/n_days:.1f} | "
                  f"{s['win5']:.1f}% | {s['win20']:.1f}% | "
                  f"{s['big5']:.1f}% | {s['big20']:.1f}% | "
                  f"{s['r5']:+.2f}% | {s['r10']:+.2f}% | {s['r20']:+.2f}% | {s['dd']:+.2f}% |")
        print(f"  ≥{k} 方法: n={s['n']:>5}  win5={s['win5']:.1f}%  big5={s['big5']:.1f}%  r20={s['r20']:+.2f}%")

    # ======================== B2. LBC 概率分位 + 单方法共振 ========================
    md.append("\n### LBC 概率分位 (Top 20% 高分) + 单方法当日命中\n")
    md.append("说明: 取每日 lbc_prob 前 20% 高分股, 再叠加另一方法是否当日命中。\n")
    md.append("| 共振 | n | win5 | win20 | big5 | big20 | r5 | r10 | r20 | dd |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    base = base.sort_values(["date", "lbc_prob"], ascending=[True, False])
    base["lbc_rank_pct"] = base.groupby("date")["lbc_prob"].rank(pct=True, ascending=False)
    high = base[base["lbc_rank_pct"] <= 0.20].copy()
    for name, col in [("LBC高分单独","__none__"),
                       ("LBC高分+XG","xg_hit_0d"), ("LBC高分+DB","db_hit_0d"),
                       ("LBC高分+CL","cl_hit_0d"), ("LBC高分+RS","rs_hit_0d")]:
        sub = high if col == "__none__" else high[high[col] == 1]
        s = stats(sub)
        md.append(f"| {name} | {s['n']} | {s['win5']:.1f}% | {s['win20']:.1f}% | "
                  f"{s['big5']:.1f}% | {s['big20']:.1f}% | "
                  f"{s['r5']:+.2f}% | {s['r10']:+.2f}% | {s['r20']:+.2f}% | {s['dd']:+.2f}% |")
        print(f"  {name}: n={s['n']:>6}  win5={s['win5']:.1f}%  big5={s['big5']:.1f}%  r20={s['r20']:+.2f}%")

    # ======================== C. 多角度分桶 ========================
    DIMS = [
        ("mv_bin",      "市值分桶",     MV_L),
        ("pe_bin",      "PE 分桶",      PE_L),
        ("concept_bin", "概念密度分桶", CONCEPT_L),
        ("sector_bin",  "行业共振分桶", SECTOR_L),
    ]

    for dim_col, dim_name, cats in DIMS:
        # T+5 win rate
        md.append(f"\n## C. {dim_name} — T+5 win rate (r5>0 比例 %)\n")
        head = "| 方法 | " + " | ".join(cats) + " |"
        md.append(head)
        md.append("|" + "---|" * (head.count("|")-1))

        print(f"\n=== {dim_name} T+5 win rate ===")
        for name, sub in methods:
            grp = sub.assign(win=(sub.r5 > 0).astype(int)).groupby(
                dim_col, observed=True)["win"].agg(["count","mean"]).reset_index()
            grp["mean"] = (grp["mean"] * 100).round(1)
            row = f"| {name:<10} | "
            for cat in cats:
                rec = grp[grp[dim_col] == cat]
                if len(rec) > 0 and rec.iloc[0]["count"] >= 5:
                    row += f"{rec.iloc[0]['mean']:.1f} | "
                else:
                    row += "- | "
            print(row)
            md.append(row)

        # T+20 平均收益
        md.append(f"\n### {dim_name} — T+20 平均收益 %\n")
        md.append(head)
        md.append("|" + "---|" * (head.count("|")-1))
        for name, sub in methods:
            grp = sub.groupby(dim_col, observed=True)["r20"].agg(["count","mean"]).reset_index()
            row = f"| {name:<10} | "
            for cat in cats:
                rec = grp[grp[dim_col] == cat]
                if len(rec) > 0 and rec.iloc[0]["count"] >= 5:
                    row += f"{rec.iloc[0]['mean']:+.2f} | "
                else:
                    row += "- | "
            md.append(row)

    # ======================== D. 跨行业龙头 vs 非龙头 ========================
    md.append("\n## D. 跨行业龙头 vs 非龙头\n")
    md.append("逻辑: 在每方法当日候选池内, mv 排名前 5 视为'龙头', 其余视为'非龙头'。\n")
    md.append("| 方法 | 类型 | n | win5 | win20 | big5 | r5 | r10 | r20 | dd |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(f"\n=== 龙头 vs 非龙头 ===")
    for name, sub in methods:
        sub_mv = sub.dropna(subset=["mv_yi"]).copy()
        if len(sub_mv) == 0: continue
        sub_mv["mv_rank"] = sub_mv.groupby("date")["mv_yi"].rank(ascending=False, method="min")
        leader = sub_mv[sub_mv["mv_rank"] <= 5]
        nonl = sub_mv[sub_mv["mv_rank"] > 5]
        for typ, grp in [("龙头", leader), ("非龙头", nonl)]:
            s = stats(grp)
            md.append(f"| {name} | {typ} | {s['n']} | {s['win5']:.1f}% | {s['win20']:.1f}% | {s['big5']:.1f}% | "
                      f"{s['r5']:+.2f}% | {s['r10']:+.2f}% | {s['r20']:+.2f}% | {s['dd']:+.2f}% |")
        sl = stats(leader); sn = stats(nonl)
        print(f"  {name:<10}  龙头 n={sl['n']:>5} win5={sl['win5']:.1f}% r20={sl['r20']:+.2f}% / "
              f"非龙头 n={sn['n']:>5} win5={sn['win5']:.1f}% r20={sn['r20']:+.2f}%")

    out = BASE / "output" / "pipeline_c_methods_compare.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
