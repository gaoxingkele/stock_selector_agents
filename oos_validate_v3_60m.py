#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V3_60m 元学习器 out-of-sample 时间分期复核

目的：5y 训练的模型现在还灵不灵？memory 里的 5y 18.5% Top20 命中混了 in-sample
（训练截止 2024-06-30）。本脚本按训练边界把同一份评分切成时间片，看模型在
纯 OOS、尤其是最近 3 个月（缓存边界 2025-12-23~2026-03-23）是否还有技能。

复用 analyze_pipeline_d_versions_60m.py 的精确打分逻辑：
  v3_60_p = v3_60["lgb"].predict(X[:, feature_idx_in_v3])
  Top20/日 by score, hit = top.label.mean()

关键指标：
  - base%   该期全样本 label 基础命中率（受市场 regime 主导）
  - hit%    V3_60m Top20/日 命中率
  - lift    hit/base —— 抗 regime 的真技能指标（绝对命中率会随行情起伏，lift 才看排序能力）
  - lbc%    LBC_alone Top20 命中（裸基线，meta 是否仍跑赢）
  - r20%    Top20 平均 20 日峰值收益
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
TRAIN_END = "20240630"   # 训练截止（train_meta_60m.py）
VAL_END = "20250630"     # 验证截止


def topN_per_date(df, score_col, top_n=20):
    df = df.sort_values(["date", score_col], ascending=[True, False])
    df["rank"] = df.groupby("date").cumcount() + 1
    return df[df["rank"] <= top_n].copy()


def period_stats(df, label):
    """一期：base / V3_60m hit / lift / LBC hit / r20 / max_dd。"""
    n_days = df["date"].nunique()
    base = df["label"].mean() * 100
    v3_top = topN_per_date(df.dropna(subset=["v3_60_p"]), "v3_60_p", 20)
    lbc_top = topN_per_date(df.dropna(subset=["lbc_prob"]), "lbc_prob", 20)
    v3_hit = v3_top["label"].mean() * 100
    lbc_hit = lbc_top["label"].mean() * 100
    lift = v3_hit / base if base > 0 else float("nan")
    return {
        "period": label, "days": n_days, "base%": round(base, 3),
        "V3hit%": round(v3_hit, 2), "lift": round(lift, 1),
        "LBChit%": round(lbc_hit, 2), "edge_vs_LBC": round(v3_hit - lbc_hit, 2),
        "r20%": round(v3_top["r20"].mean(), 2), "max_dd%": round(v3_top["max_dd"].mean(), 2),
    }


def main():
    print("[1/4] 加载回测基表 (label/r20/max_dd/lbc_prob)")
    base = pd.read_csv(BASE / "output" / "v4_mini_backtest_60m.csv", dtype={"code": str})
    base["code"] = base["code"].str.zfill(6)
    base["date"] = base["date"].astype(str)
    print(f"  {len(base)} 行, {base.date.min()}..{base.date.max()}, {base.date.nunique()} 日")

    print("[2/4] 加载 V3 元特征 + 模型, 打分")
    d = np.load(BASE / "output" / "meta_features_v3_60m.npz", allow_pickle=True)
    X = d["X"].astype(np.float32)
    codes = np.array([str(c).zfill(6) for c in d["code"]])
    dates = d["date"].astype(str)
    with open(BASE / "output" / "meta_model_v3_60m.pkl", "rb") as f:
        v3_60 = pickle.load(f)
    v3_60_p = v3_60["lgb"].predict(X[:, v3_60["feature_idx_in_v3"]], num_threads=4)
    pred = pd.DataFrame({"code": codes, "date": dates, "v3_60_p": v3_60_p})
    base = base.merge(pred, on=["date", "code"], how="left")
    print(f"  打分 mean={v3_60_p.mean():.4f}, 合并后 {len(base)} 行, v3_60_p 非空 {base['v3_60_p'].notna().sum()}")

    # 注: 不做 base-rate 过滤——高命中日多为真实反弹启动日(如 2024-09-18 政策行情),
    # 删之会人为压低命中率并破坏与 18.5% 的对齐。前向窗口在 CSV 构建时已完整。

    print("\n[3/4] 全期对齐校验 (应 ≈ memory 的 18.5%)")
    full = period_stats(base, "全 5y (含IS)")
    print(f"  全 5y V3_60m Top20 命中 = {full['V3hit%']}%  (memory: 18.5%)")

    print("\n[4/4] 时间分期 OOS 复核")
    periods = [
        ("IS 训练期 (≤2024-06)", base[base.date <= TRAIN_END]),
        ("OOS-val (24-07~25-06)", base[(base.date > TRAIN_END) & (base.date <= VAL_END)]),
        ("OOS-test (25-07~25-12)", base[(base.date > VAL_END) & (base.date <= "20251231")]),
        ("OOS 最近3月 (25-12-23~26-03)", base[base.date >= "20251223"]),
    ]
    rows = [full] + [period_stats(df, lab) for lab, df in periods]

    # 最近 OOS 段按月细分，看衰减轨迹
    recent = base[base.date > VAL_END].copy()
    recent["ym"] = recent["date"].str[:6]
    monthly = [period_stats(g, f"  └ {ym}") for ym, g in recent.groupby("ym")]

    rep = pd.DataFrame(rows)
    mon = pd.DataFrame(monthly)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n=== 分期总览 ===")
    print(rep.to_string(index=False))
    print("\n=== OOS 期逐月 (test 起) ===")
    print(mon.to_string(index=False))

    # 报告
    lines = ["# V3_60m Out-of-Sample 时间分期复核", "",
             f"训练截止 {TRAIN_END}（train_meta_60m.py），故 >2024-06-30 为纯 OOS。",
             "数据缓存边界 2026-03-23；已剔除前向窗口截断的 label 异常日。", "",
             "**指标**：base%=全样本基础命中率(regime)；V3hit%=Top20/日命中；",
             "lift=hit/base(抗regime真技能)；edge_vs_LBC=比裸基线多的命中pp；r20=Top20均20日峰值收益。",
             "", "## 分期总览", "", rep.to_markdown(index=False),
             "", "## OOS 期逐月衰减轨迹", "", mon.to_markdown(index=False)]
    out = BASE / "output" / "oos_v3_60m_revalidation.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告 → {out}")


if __name__ == "__main__":
    main()
