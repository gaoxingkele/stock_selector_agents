#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
局部底分类器 — SHAP 解释（LightGBM B 版扩展）

对正样本做 SHAP 解释，归纳"底部"的语义特征：
  - 全局重要性（|SHAP| 均值）按 feat 聚合
  - Top 正样本的 SHAP breakdown
  - 按时点 (d-15 ~ d+0) 聚合 SHAP 贡献
"""
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE_DIR = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="训练好的 pkl")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--sample", type=int, default=5000, help="随机抽样数")
    ap.add_argument("--out", default="output/bottom_shap_summary.md")
    ap.add_argument("--win-left", type=int, default=15, help="B 版=15, A 版=10")
    args = ap.parse_args()

    print(f"[加载模型] {args.model}")
    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["lgb"]
    feat_names = bundle["feature_names"]

    print(f"[加载数据] {args.npz}")
    d = np.load(args.npz, allow_pickle=True)
    X = np.where(np.isnan(d["X"]), 0.0, d["X"]).astype(np.float32)
    y = d["y"].astype(int)
    dates = d["date"]
    Xf = X.reshape(X.shape[0], -1)
    N, T, F = X.shape

    # 抽样：全部正样本 + 随机负样本
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_neg_sample = max(args.sample - len(pos_idx), args.sample // 2)
    rng = np.random.default_rng(42)
    neg_sample = rng.choice(neg_idx, size=min(n_neg_sample, len(neg_idx)), replace=False)
    sel = np.concatenate([pos_idx, neg_sample])
    print(f"  抽样 {len(sel)} 条 (正 {len(pos_idx)} + 负 {len(neg_sample)})")

    print(f"[SHAP 计算]")
    # LightGBM 内置 SHAP
    shap_vals = model.predict(Xf[sel], pred_contrib=True)  # (n, n_feat+1)
    # 最后一列是 bias
    shap_vals = shap_vals[:, :-1]
    print(f"  shape={shap_vals.shape}")

    # Flatten feature: T * F
    col_names = []
    for t in range(T):
        rel = t - args.win_left
        sign = f"d{rel:+d}" if rel != 0 else "d+0"
        for fn in feat_names:
            col_names.append((sign, fn))

    # 全局 |SHAP| 均值 by feat
    abs_mean = np.abs(shap_vals).mean(axis=0)
    tdf = pd.DataFrame({"col_time":[c[0] for c in col_names],
                        "col_feat":[c[1] for c in col_names],
                        "abs_shap": abs_mean})
    print(f"\n=== Top 20 全局 |SHAP| by feat ===")
    agg_feat = tdf.groupby("col_feat")["abs_shap"].sum().sort_values(ascending=False)
    print(agg_feat.head(20).to_string())

    print(f"\n=== 按时点聚合 |SHAP| ===")
    agg_time = tdf.groupby("col_time")["abs_shap"].sum()
    # Order: d-win_left .. d+0 (or d+5)
    time_order = [f"d{t-args.win_left:+d}" if t != args.win_left else "d+0" for t in range(T)]
    agg_time = agg_time.reindex(time_order).fillna(0)
    for t_label, v in agg_time.items():
        print(f"  {t_label}: {v:.4f}")

    # 正样本的平均 SHAP 方向
    y_sel = y[sel]
    pos_mask = y_sel == 1
    pos_shap_mean = shap_vals[pos_mask].mean(axis=0)  # 正向 = 推高预测
    tdf["pos_shap_mean"] = pos_shap_mean
    print(f"\n=== 正样本 Top 15 正向贡献 feature-time pair ===")
    top_pos = tdf.sort_values("pos_shap_mean", ascending=False).head(15)
    print(top_pos[["col_time","col_feat","pos_shap_mean"]].to_string(index=False))
    print(f"\n=== 正样本 Top 10 负向贡献 ===")
    bot_pos = tdf.sort_values("pos_shap_mean", ascending=True).head(10)
    print(bot_pos[["col_time","col_feat","pos_shap_mean"]].to_string(index=False))

    # 输出 markdown
    out = BASE_DIR / args.out
    lines = [f"# SHAP 解释 ({args.model})", "",
             f"- 数据: {args.npz}  T={T} F={F}",
             f"- 抽样: {len(sel)} (正 {len(pos_idx)} / 负 {len(neg_sample)})",
             "", "## Top 20 特征（全局 |SHAP| 跨时点聚合）", "",
             "| 特征 | |SHAP|_sum |", "|---|---:|"]
    for name, v in agg_feat.head(20).items():
        lines.append(f"| {name} | {v:.4f} |")
    lines += ["", "## 时点贡献", "", "| 时点 | |SHAP| |", "|---|---:|"]
    for t_label, v in agg_time.items():
        lines.append(f"| {t_label} | {v:.4f} |")
    lines += ["", "## 正样本 Top 15 推高预测的 feature-time", "",
              "| 时点 | 特征 | SHAP (正样本均值) |", "|---|---|---:|"]
    for _, r in top_pos.iterrows():
        lines.append(f"| {r['col_time']} | {r['col_feat']} | {r['pos_shap_mean']:+.4f} |")
    lines += ["", "## 正样本 Top 10 压低预测的 feature-time (识别噪声点)", "",
              "| 时点 | 特征 | SHAP |", "|---|---|---:|"]
    for _, r in bot_pos.iterrows():
        lines.append(f"| {r['col_time']} | {r['col_feat']} | {r['pos_shap_mean']:+.4f} |")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
