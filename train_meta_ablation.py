#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D2.0 任务 C - Meta-learner Ablation

对照 6 模型，量化每模块真实贡献:
  M0 - [lbc_prob]                                        — 概率校准纯收益
  M1 - 6 维 (lbc_prob + 5 binary 0d)                     — 当前 D1
  M2 - 11 维 (M1 + 5 binary 5d)                          — 时间宽容化
  M3 - 12 维 (M2 + mf_proxy)                             — 资金流代理
  M4 - 14 维 (M3 + sector_n + sector_resonance) [可选]    — 板块特征化

每个模型按相同时间切分训练，输出 PR-AUC + P@top1% 对比表。
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

BASE_DIR = Path(__file__).parent


def eval_top(y, p, pct):
    k = max(1, int(len(p)*pct))
    return float(y[np.argsort(-p)[:k]].mean())


def train_model(X_tr, y_tr, X_va, y_va, feat_names, num_leaves=7):
    pw = (y_tr == 0).sum() / max(y_tr.sum(), 1)
    d_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=feat_names)
    d_va = lgb.Dataset(X_va, label=y_va, feature_name=feat_names, reference=d_tr)
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": num_leaves,
        "max_depth": 4,
        "min_child_samples": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 3,
        "scale_pos_weight": pw,
        "verbose": -1,
    }
    model = lgb.train(params, d_tr, num_boost_round=300,
                       valid_sets=[d_tr, d_va], valid_names=["train","val"],
                       callbacks=[lgb.early_stopping(40, verbose=False)])
    return model


def evalset(model, X_, y_, name):
    p = model.predict(X_)
    pr = average_precision_score(y_, p) if y_.sum()>0 else np.nan
    roc = roc_auc_score(y_, p) if y_.sum()>0 else np.nan
    return {"name": name, "n": len(y_), "pos": int(y_.sum()),
            "pr": pr, "roc": roc,
            "p_top1": eval_top(y_, p, 0.01),
            "p_top5": eval_top(y_, p, 0.05),
            "p_top10": eval_top(y_, p, 0.10),
            "base": float(y_.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="output/meta_features_v2_36m.npz")
    ap.add_argument("--train-end", default="20241231")
    ap.add_argument("--val-end", default="20250630")
    args = ap.parse_args()

    print(f"[加载] {args.npz}")
    d = np.load(args.npz, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int32)
    dates = d["date"].astype(str)
    feat_names_all = list(d["feature_names"])
    print(f"  X={X.shape}, y pos={int(y.sum())}, features: {feat_names_all}")

    itr = np.where(dates <= args.train_end)[0]
    iva = np.where((dates > args.train_end) & (dates <= args.val_end))[0]
    ite = np.where(dates > args.val_end)[0]
    print(f"\n[切分] train {len(itr)}(+{int(y[itr].sum())})  "
          f"val {len(iva)}(+{int(y[iva].sum())})  test {len(ite)}(+{int(y[ite].sum())})")

    # 模型配置
    configs = {
        "M0_baseline":     ["lbc_prob"],
        "M1_D1_current":   ["lbc_prob","xg_hit_0d","db_hit_0d","cl_hit_0d","rs_hit_0d","n_hits_0d"],
        "M2_5d_window":    ["lbc_prob","xg_hit_0d","db_hit_0d","cl_hit_0d","rs_hit_0d","n_hits_0d",
                             "xg_hit_5d","db_hit_5d","cl_hit_5d","rs_hit_5d","n_hits_5d"],
        "M3_with_mf":      ["lbc_prob","xg_hit_0d","db_hit_0d","cl_hit_0d","rs_hit_0d","n_hits_0d",
                             "xg_hit_5d","db_hit_5d","cl_hit_5d","rs_hit_5d","n_hits_5d","mf_proxy"],
    }

    results = []
    models = {}
    for name, feats in configs.items():
        idx = [feat_names_all.index(f) for f in feats]
        Xs = X[:, idx]
        print(f"\n[训练] {name} ({len(feats)} 维)")
        model = train_model(Xs[itr], y[itr], Xs[iva], y[iva], feats)
        models[name] = (model, idx, feats)

        for split_name, split_idx in [("train", itr), ("val", iva), ("test", ite)]:
            m = evalset(model, Xs[split_idx], y[split_idx], split_name)
            results.append({"model": name, "split": split_name, **m,
                            "n_features": len(feats),
                            "best_iter": model.best_iteration})
            lift1 = m['p_top1'] / max(m['base'], 1e-6)
            print(f"  {split_name}: PR={m['pr']:.4f} P@1%={m['p_top1']:.3f} lift={lift1:.1f}x")

    # 汇总
    df = pd.DataFrame(results)
    df = df[["model","split","n_features","pr","roc","p_top1","p_top5","p_top10","base","pos"]]
    out_csv = BASE_DIR / "output" / "meta_ablation_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n→ {out_csv}")

    # 对比表
    print(f"\n=== Test 段对比 ===")
    test_df = df[df.split == "test"].copy()
    test_df["lift_1pct"] = test_df["p_top1"] / test_df["base"]
    print(test_df[["model","n_features","pr","p_top1","p_top5","lift_1pct"]].to_string(index=False))

    # 增量分析
    print(f"\n=== 增量分析 (test PR-AUC) ===")
    pr_by_model = test_df.set_index("model")["pr"].to_dict()
    transitions = [
        ("M0_baseline", "M1_D1_current",   "M0→M1 (加 0d binary)"),
        ("M1_D1_current","M2_5d_window",   "M1→M2 (加 5d binary)"),
        ("M2_5d_window", "M3_with_mf",     "M2→M3 (加 mf_proxy)"),
    ]
    for a, b, label in transitions:
        delta = pr_by_model[b] - pr_by_model[a]
        rel = delta / pr_by_model[a] * 100
        print(f"  {label}: {pr_by_model[a]:.4f} → {pr_by_model[b]:.4f}  Δ={delta:+.4f} ({rel:+.1f}%)")

    # 各模型最佳模型保存
    out_pkl = BASE_DIR / "output" / "meta_model_v2.pkl"
    with open(out_pkl, "wb") as f:
        # 保存最复杂模型 (M3) 作为 v2 主模型
        m, idx, feats = models["M3_with_mf"]
        pickle.dump({"lgb": m, "feature_names": feats, "feature_idx_in_v2": idx}, f)
    print(f"\n→ {out_pkl} (M3_with_mf as primary v2 model)")

    # MD 报告
    out_md = BASE_DIR / "output" / "meta_ablation_metrics.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# Meta-learner Ablation 实验\n\n")
        f.write(f"- 数据: {args.npz}\n")
        f.write(f"- Train: {len(itr)}(+{int(y[itr].sum())}) Val: {len(iva)}(+{int(y[iva].sum())}) Test: {len(ite)}(+{int(y[ite].sum())})\n\n")
        f.write("## 4 模型 Test 段对比\n\n")
        f.write("| 模型 | 维度 | PR-AUC | ROC | P@1% | P@5% | P@10% | lift@1% |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for _, r in test_df.iterrows():
            f.write(f"| {r['model']} | {int(r['n_features'])} | {r['pr']:.4f} | {r['roc']:.4f} | "
                    f"{r['p_top1']:.3f} | {r['p_top5']:.3f} | {r['p_top10']:.3f} | "
                    f"{r['lift_1pct']:.2f}x |\n")
        f.write(f"\n## 增量分析\n\n")
        for a, b, label in transitions:
            delta = pr_by_model[b] - pr_by_model[a]
            rel = delta / pr_by_model[a] * 100
            f.write(f"- {label}: {pr_by_model[a]:.4f} → {pr_by_model[b]:.4f}  **Δ={delta:+.4f} ({rel:+.1f}%)**\n")
    print(f"→ {out_md}")


if __name__ == "__main__":
    main()
