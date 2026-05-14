#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D1 - Meta-learner 训练

输入: output/meta_features_36m.npz (6 维)
输出:
  output/meta_model.pkl
  output/meta_metrics.md
  output/meta_shap.csv
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (average_precision_score, roc_auc_score,
                              precision_score, recall_score, f1_score)

BASE_DIR = Path(__file__).parent


def eval_top(y, p, pct):
    k = max(1, int(len(p)*pct))
    return float(y[np.argsort(-p)[:k]].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="output/meta_features_36m.npz")
    ap.add_argument("--train-end", default="20241231")
    ap.add_argument("--val-end", default="20250630")
    args = ap.parse_args()

    print(f"[加载] {args.npz}")
    d = np.load(args.npz, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int32)
    dates = d["date"].astype(str)
    codes = d["code"].astype(str)
    feat_names = list(d["feature_names"])
    print(f"  X={X.shape}, y pos={int(y.sum())} ({y.mean()*100:.2f}%)")
    print(f"  features: {feat_names}")

    itr = np.where(dates <= args.train_end)[0]
    iva = np.where((dates > args.train_end) & (dates <= args.val_end))[0]
    ite = np.where(dates > args.val_end)[0]
    print(f"\n[切分] train {len(itr)}(+{int(y[itr].sum())})  "
          f"val {len(iva)}(+{int(y[iva].sum())})  test {len(ite)}(+{int(y[ite].sum())})")

    pw = (y[itr] == 0).sum() / max(y[itr].sum(), 1)
    d_tr = lgb.Dataset(X[itr], label=y[itr], feature_name=feat_names)
    d_va = lgb.Dataset(X[iva], label=y[iva], feature_name=feat_names, reference=d_tr)
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": 7,        # 仅 6 个特征，浅模型即可
        "max_depth": 4,
        "min_child_samples": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 3,
        "scale_pos_weight": pw,
        "verbose": -1,
    }
    print("\n[训练] LGB Meta-learner")
    model = lgb.train(params, d_tr, num_boost_round=300,
                       valid_sets=[d_tr, d_va], valid_names=["train","val"],
                       callbacks=[lgb.early_stopping(40, verbose=False),
                                  lgb.log_evaluation(50)])

    def evalset(idx, name):
        p = model.predict(X[idx])
        pr = average_precision_score(y[idx], p) if y[idx].sum() > 0 else np.nan
        roc = roc_auc_score(y[idx], p) if y[idx].sum() > 0 else np.nan
        return {"name": name, "n": len(idx), "pos": int(y[idx].sum()),
                "pr": pr, "roc": roc,
                "p_top1": eval_top(y[idx], p, 0.01),
                "p_top5": eval_top(y[idx], p, 0.05),
                "p_top10": eval_top(y[idx], p, 0.10),
                "base": float(y[idx].mean()), "p_array": p}

    m_tr = evalset(itr, "train")
    m_va = evalset(iva, "val")
    m_te = evalset(ite, "test")

    print("\n========== Meta Metrics ==========")
    for m in [m_tr, m_va, m_te]:
        lift1 = m['p_top1'] / max(m['base'], 1e-6)
        print(f"{m['name']:<6}: PR={m['pr']:.4f} ROC={m['roc']:.4f} "
              f"P@1%={m['p_top1']:.3f} P@5%={m['p_top5']:.3f} P@10%={m['p_top10']:.3f} "
              f"base={m['base']:.4f} lift@1%={lift1:.1f}x")

    # 对比 LBC 单独（X[:,0] = lbc_prob）
    print("\n=== LBC 单独 vs Meta-learner Test ===")
    lbc_alone = X[ite, 0]
    pr_lbc = average_precision_score(y[ite], lbc_alone)
    p_top1_lbc = eval_top(y[ite], lbc_alone, 0.01)
    print(f"  LBC 单独 test: PR-AUC={pr_lbc:.4f}, P@top1%={p_top1_lbc:.3f}, "
          f"lift@1%={p_top1_lbc/max(m_te['base'],1e-6):.1f}x")
    print(f"  Meta-learner test: PR-AUC={m_te['pr']:.4f}, P@top1%={m_te['p_top1']:.3f}, "
          f"lift@1%={m_te['p_top1']/max(m_te['base'],1e-6):.1f}x")
    print(f"  ▲ Meta vs LBC alone: PR-AUC +{(m_te['pr']-pr_lbc)/pr_lbc*100:+.1f}%, "
          f"P@top1% +{(m_te['p_top1']-p_top1_lbc)/max(p_top1_lbc,1e-6)*100:+.1f}%")

    # Feature importance + SHAP
    print("\n=== 特征重要性 ===")
    fi = model.feature_importance(importance_type="gain")
    for i, fn in enumerate(feat_names):
        print(f"  {fn}: {fi[i]:.0f}")

    # SHAP 简单 contributions
    print("\n=== SHAP（test 段抽样 5000）===")
    sel = np.random.RandomState(42).choice(ite, size=min(5000, len(ite)), replace=False)
    shap = model.predict(X[sel], pred_contrib=True)[:, :-1]
    abs_mean = np.abs(shap).mean(axis=0)
    pos_mean = shap[y[sel] == 1].mean(axis=0) if (y[sel] == 1).any() else None
    print(f"  特征      |SHAP|     正样本SHAP")
    for i, fn in enumerate(feat_names):
        ps = pos_mean[i] if pos_mean is not None else float("nan")
        print(f"  {fn:<10} {abs_mean[i]:.4f}    {ps:+.4f}")

    # 保存
    out_pkl = BASE_DIR / "output" / "meta_model.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump({"lgb": model, "feature_names": feat_names}, f)
    print(f"\n→ {out_pkl}")

    out_md = BASE_DIR / "output" / "meta_metrics.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# Meta-learner Pipeline D1\n\n")
        f.write(f"- Dataset: {args.npz}\n")
        f.write(f"- Features: {feat_names}\n")
        f.write(f"- Samples: train {len(itr)}(+{m_tr['pos']}), val {len(iva)}(+{m_va['pos']}), test {len(ite)}(+{m_te['pos']})\n\n")
        f.write("## Metrics\n\n")
        f.write("| Set | PR-AUC | ROC | P@1% | P@5% | P@10% | base | lift@1% |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for m in [m_tr, m_va, m_te]:
            lift1 = m['p_top1'] / max(m['base'], 1e-6)
            f.write(f"| {m['name']} | {m['pr']:.4f} | {m['roc']:.4f} | "
                    f"{m['p_top1']:.3f} | {m['p_top5']:.3f} | {m['p_top10']:.3f} | "
                    f"{m['base']:.4f} | {lift1:.1f}x |\n")
        f.write(f"\n## 对比 LBC 单独\n\n")
        f.write(f"- LBC alone: PR-AUC {pr_lbc:.4f}, P@top1% {p_top1_lbc:.3f}\n")
        f.write(f"- **Meta-learner: PR-AUC {m_te['pr']:.4f}, P@top1% {m_te['p_top1']:.3f}**\n")
        f.write(f"- Δ PR-AUC: {(m_te['pr']-pr_lbc)/pr_lbc*100:+.1f}%\n")
        f.write(f"- Δ P@top1%: {(m_te['p_top1']-p_top1_lbc)/max(p_top1_lbc,1e-6)*100:+.1f}%\n\n")
        f.write("## 特征重要性\n\n")
        for i, fn in enumerate(feat_names):
            f.write(f"- {fn}: gain={fi[i]:.0f}, |SHAP|={abs_mean[i]:.4f}\n")
    print(f"→ {out_md}")


if __name__ == "__main__":
    main()
