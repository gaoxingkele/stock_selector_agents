#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D2.5 Meta V3 - Ablation 实验

对照 5 模型量化 D2.5 三件套真实贡献:
  M0  - [lbc_prob]                                       — 基线
  M2  - V2 11 维 (lbc_prob + 5 binary 0d + 5 binary 5d)  — D2.0 最佳
  M3a - M2 + sector_co_hits_5d                           — 板块增量
  M3b - M2 + concept_max_density                         — 概念增量
  M3c - M2 + real_mf_score                               — 真实资金流增量
  M4  - M2 + 全部 3 维 (V3)                              — 综合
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


def train(X_tr, y_tr, X_va, y_va, feats):
    pw = (y_tr == 0).sum() / max(y_tr.sum(), 1)
    d_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=feats)
    d_va = lgb.Dataset(X_va, label=y_va, feature_name=feats, reference=d_tr)
    params = {
        "objective": "binary", "metric": "average_precision",
        "learning_rate": 0.05, "num_leaves": 7, "max_depth": 4,
        "min_child_samples": 50, "feature_fraction": 0.9,
        "bagging_fraction": 0.8, "bagging_freq": 3,
        "scale_pos_weight": pw, "verbose": -1,
    }
    return lgb.train(params, d_tr, num_boost_round=300,
                      valid_sets=[d_tr, d_va], valid_names=["train","val"],
                      callbacks=[lgb.early_stopping(40, verbose=False)])


def evalset(model, X_, y_, name):
    p = model.predict(X_)
    pr = average_precision_score(y_, p) if y_.sum()>0 else np.nan
    return {"name": name, "n": len(y_), "pos": int(y_.sum()),
            "pr": pr,
            "roc": roc_auc_score(y_, p) if y_.sum()>0 else np.nan,
            "p_top1": eval_top(y_, p, 0.01),
            "p_top5": eval_top(y_, p, 0.05),
            "p_top10": eval_top(y_, p, 0.10),
            "base": float(y_.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="output/meta_features_v3_36m.npz")
    ap.add_argument("--train-end", default="20241231")
    ap.add_argument("--val-end", default="20250630")
    args = ap.parse_args()

    print(f"[加载] {args.npz}")
    d = np.load(args.npz, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int32)
    dates = d["date"].astype(str)
    feat_all = list(d["feature_names"])
    print(f"  X={X.shape} y pos={int(y.sum())} features={feat_all}")

    itr = np.where(dates <= args.train_end)[0]
    iva = np.where((dates > args.train_end) & (dates <= args.val_end))[0]
    ite = np.where(dates > args.val_end)[0]
    print(f"\n[切分] train {len(itr)} val {len(iva)} test {len(ite)}")

    BASE_M2 = ["lbc_prob","xg_hit_0d","db_hit_0d","cl_hit_0d","rs_hit_0d","n_hits_0d",
                "xg_hit_5d","db_hit_5d","cl_hit_5d","rs_hit_5d","n_hits_5d"]

    configs = {
        "M0_baseline":        ["lbc_prob"],
        "M2_v2":              BASE_M2,
        "M3a_+sector":        BASE_M2 + ["sector_co_hits_5d"],
        "M3b_+concept":       BASE_M2 + ["concept_max_density"],
        "M3c_+real_mf":       BASE_M2 + ["real_mf_score"],
        "M4_v3_full":         BASE_M2 + ["sector_co_hits_5d","concept_max_density","real_mf_score"],
    }

    results = []
    models = {}
    for name, feats in configs.items():
        idx = [feat_all.index(f) for f in feats]
        Xs = X[:, idx]
        print(f"\n[训练] {name} ({len(feats)} 维)")
        m = train(Xs[itr], y[itr], Xs[iva], y[iva], feats)
        models[name] = (m, idx, feats)
        for split, sidx in [("train",itr),("val",iva),("test",ite)]:
            r = evalset(m, Xs[sidx], y[sidx], split)
            r.update({"model": name, "n_features": len(feats), "best_iter": m.best_iteration})
            results.append(r)
            if split == "test":
                lift = r['p_top1']/max(r['base'],1e-6)
                print(f"  {split}: PR={r['pr']:.4f} P@1%={r['p_top1']:.3f} P@5%={r['p_top5']:.3f} lift={lift:.1f}x")

    df = pd.DataFrame(results)
    out_csv = BASE_DIR / "output" / "meta_ablation_v3_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n→ {out_csv}")

    # 对比 + 增量
    test = df[df.split == "test"].copy()
    test["lift_1pct"] = test["p_top1"] / test["base"]
    print(f"\n=== Test 段对比 ===")
    print(test[["model","n_features","pr","p_top1","p_top5","p_top10","lift_1pct"]].to_string(index=False))

    pr_dict = test.set_index("model")["pr"].to_dict()
    print(f"\n=== 增量分析 ===")
    deltas = [
        ("M0_baseline","M2_v2","M0→M2 (V2 11维)"),
        ("M2_v2","M3a_+sector","M2→M3a (+sector)"),
        ("M2_v2","M3b_+concept","M2→M3b (+concept)"),
        ("M2_v2","M3c_+real_mf","M2→M3c (+real_mf)"),
        ("M2_v2","M4_v3_full","M2→M4 (+全部 3 维)"),
    ]
    for a,b,label in deltas:
        delta = pr_dict[b] - pr_dict[a]
        rel = delta / pr_dict[a] * 100
        print(f"  {label}: {pr_dict[a]:.4f} → {pr_dict[b]:.4f}  Δ={delta:+.4f} ({rel:+.1f}%)")

    # 保存 V3 模型 (M4 全维)
    out_pkl = BASE_DIR / "output" / "meta_model_v3.pkl"
    m, idx, feats = models["M4_v3_full"]
    with open(out_pkl, "wb") as f:
        pickle.dump({"lgb": m, "feature_names": feats, "feature_idx_in_v3": idx}, f)
    print(f"\n→ {out_pkl}")

    # MD 报告
    out_md = BASE_DIR / "output" / "meta_ablation_v3_metrics.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# Meta V3 Ablation 实验\n\n")
        f.write(f"- 数据: {args.npz}\n")
        f.write(f"- Train: {len(itr)} / Val: {len(iva)} / Test: {len(ite)}\n\n")
        f.write("## Test 段对比\n\n")
        f.write("| 模型 | 维度 | PR-AUC | P@1% | P@5% | P@10% | lift@1% |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for _, r in test.iterrows():
            f.write(f"| {r['model']} | {int(r['n_features'])} | {r['pr']:.4f} | "
                    f"{r['p_top1']:.3f} | {r['p_top5']:.3f} | {r['p_top10']:.3f} | "
                    f"{r['lift_1pct']:.2f}x |\n")
        f.write("\n## 增量分析\n\n")
        for a,b,label in deltas:
            delta = pr_dict[b] - pr_dict[a]
            rel = delta / pr_dict[a] * 100
            f.write(f"- **{label}**: {pr_dict[a]:.4f} → {pr_dict[b]:.4f}  Δ={delta:+.4f} ({rel:+.1f}%)\n")
        # SHAP 简单输出（M4）
        f.write("\n## M4 V3 特征重要性 (gain)\n\n")
        m4 = models["M4_v3_full"][0]
        fi = m4.feature_importance(importance_type="gain")
        for i, fn in enumerate(models["M4_v3_full"][2]):
            f.write(f"- {fn}: {fi[i]:.0f}\n")
    print(f"→ {out_md}")


if __name__ == "__main__":
    main()
