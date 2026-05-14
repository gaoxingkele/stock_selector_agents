#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双底 模式 — 降维训练（d+0 49 特征 + 4 形态参数 = 53 维）

对照：原 784 维 LGB test PR-AUC 0.309 / train 0.991（过拟合）
"""
import pickle
import sys, io
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except Exception:
    pass

BASE_DIR = Path(__file__).parent


def eval_top(y, p, pct):
    k = max(1, int(len(p)*pct))
    return float(y[np.argsort(-p)[:k]].mean())


def main():
    # 加载特征张量 (N, 16, 49)
    d = np.load(BASE_DIR / "output" / "double_bottom_features_60m.npz", allow_pickle=True)
    X3d = d["X"].astype(np.float32)        # (N, 16, 49)
    y = d["y"].astype(np.int32)
    dates = d["date"]
    codes = d["code"]
    feat_names = list(d["feature_names"])

    # 只取 d+0 (最后一个时点, idx=15)
    X_d0 = X3d[:, -1, :]                   # (N, 49)
    print(f"[d+0 features] {X_d0.shape}, features: {len(feat_names)}")

    # 加载 labels，合并形态参数
    lbl = pd.read_parquet(BASE_DIR / "output" / "double_bottom_labels_60m.parquet")
    lbl["key"] = lbl["date"].astype(str) + "_" + lbl["code"].astype(str)
    lbl_by_key = lbl.set_index("key")

    keys = [f"{date}_{code}" for date, code in zip(dates, codes)]
    pattern_cols = ["ll_uplift_pct", "ll_time_gap", "L_old_shadow_pct", "L_old_vol_ratio"]
    pattern_mat = np.zeros((len(keys), len(pattern_cols)), dtype=np.float32)
    for i, k in enumerate(keys):
        if k in lbl_by_key.index:
            row = lbl_by_key.loc[k]
            for j, c in enumerate(pattern_cols):
                pattern_mat[i, j] = float(row[c])

    # 合并 = 49 (d+0) + 4 (形态) = 53 维
    X = np.concatenate([X_d0, pattern_mat], axis=1)
    X = np.where(np.isnan(X), 0.0, X)
    all_feat = feat_names + pattern_cols
    print(f"[合并] X shape = {X.shape}, features = {len(all_feat)}")

    # 时间切分
    train_end = "20241231"
    val_end   = "20250630"
    itr = np.where(dates <= train_end)[0]
    iva = np.where((dates > train_end) & (dates <= val_end))[0]
    ite = np.where(dates > val_end)[0]
    print(f"\n[切分] train {len(itr)}(+{y[itr].sum()})  "
          f"val {len(iva)}(+{y[iva].sum()})  test {len(ite)}(+{y[ite].sum()})")

    # ── LGB 强正则 ──
    print(f"\n[训练] LGB (降维 + 强正则)")
    pw = (y[itr] == 0).sum() / max(y[itr].sum(), 1)
    params = {
        "objective": "binary",
        "metric":    "average_precision",
        "learning_rate":      0.03,
        "num_leaves":         7,       # 从 63 砍到 7
        "max_depth":          4,       # 限深度
        "min_child_samples":  15,      # 叶子节点最少 15 样本
        "feature_fraction":   0.5,     # 每棵树用 50% 特征
        "bagging_fraction":   0.7,
        "bagging_freq":       3,
        "reg_alpha":          0.5,     # L1
        "reg_lambda":         1.0,     # L2
        "scale_pos_weight":   pw,
        "verbose": -1,
    }
    d_tr = lgb.Dataset(X[itr], label=y[itr], feature_name=all_feat)
    d_va = lgb.Dataset(X[iva], label=y[iva], feature_name=all_feat, reference=d_tr)
    model = lgb.train(
        params, d_tr, num_boost_round=300,
        valid_sets=[d_tr, d_va], valid_names=["train","val"],
        callbacks=[lgb.early_stopping(40, verbose=False),
                   lgb.log_evaluation(50)])

    def eval_set(idx, name):
        p = model.predict(X[idx])
        pr = average_precision_score(y[idx], p) if y[idx].sum() > 0 else np.nan
        roc = roc_auc_score(y[idx], p) if y[idx].sum() > 0 else np.nan
        return {"name": name, "n": len(idx), "pos": int(y[idx].sum()),
                "pr": pr, "roc": roc,
                "p_top5":  eval_top(y[idx], p, 0.05),
                "p_top10": eval_top(y[idx], p, 0.10),
                "p_top20": eval_top(y[idx], p, 0.20),
                "base": float(y[idx].mean()),
                "p_array": p}

    m_tr = eval_set(itr, "train")
    m_va = eval_set(iva, "val")
    m_te = eval_set(ite, "test")

    print("\n========== LGB 降维 Metrics ==========")
    for m in [m_tr, m_va, m_te]:
        print(f"{m['name']:<6}: PR={m['pr']:.4f} ROC={m['roc']:.4f} "
              f"P@top5%={m['p_top5']:.3f} P@top10%={m['p_top10']:.3f} "
              f"P@top20%={m['p_top20']:.3f} base={m['base']:.3f} "
              f"best_iter={model.best_iteration}")

    # ── 对照 L1 Logistic Regression ──
    print(f"\n[训练] L1 Logistic Regression")
    scaler = StandardScaler().fit(X[itr])
    lr = LogisticRegression(penalty="l1", solver="liblinear", C=0.3,
                             class_weight="balanced", max_iter=1000)
    lr.fit(scaler.transform(X[itr]), y[itr])

    def eval_lr(idx, name):
        p = lr.predict_proba(scaler.transform(X[idx]))[:, 1]
        pr = average_precision_score(y[idx], p) if y[idx].sum() > 0 else np.nan
        roc = roc_auc_score(y[idx], p) if y[idx].sum() > 0 else np.nan
        return {"name": name, "pr": pr, "roc": roc,
                "p_top10": eval_top(y[idx], p, 0.10),
                "p_top20": eval_top(y[idx], p, 0.20),
                "base": float(y[idx].mean())}
    mtr_lr = eval_lr(itr, "train")
    mva_lr = eval_lr(iva, "val")
    mte_lr = eval_lr(ite, "test")
    print("\n========== LR (L1) Metrics ==========")
    for m in [mtr_lr, mva_lr, mte_lr]:
        print(f"{m['name']:<6}: PR={m['pr']:.4f} ROC={m['roc']:.4f} "
              f"P@top10%={m['p_top10']:.3f} P@top20%={m['p_top20']:.3f}")

    # 非零系数
    nonzero = np.where(np.abs(lr.coef_[0]) > 1e-6)[0]
    print(f"\nL1 选中特征: {len(nonzero)}/{len(all_feat)}")
    for i in sorted(nonzero, key=lambda i: -abs(lr.coef_[0][i])):
        print(f"  {all_feat[i]:<25} coef={lr.coef_[0][i]:+.3f}")

    # LGB feature importance
    print(f"\n=== LGB Top 20 (gain) ===")
    fi = model.feature_importance(importance_type="gain")
    order = np.argsort(-fi)[:20]
    for i in order:
        print(f"  {all_feat[i]:<25} gain={fi[i]:.0f}")

    # 保存
    out_pkl = BASE_DIR / "output" / "bottom_baseline_model_dblbtm_reduced.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump({"lgb": model, "lr": lr, "scaler": scaler,
                     "feature_names": all_feat}, f)
    print(f"\n→ {out_pkl}")

    # MD 报告
    out_md = BASE_DIR / "output" / "bottom_dblbtm_reduced_metrics.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# 双底 降维训练对比\n\n")
        f.write(f"- 原方案 784 维 → 降维 53 维 (49 d+0 特征 + 4 形态参数)\n")
        f.write(f"- 训练集 {len(itr)}(+{y[itr].sum()}), val {len(iva)}(+{y[iva].sum()}), "
                f"test {len(ite)}(+{y[ite].sum()})\n\n")
        f.write("## 对比 (Test 段)\n\n")
        f.write("| 模型 | PR-AUC | ROC-AUC | P@top10% | P@top20% | base |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        f.write(f"| 原 LGB (784维) | 0.309 | 0.332 | 0.000 | — | 0.388 |\n")
        f.write(f"| **LGB 降维 (53维)** | **{m_te['pr']:.4f}** | {m_te['roc']:.4f} | "
                f"{m_te['p_top10']:.3f} | {m_te['p_top20']:.3f} | {m_te['base']:.3f} |\n")
        f.write(f"| LR L1 (53维) | {mte_lr['pr']:.4f} | {mte_lr['roc']:.4f} | "
                f"{mte_lr['p_top10']:.3f} | {mte_lr['p_top20']:.3f} | {mte_lr['base']:.3f} |\n\n")
        f.write(f"## L1 LogReg 选中的特征 ({len(nonzero)}/{len(all_feat)})\n\n")
        for i in sorted(nonzero, key=lambda i: -abs(lr.coef_[0][i])):
            f.write(f"- `{all_feat[i]}`  coef={lr.coef_[0][i]:+.3f}\n")
        f.write(f"\n## LGB Top 15 特征\n\n")
        for i in order[:15]:
            f.write(f"- {all_feat[i]}: gain={fi[i]:.0f}\n")
    print(f"→ {out_md}")


if __name__ == "__main__":
    main()
