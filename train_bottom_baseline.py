#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
局部底分类器 — P1: Baseline (LogReg + LightGBM on flattened features)

flatten X: (N, T=16, F=36) → (N, 576)
时间切分:
  train: 2023-05 ~ 2024-12
  val:   2025-01 ~ 2025-06
  test:  2025-07 ~ 2026-03

输出:
  output/bottom_baseline_metrics.md
  output/bottom_baseline_feat_importance.csv
  output/bottom_baseline_model.pkl
"""
import argparse
import gc
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_recall_curve, average_precision_score,
                             roc_auc_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

BASE_DIR = Path(__file__).parent


def load_dataset(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return {
        "X": d["X"].astype(np.float32),  # (N,T,F)
        "y": d["y"].astype(np.int32),
        "code": d["code"],
        "date": d["date"],
        "r5": d["r5"], "r10": d["r10"], "r20": d["r20"], "dd": d["dd"],
        "feature_names": list(d["feature_names"]),
    }


def split_by_date(dates: np.ndarray, train_end: str, val_end: str):
    """Returns (idx_train, idx_val, idx_test)"""
    train_mask = dates <= train_end
    val_mask = (dates > train_end) & (dates <= val_end)
    test_mask = dates > val_end
    return (np.where(train_mask)[0],
            np.where(val_mask)[0],
            np.where(test_mask)[0])


def flatten(X):
    """Flatten (N, T, F) → (N, T*F) with column names time_{t}_feat_{name}"""
    N, T, F = X.shape
    return X.reshape(N, T * F)


def flat_column_names(feature_names, T):
    """t0 = 最早 (d-10), t15 = 最晚 (d+5)"""
    cols = []
    for t in range(T):
        rel = t - 10  # d-10 .. d+5
        sign = f"d{rel:+d}" if rel != 0 else "d+0"
        for fn in feature_names:
            cols.append(f"{sign}__{fn}")
    return cols


def eval_scores(y_true, y_prob, top_pct_list=(0.01, 0.02, 0.05, 0.10)):
    """输出主要指标"""
    out = {}
    out["n"] = int(len(y_true))
    out["pos_rate"] = float(y_true.mean())
    out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    out["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if y_true.sum() > 0 else float("nan")

    # precision / recall / F1 at threshold 0.5
    pred = (y_prob >= 0.5).astype(int)
    out["precision@0.5"] = precision_score(y_true, pred, zero_division=0)
    out["recall@0.5"]    = recall_score(y_true, pred, zero_division=0)
    out["f1@0.5"]        = f1_score(y_true, pred, zero_division=0)

    # Top-K precision
    order = np.argsort(-y_prob)
    for pct in top_pct_list:
        k = max(1, int(len(y_prob) * pct))
        top_idx = order[:k]
        out[f"prec@top{int(pct*100)}%"] = float(y_true[top_idx].mean())

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="output/bottom_features_A_36m.npz")
    ap.add_argument("--train-end", default="20241231")
    ap.add_argument("--val-end", default="20250630")
    ap.add_argument("--tag", default="", help="输出文件名后缀（例如 _B）")
    ap.add_argument("--skip-lr", action="store_true", help="跳过 LogReg（省内存）")
    args = ap.parse_args()

    print(f"[读取] {args.npz}")
    ds = load_dataset(args.npz)
    X, y, dates = ds["X"], ds["y"], ds["date"]
    feat_names = ds["feature_names"]
    N, T, F = X.shape
    print(f"  X shape={X.shape}  y pos={y.sum()} ({y.mean()*100:.2f}%)")

    # NaN 替换为 0（LightGBM 原生支持 NaN，LogReg 需要）
    X_filled = np.where(np.isnan(X), 0.0, X)

    # Flatten
    Xf = flatten(X_filled)
    col_names = flat_column_names(feat_names, T)

    # Split
    itr, iva, ite = split_by_date(dates, args.train_end, args.val_end)
    print(f"\n[切分]  train {len(itr)} (pos {y[itr].sum()})  "
          f"val {len(iva)} (pos {y[iva].sum()})  "
          f"test {len(ite)} (pos {y[ite].sum()})")

    # ── LightGBM (主力 baseline) ──
    print(f"\n[训练] LightGBM ...")
    t0 = time.time()
    pos_weight = (y[itr] == 0).sum() / max(y[itr].sum(), 1)
    lgb_train = lgb.Dataset(Xf[itr], label=y[itr], feature_name=col_names)
    lgb_val   = lgb.Dataset(Xf[iva], label=y[iva], feature_name=col_names,
                            reference=lgb_train)
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 40,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "scale_pos_weight": pos_weight,
        "verbose": -1,
    }
    model_lgb = lgb.train(
        params, lgb_train,
        num_boost_round=500,
        valid_sets=[lgb_train, lgb_val],
        valid_names=["train","val"],
        callbacks=[lgb.early_stopping(50, verbose=False),
                   lgb.log_evaluation(50)],
    )
    print(f"  LGB 训练耗时 {time.time()-t0:.1f}s  best_iter={model_lgb.best_iteration}")

    # 预测
    p_tr = model_lgb.predict(Xf[itr])
    p_va = model_lgb.predict(Xf[iva])
    p_te = model_lgb.predict(Xf[ite])

    m_tr = eval_scores(y[itr], p_tr)
    m_va = eval_scores(y[iva], p_va)
    m_te = eval_scores(y[ite], p_te)

    # 保存 LGB 模型先（防 LogReg 崩导致 LGB 也丢）
    out_pkl_tmp = BASE_DIR / "output" / f"bottom_baseline_model{args.tag}.pkl"
    with open(out_pkl_tmp, "wb") as f:
        pickle.dump({"lgb": model_lgb,
                     "feature_names": feat_names, "col_names": col_names}, f)
    print(f"  [已保存] {out_pkl_tmp}")

    # ── LogReg (参照) ──
    m_va_lr = {"pr_auc":float("nan"),"roc_auc":float("nan"),
               "prec@top1%":float("nan"),"prec@top5%":float("nan"),
               "prec@top10%":float("nan"),"pos_rate":float(y[iva].mean())}
    m_te_lr = dict(m_va_lr); m_te_lr["pos_rate"] = float(y[ite].mean())
    lr = None; scaler = None
    if not args.skip_lr:
        try:
            print(f"\n[训练] LogReg L2 + StandardScaler ...")
            scaler = StandardScaler().fit(Xf[itr])
            t0 = time.time()
            lr = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs",
                                    max_iter=200)
            gc.collect()
            lr.fit(scaler.transform(Xf[itr]), y[itr])
            print(f"  LR 训练耗时 {time.time()-t0:.1f}s")
            p_va_lr = lr.predict_proba(scaler.transform(Xf[iva]))[:, 1]
            p_te_lr = lr.predict_proba(scaler.transform(Xf[ite]))[:, 1]
            m_va_lr = eval_scores(y[iva], p_va_lr)
            m_te_lr = eval_scores(y[ite], p_te_lr)
        except Exception as e:
            print(f"  LogReg 失败: {e}")
            lr = None; scaler = None

    # ── 报告 ──
    print("\n========== Metrics ==========")
    def fmt(m):
        return (f"PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} "
                f"P@top1%={m['prec@top1%']:.3f} P@top5%={m['prec@top5%']:.3f} "
                f"P@top10%={m['prec@top10%']:.3f} base={m['pos_rate']:.4f}")
    print(f"LGB train: {fmt(m_tr)}")
    print(f"LGB val  : {fmt(m_va)}")
    print(f"LGB test : {fmt(m_te)}")
    print(f"LR  val  : {fmt(m_va_lr)}")
    print(f"LR  test : {fmt(m_te_lr)}")

    # ── Feature importance (按原始特征聚合) ──
    print("\n[特征重要性] LGB gain importance → 按 feature_name 跨 16 时点聚合")
    fi = model_lgb.feature_importance(importance_type="gain")
    fi_df = pd.DataFrame({"col": col_names, "importance": fi})
    # col 形如 "d-10__kmid" → 拆出 time, feat
    fi_df["time"] = fi_df["col"].str.split("__").str[0]
    fi_df["feat"] = fi_df["col"].str.split("__").str[1]
    agg = fi_df.groupby("feat")["importance"].sum().sort_values(ascending=False)
    time_agg = fi_df.groupby("time")["importance"].sum().reindex(
        [f"d{t-10:+d}" if t!=10 else "d+0" for t in range(T)]).fillna(0)

    print("\n=== Top 15 特征（时间聚合）===")
    print(agg.head(15).to_string())
    print("\n=== 时间位置聚合（越靠右越近当日）===")
    for t_label, v in time_agg.items():
        print(f"  {t_label}: {v:.1f}")

    # 保存
    out_csv = BASE_DIR / "output" / f"bottom_baseline_feat_importance{args.tag}.csv"
    fi_df.to_csv(out_csv, index=False)
    print(f"\n→ {out_csv}")

    out_md = BASE_DIR / "output" / f"bottom_baseline_metrics{args.tag}.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(f"# Local-Bottom Classifier Baseline (LightGBM)\n\n")
        f.write(f"- Dataset: {args.npz}  |  N={N}  T={T}  F={F}\n")
        f.write(f"- Split: train ≤ {args.train_end}  |  val ≤ {args.val_end}  |  test > {args.val_end}\n\n")
        f.write(f"## Metrics\n\n")
        f.write(f"| Set | PR-AUC | ROC-AUC | P@top1% | P@top5% | P@top10% | base |\n")
        f.write(f"|---|---:|---:|---:|---:|---:|---:|\n")
        for name, m in [("LGB train", m_tr), ("LGB val", m_va), ("LGB test", m_te),
                        ("LR val",  m_va_lr), ("LR test", m_te_lr)]:
            f.write(f"| {name} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | "
                    f"{m['prec@top1%']:.3f} | {m['prec@top5%']:.3f} | "
                    f"{m['prec@top10%']:.3f} | {m['pos_rate']:.4f} |\n")
        f.write(f"\n## Top 20 Features (按 gain 跨时点聚合)\n\n")
        f.write(agg.head(20).to_string())
        f.write(f"\n\n## 时间位置贡献\n\n")
        for t_label, v in time_agg.items():
            f.write(f"- {t_label}: {v:.0f}\n")
    print(f"→ {out_md}")

    # 最终保存（含 LR 如果成功）
    out_pkl = BASE_DIR / "output" / f"bottom_baseline_model{args.tag}.pkl"
    bundle = {"lgb": model_lgb, "feature_names": feat_names, "col_names": col_names}
    if lr is not None:
        bundle["lr"] = lr; bundle["scaler"] = scaler
    with open(out_pkl, "wb") as f:
        pickle.dump(bundle, f)
    print(f"→ {out_pkl}  ({out_pkl.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
