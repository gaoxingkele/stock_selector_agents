#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M2 (breakout): LightGBM 二分类 — 突破型持续上涨形态

复用 uptrend M2 的训练配置（lr 0.02, num_leaves 31, early_stopping 100）
"""
import os, sys
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
)

OUT = Path("output/breakout_samples")
MODEL_PATH = Path("output/breakout_model_M2.pkl")
EVAL_REPORT = OUT / "m2_eval.md"

FEATURE_COLS = [
    'ma5_slope_5', 'ma20_slope_10',
    'dist_ma20', 'dist_ma60',
    'ret_1b', 'ret_3b', 'ret_5b', 'ret_10b', 'ret_20b',
    'pos_10b', 'pos_20b',
    'rsi14', 'atr_pct',
    'macd_dif', 'macd_dea', 'macd_hist',
    'kdj_k', 'kdj_d', 'kdj_j',
    'vol_ratio_5', 'vol_ratio_20', 'vol_z20',
]


def main():
    train = pd.read_parquet(OUT / "features_train.parquet")
    test = pd.read_parquet(OUT / "features_test.parquet")
    print(f"train {len(train)}  test {len(test)}")
    print(f"train pos_rate {train.label.mean()*100:.2f}%  test pos_rate {test.label.mean()*100:.2f}%")

    X_train = train[FEATURE_COLS].values
    y_train = train['label'].values
    X_test = test[FEATURE_COLS].values
    y_test = test['label'].values

    pos_rate = y_train.mean()
    scale_pw = (1 - pos_rate) / pos_rate
    print(f"scale_pos_weight = {scale_pw:.1f}")

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.02,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pw,
        random_state=42,
        objective='binary',
        metric='auc',
        verbose=-1,
    )
    model.fit(X_train, y_train,
              eval_set=[(X_train, y_train), (X_test, y_test)],
              eval_names=['train', 'test'],
              callbacks=[lgb.early_stopping(stopping_rounds=100, first_metric_only=True, verbose=False),
                         lgb.log_evaluation(period=50)])
    print(f"\nfinal n_trees: {model.booster_.num_trees()}, best_iter: {getattr(model, 'best_iteration_', '?')}")

    proba_test = model.predict_proba(X_test)[:, 1]
    proba_train = model.predict_proba(X_train)[:, 1]

    roc_te = roc_auc_score(y_test, proba_test)
    pr_te = average_precision_score(y_test, proba_test)
    roc_tr = roc_auc_score(y_train, proba_train)
    pr_tr = average_precision_score(y_train, proba_train)

    print(f"\n=== 总体指标 ===")
    print(f"train ROC-AUC = {roc_tr:.4f}  PR-AUC = {pr_tr:.4f}")
    print(f"test  ROC-AUC = {roc_te:.4f}  PR-AUC = {pr_te:.4f}")

    print(f"\n=== Top X% 阈值扫描（测试集）===")
    print(f"{'top%':>6} {'thresh':>8} {'n_pos_pred':>12} {'precision':>10} {'recall':>8} {'f1':>6}")
    scan_results = []
    for pct in [0.5, 1, 2, 3, 5, 10, 20]:
        thresh = np.percentile(proba_test, 100 - pct)
        y_pred = (proba_test >= thresh).astype(int)
        p = precision_score(y_test, y_pred, zero_division=0)
        r = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        n_pos_pred = int(y_pred.sum())
        print(f"{pct:>5}% {thresh:>8.4f} {n_pos_pred:>12} {p:>10.4f} {r:>8.4f} {f1:>6.3f}")
        scan_results.append((pct, thresh, n_pos_pred, p, r, f1))

    base_p = y_test.mean()
    print(f"\nBaseline pos_rate = {base_p:.4f}")
    top1 = scan_results[1]
    print(f"Top 1% precision ratio vs baseline = {top1[3]/base_p:.2f}x")

    print(f"\n=== Feature importance (Top 10) ===")
    fi = pd.DataFrame({
        'feature': FEATURE_COLS,
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False)
    print(fi.head(10).to_string(index=False))

    joblib.dump({'model': model, 'feature_cols': FEATURE_COLS,
                 'metrics': {
                     'train_roc_auc': float(roc_tr), 'train_pr_auc': float(pr_tr),
                     'test_roc_auc': float(roc_te), 'test_pr_auc': float(pr_te),
                 }}, MODEL_PATH)
    print(f"\nmodel saved → {MODEL_PATH}")

    # 报告
    lines = [
        f"# M2 Breakout LightGBM 评估报告",
        "",
        f"## 数据",
        f"- train: {len(train)} bars (pos_rate {train.label.mean()*100:.2f}%, scale_pos_weight {scale_pw:.1f})",
        f"- test : {len(test)} bars (pos_rate {test.label.mean()*100:.2f}%)",
        f"- 特征数: {len(FEATURE_COLS)}",
        f"- n_trees (final): {model.booster_.num_trees()}",
        "",
        f"## 指标",
        f"- train ROC-AUC = **{roc_tr:.4f}**, PR-AUC = **{pr_tr:.4f}**",
        f"- test  ROC-AUC = **{roc_te:.4f}**, PR-AUC = **{pr_te:.4f}**",
        f"- random baseline PR-AUC ≈ {base_p:.4f} (pos_rate)",
        "",
        f"## Top X% 阈值扫描（测试集）",
        "",
        f"| top% | thresh | n_pos_pred | precision | recall | f1 | precision/baseline |",
        f"|---|---|---|---|---|---|---|",
    ]
    for pct, thresh, n_pred, p, r, f1 in scan_results:
        lines.append(f"| {pct}% | {thresh:.4f} | {n_pred} | {p:.4f} | {r:.4f} | {f1:.3f} | {p/base_p:.2f}x |")
    lines += [
        "",
        f"## Feature importance",
        "",
        f"| feature | importance |",
        f"|---|---|",
    ]
    for _, r in fi.iterrows():
        lines.append(f"| {r.feature} | {int(r.importance)} |")
    lines += [
        "",
        f"## 验收",
        f"- 目标 Top 1% precision ≥ 3x baseline ({base_p*3:.4f}) → 实际 {top1[3]:.4f} = {top1[3]/base_p:.2f}x → {'✅ PASS' if top1[3] >= base_p*3 else '⚠️ FAIL'}",
    ]
    EVAL_REPORT.write_text('\n'.join(lines), encoding='utf-8')
    print(f"\n报告 → {EVAL_REPORT}")


if __name__ == '__main__':
    main()
