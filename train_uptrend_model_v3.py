#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3: LightGBM 训练 — v3 特征（M1 1h 技术 + 基本面 + 结构）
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

OUT = Path("output/uptrend_samples")
MODEL_PATH = Path("output/uptrend_model_M3.pkl")
EVAL_REPORT = OUT / "m3_eval.md"

# v1 features
TECH_COLS = [
    'ma5_slope_5', 'ma20_slope_10',
    'dist_ma20', 'dist_ma60',
    'ret_1b', 'ret_3b', 'ret_5b', 'ret_10b', 'ret_20b',
    'pos_10b', 'pos_20b',
    'rsi14', 'atr_pct',
    'macd_dif', 'macd_dea', 'macd_hist',
    'kdj_k', 'kdj_d', 'kdj_j',
    'vol_ratio_5', 'vol_ratio_20', 'vol_z20',
]
# v3 additional
V3_COLS = [
    'max_dd_60b', 'max_dd_240b',
    'pe_ttm', 'log_mv', 'circ_ratio',
    'industry_id', 'market_id',
    'log_list_days',
    'log_n_funds',
]
CATEGORICAL = ['industry_id', 'market_id']
FEATURE_COLS = TECH_COLS + V3_COLS


def main():
    train = pd.read_parquet(OUT / "features_train_v3.parquet")
    test = pd.read_parquet(OUT / "features_test_v3.parquet")
    print(f"train {len(train)}  test {len(test)}")
    print(f"train pos_rate {train.label.mean()*100:.2f}%  test pos_rate {test.label.mean()*100:.2f}%")
    print(f"total features: {len(FEATURE_COLS)} ({len(TECH_COLS)} tech + {len(V3_COLS)} v3)")

    # NaN 处理 — LightGBM 原生支持，但 inf 要先清
    for df in [train, test]:
        for c in FEATURE_COLS:
            df[c] = pd.to_numeric(df[c], errors='coerce')
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)

    X_train = train[FEATURE_COLS]
    y_train = train['label'].values
    X_test = test[FEATURE_COLS]
    y_test = test['label'].values

    pos_rate = y_train.mean()
    scale_pw = (1 - pos_rate) / pos_rate
    print(f"scale_pos_weight = {scale_pw:.1f}")

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pw,
        random_state=42,
        objective='binary',
        verbose=-1,
    )
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              categorical_feature=CATEGORICAL,
              callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False),
                         lgb.log_evaluation(period=50)])

    proba_test = model.predict_proba(X_test)[:, 1]
    proba_train = model.predict_proba(X_train)[:, 1]

    roc_te = roc_auc_score(y_test, proba_test)
    pr_te = average_precision_score(y_test, proba_test)
    roc_tr = roc_auc_score(y_train, proba_train)
    pr_tr = average_precision_score(y_train, proba_train)

    # M2 对比
    m2_metrics = {}
    m2_path = Path("output/uptrend_model_M2.pkl")
    if m2_path.exists():
        m2 = joblib.load(m2_path)
        m2_metrics = m2.get('metrics', {})

    print(f"\n=== 总体指标 ===")
    print(f"train ROC-AUC = {roc_tr:.4f}  PR-AUC = {pr_tr:.4f}")
    print(f"test  ROC-AUC = {roc_te:.4f}  PR-AUC = {pr_te:.4f}")
    if m2_metrics:
        print(f"\n  vs M2 baseline:")
        print(f"  test ROC-AUC: {m2_metrics['test_roc_auc']:.4f} → {roc_te:.4f}  Δ={roc_te-m2_metrics['test_roc_auc']:+.4f}")
        print(f"  test PR-AUC : {m2_metrics['test_pr_auc']:.4f} → {pr_te:.4f}  Δ={pr_te-m2_metrics['test_pr_auc']:+.4f}")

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
    top1 = scan_results[1]  # 1%
    print(f"Top 1% precision ratio vs baseline = {top1[3]/base_p:.2f}x")

    print(f"\n=== Feature importance (Top 15) ===")
    fi = pd.DataFrame({
        'feature': FEATURE_COLS,
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False)
    print(fi.head(15).to_string(index=False))

    joblib.dump({'model': model, 'feature_cols': FEATURE_COLS,
                 'categorical': CATEGORICAL,
                 'metrics': {
                     'train_roc_auc': float(roc_tr), 'train_pr_auc': float(pr_tr),
                     'test_roc_auc': float(roc_te), 'test_pr_auc': float(pr_te),
                 }}, MODEL_PATH)
    print(f"\nmodel saved → {MODEL_PATH}")

    # 报告
    lines = [
        f"# M3 LightGBM 评估报告 (v3 features)",
        "",
        f"## 数据",
        f"- train: {len(train)} bars (pos_rate {train.label.mean()*100:.2f}%, scale_pos_weight {scale_pw:.1f})",
        f"- test : {len(test)} bars (pos_rate {test.label.mean()*100:.2f}%)",
        f"- 特征数: {len(FEATURE_COLS)} ({len(TECH_COLS)} tech + {len(V3_COLS)} v3)",
        "",
        f"## 指标",
        f"- train ROC-AUC = **{roc_tr:.4f}**, PR-AUC = **{pr_tr:.4f}**",
        f"- test  ROC-AUC = **{roc_te:.4f}**, PR-AUC = **{pr_te:.4f}**",
    ]
    if m2_metrics:
        lines += [
            f"",
            f"## vs M2 baseline",
            f"| 指标 | M2 | M3 | Δ |",
            f"|---|---|---|---|",
            f"| test ROC-AUC | {m2_metrics['test_roc_auc']:.4f} | {roc_te:.4f} | {roc_te-m2_metrics['test_roc_auc']:+.4f} |",
            f"| test PR-AUC | {m2_metrics['test_pr_auc']:.4f} | {pr_te:.4f} | {pr_te-m2_metrics['test_pr_auc']:+.4f} |",
        ]
    lines += [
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
        f"- 目标 test PR-AUC 提升 ≥ 0.05 vs M2 → ",
    ]
    if m2_metrics:
        delta = pr_te - m2_metrics['test_pr_auc']
        lines.append(f"  实际 Δ = {delta:+.4f} → {'✅ PASS' if delta >= 0.05 else '⚠️ 提升不足'}")
    EVAL_REPORT.write_text('\n'.join(lines), encoding='utf-8')
    print(f"\n报告 → {EVAL_REPORT}")


if __name__ == '__main__':
    main()
