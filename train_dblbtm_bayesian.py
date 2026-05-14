#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双底 贝叶斯 Logistic Regression (PyMC) — 小样本友好，输出后验分布 + 不确定性

特征 (精选 10 个)：
  形态自身: ll_uplift_pct, ll_time_gap, L_old_shadow_pct, L_old_vol_ratio
  技术:     rsi14, pct_in_60d, px_over_60d_high, vol_ratio_5_20,
            ret_10d, adx14

模型:
  p(y=1|x) = sigmoid(β0 + Σ βi * xi)
  β0 ~ Normal(logit(0.21), 1)      # 先验:基准 21% 正率
  βi ~ Normal(0, 0.5)              # 弱正则化先验

输出:
  - 每个样本 p 的后验均值 + 95% CI
  - 各特征系数 β 的后验分布
  - "保险"策略：CI 跨度 < 20pp 且均值 > 0.4 为可信正信号
"""
import os
import pickle
import sys, io
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ['PYTENSOR_FLAGS'] = 'cxx='  # 禁用 C++ 编译器警告

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except Exception:
    pass

BASE_DIR = Path(__file__).parent


SELECTED_FEATURES = [
    "ll_uplift_pct", "ll_time_gap", "L_old_shadow_pct", "L_old_vol_ratio",
    "rsi14", "pct_in_60d", "px_over_60d_high", "vol_ratio_5_20",
    "ret_10d", "adx14",
]


def eval_top(y, p, pct):
    k = max(1, int(len(p) * pct))
    return float(y[np.argsort(-p)[:k]].mean())


def load_data():
    """加载 d+0 特征 + 形态参数，返回 X (N, 10), y, dates"""
    d = np.load(BASE_DIR / "output" / "double_bottom_features_60m.npz",
                allow_pickle=True)
    X3d = d["X"].astype(np.float32)
    y = d["y"].astype(np.int32)
    dates = d["date"]
    codes = d["code"]
    feat_names = list(d["feature_names"])
    X_d0 = X3d[:, -1, :]   # 当日

    lbl = pd.read_parquet(BASE_DIR / "output" / "double_bottom_labels_60m.parquet")
    lbl["key"] = lbl["date"].astype(str) + "_" + lbl["code"].astype(str)
    lbl_by_key = lbl.set_index("key")

    keys = [f"{dt}_{c}" for dt, c in zip(dates, codes)]

    # 拼 X
    rows = []
    for i, k in enumerate(keys):
        row = {}
        # d+0 49 个中挑选
        for f in SELECTED_FEATURES:
            if f in feat_names:
                row[f] = float(X_d0[i, feat_names.index(f)])
            else:
                if k in lbl_by_key.index:
                    row[f] = float(lbl_by_key.loc[k, f]) if f in lbl_by_key.columns else 0.0
                else:
                    row[f] = 0.0
        rows.append(row)
    X = pd.DataFrame(rows)[SELECTED_FEATURES].values.astype(np.float32)
    X = np.where(np.isnan(X), 0.0, X)
    return X, y, dates


def main():
    X, y, dates = load_data()
    print(f"[加载] X={X.shape}  y pos={y.sum()} ({y.mean()*100:.1f}%)")

    # 时间切分
    train_end = "20241231"
    val_end   = "20250630"
    itr = np.where(dates <= train_end)[0]
    iva = np.where((dates > train_end) & (dates <= val_end))[0]
    ite = np.where(dates > val_end)[0]
    print(f"[切分] train {len(itr)}(+{y[itr].sum()})  "
          f"val {len(iva)}(+{y[iva].sum()})  test {len(ite)}(+{y[ite].sum()})")

    # 标准化（用 train stat）
    scaler = StandardScaler().fit(X[itr])
    Xn_tr = scaler.transform(X[itr])
    Xn_va = scaler.transform(X[iva])
    Xn_te = scaler.transform(X[ite])

    n_feat = X.shape[1]

    # 基准 logit
    base_rate = float(y[itr].mean())
    logit_base = float(np.log(base_rate / (1 - base_rate)))
    print(f"\n[贝叶斯模型] 基准正率 {base_rate:.3f}, logit={logit_base:+.3f}")
    print(f"  先验: β0 ~ Normal({logit_base:.2f}, 1.0), βi ~ Normal(0, 0.5)")

    with pm.Model() as model:
        beta0 = pm.Normal("beta0", mu=logit_base, sigma=1.0)
        beta  = pm.Normal("beta", mu=0, sigma=0.5, shape=n_feat)
        logit = beta0 + pm.math.dot(Xn_tr, beta)
        pm.Bernoulli("y_obs", logit_p=logit, observed=y[itr])

        # MCMC
        print("\n[MCMC] 采样中（双链 × 1000 + 500 burn-in）...")
        idata = pm.sample(1000, tune=500, chains=2, cores=1,
                          progressbar=False, target_accept=0.9,
                          random_seed=42)

    # 后验系数
    print(f"\n=== 后验系数（均值 / 95% CI）===")
    beta_samples = idata.posterior["beta"].values.reshape(-1, n_feat)   # (n_draws, F)
    beta0_samples = idata.posterior["beta0"].values.flatten()
    print(f"{'特征':<22} {'均值':>+8} {'P2.5':>+7} {'P97.5':>+7}")
    for i, f in enumerate(SELECTED_FEATURES):
        m = beta_samples[:, i].mean()
        lo, hi = np.percentile(beta_samples[:, i], [2.5, 97.5])
        sig = "*" if lo * hi > 0 else " "
        print(f"{f:<22} {m:>+8.3f} {lo:>+7.3f} {hi:>+7.3f} {sig}")
    print(f"{'intercept':<22} {beta0_samples.mean():>+8.3f} "
          f"{np.percentile(beta0_samples, 2.5):>+7.3f} "
          f"{np.percentile(beta0_samples, 97.5):>+7.3f}")

    # 预测
    def predict_post(X_):
        logits = beta0_samples[:, None] + X_ @ beta_samples.T   # (n_draws, N_samples).T
        # 上式 shape 是 (n_samples, n_draws) 对吗？让我改清楚
        # X_ shape (N, F), beta_samples shape (n_draws, F)
        # beta_samples.T shape (F, n_draws), X_ @ beta_samples.T shape (N, n_draws)
        logits = X_ @ beta_samples.T + beta0_samples[None, :]  # (N, n_draws)
        probs = 1.0 / (1.0 + np.exp(-logits))                   # (N, n_draws)
        p_mean = probs.mean(axis=1)
        p_lo   = np.percentile(probs, 2.5, axis=1)
        p_hi   = np.percentile(probs, 97.5, axis=1)
        return p_mean, p_lo, p_hi

    # 评估
    def eval_set(X_, y_, name):
        pm_mean, pm_lo, pm_hi = predict_post(X_)
        pr = average_precision_score(y_, pm_mean) if y_.sum() > 0 else np.nan
        roc = roc_auc_score(y_, pm_mean) if y_.sum() > 0 else np.nan
        result = {
            "name": name, "n": len(y_), "pos": int(y_.sum()),
            "pr_auc": pr, "roc_auc": roc,
            "p_top10": eval_top(y_, pm_mean, 0.10),
            "p_top20": eval_top(y_, pm_mean, 0.20),
            "p_top30": eval_top(y_, pm_mean, 0.30),
            "base": float(y_.mean()),
            "avg_ci_width": float((pm_hi - pm_lo).mean()),
            "p_mean": pm_mean, "p_lo": pm_lo, "p_hi": pm_hi,
        }
        return result

    m_tr = eval_set(Xn_tr, y[itr], "train")
    m_va = eval_set(Xn_va, y[iva], "val")
    m_te = eval_set(Xn_te, y[ite], "test")

    print(f"\n=== 贝叶斯 Metrics ===")
    for m in [m_tr, m_va, m_te]:
        print(f"{m['name']:<6}: PR={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} "
              f"P@top10%={m['p_top10']:.3f} P@top20%={m['p_top20']:.3f} "
              f"P@top30%={m['p_top30']:.3f} base={m['base']:.3f} "
              f"CI_width={m['avg_ci_width']:.3f}")

    # "保险"策略：高置信度信号（CI 窄 + 均值高）
    print(f"\n=== Test 段 保险策略 ===")
    p_mean = m_te["p_mean"]
    p_lo = m_te["p_lo"]
    p_hi = m_te["p_hi"]
    y_te = y[ite]
    ci_width = p_hi - p_lo

    # 规则: p_mean > 0.4 且 CI 宽度 < 0.25
    for thr, ci_max in [(0.4, 0.25), (0.4, 0.30), (0.5, 0.30), (0.3, 0.20)]:
        mask = (p_mean > thr) & (ci_width < ci_max)
        n_hit = int(mask.sum())
        if n_hit > 0:
            prec = float(y_te[mask].mean())
            print(f"  p_mean>{thr}, CI宽度<{ci_max}: {n_hit}/{len(y_te)}  "
                  f"命中率 {prec:.3f} (base {m_te['base']:.3f})")
        else:
            print(f"  p_mean>{thr}, CI宽度<{ci_max}: 0 命中")

    # 保存后验
    out_pkl = BASE_DIR / "output" / "bottom_baseline_model_dblbtm_bayesian.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump({
            "scaler": scaler,
            "beta_samples": beta_samples,
            "beta0_samples": beta0_samples,
            "feature_names": SELECTED_FEATURES,
        }, f)
    print(f"\n→ {out_pkl}")

    # Markdown 报告
    out_md = BASE_DIR / "output" / "bottom_dblbtm_bayesian_metrics.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# 双底 贝叶斯 Logistic Regression\n\n")
        f.write(f"- 特征: {len(SELECTED_FEATURES)} 个精选 (4 形态 + 6 技术)\n")
        f.write(f"- train {len(itr)}(+{y[itr].sum()}), val {len(iva)}(+{y[iva].sum()}), "
                f"test {len(ite)}(+{y[ite].sum()})\n")
        f.write(f"- 基准正率: {base_rate:.3f} (logit={logit_base:+.3f})\n")
        f.write(f"- 先验: β0~N({logit_base:.2f},1), βi~N(0,0.5)\n\n")
        f.write("## 后验系数\n\n")
        f.write("| 特征 | 均值 | 95% CI (低-高) | 显著性 |\n")
        f.write("|---|---:|---|---|\n")
        for i, ff in enumerate(SELECTED_FEATURES):
            m = beta_samples[:, i].mean()
            lo, hi = np.percentile(beta_samples[:, i], [2.5, 97.5])
            sig = "✓ 显著" if lo * hi > 0 else "—"
            f.write(f"| {ff} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {sig} |\n")
        f.write(f"\n## 对比 (Test 段)\n\n")
        f.write("| 模型 | PR-AUC | ROC | P@top10% | P@top20% | P@top30% | CI 宽 |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        f.write(f"| 原 LGB (784维) | 0.309 | 0.332 | 0.000 | 0.100 | 0.200 | — |\n")
        f.write(f"| LGB 降维 (53维) | 0.317 | 0.361 | 0.000 | 0.111 | 0.267 | — |\n")
        f.write(f"| LR L1 (53维) | 0.336 | 0.384 | 0.250 | 0.222 | 0.267 | — |\n")
        f.write(f"| **贝叶斯 LR (10维)** | **{m_te['pr_auc']:.3f}** | {m_te['roc_auc']:.3f} | "
                f"{m_te['p_top10']:.3f} | {m_te['p_top20']:.3f} | "
                f"{m_te['p_top30']:.3f} | {m_te['avg_ci_width']:.3f} |\n\n")
        f.write("## 保险策略 (Test 段)\n\n")
        f.write("| 阈值规则 | 命中数 | 命中率 | base | 提升 |\n")
        f.write("|---|---:|---:|---:|---|\n")
        for thr, ci_max in [(0.4, 0.25), (0.4, 0.30), (0.5, 0.30), (0.3, 0.20)]:
            mask = (p_mean > thr) & (ci_width < ci_max)
            n_hit = int(mask.sum())
            if n_hit > 0:
                prec = float(y_te[mask].mean())
                lift = prec / max(m_te["base"], 1e-6)
                f.write(f"| p>{thr}, CI宽<{ci_max} | {n_hit} | {prec:.3f} | "
                        f"{m_te['base']:.3f} | {lift:.2f}× |\n")
            else:
                f.write(f"| p>{thr}, CI宽<{ci_max} | 0 | — | — | — |\n")
    print(f"→ {out_md}")


if __name__ == "__main__":
    main()
