#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练 ML 融合分 (v9_ml) — 直接学 T+5 排序

把所有原始 L1 因子拼成 panel，用 LightGBM 学排序信号，替代手工权重的
quant_score_v6/v7B/v7C/v8。基于 docs/features/factor-health/factor_health_report
显示手工合成（特别 v7C 在池内 RankICIR=-0.386）严重失序。

输入: output/backtest_history/results_v7B.json + results_v7C.json
      合并去重后 ~9000 (date×code) 样本，60 个交易日

特征: 22 维基础因子（不含 quant_score_v6/v7B/v7C/v8 这些合成分，避免 leak）
  - pattern_score, trendline_score, long_term_score
  - weekly_kdj_k/d, weekly_rsi, monthly_kdj_k/d, monthly_rsi
  - adx, mfi
  - qlib_kmid/klen/kmid2/kup/klow/ksft/corr/wvma/rsqr/slope/rank

标签: ret_t5 ≥ 1.0% 为正（top win 阈值）

切分: 时序 70/30 (前期 train, 后期 val)

输出: output/quant_score_ml_t5.pkl
"""
import json
import sys
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent

# 22 维基础因子 (不用合成分)
FEATS = [
    "pattern_score", "trendline_score", "long_term_score",
    "weekly_kdj_k", "weekly_kdj_d", "weekly_rsi",
    "monthly_kdj_k", "monthly_kdj_d", "monthly_rsi",
    "adx", "mfi",
    "qlib_kmid", "qlib_klen", "qlib_kmid2", "qlib_kup", "qlib_klow",
    "qlib_ksft", "qlib_corr", "qlib_wvma", "qlib_rsqr", "qlib_slope", "qlib_rank",
]

POS_THRESH = 1.0  # ret_t5 >= 1% 为正样本


def flatten(detail: dict) -> dict:
    out = {}
    for k, v in detail.items():
        if k == "qlib_factors" and isinstance(v, dict):
            for kk, vv in v.items():
                out[f"qlib_{kk}"] = vv
        elif isinstance(v, (int, float)):
            out[k] = v
    return out


def load_panel(files: List[Path], horizon: str = "return_t5") -> pd.DataFrame:
    rows = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        for day in d:
            date = day["cutoff_date"]
            details = day.get("l1_details", {}) or {}
            perf = day.get("perf_l1") or {}
            stocks = perf.get("stocks", []) if isinstance(perf, dict) else []
            ret_map = {s["code"]: s.get(horizon) for s in stocks}
            for code, det in details.items():
                r = ret_map.get(code)
                if r is None or not np.isfinite(r):
                    continue
                row = {"date": date, "code": code, "ret": float(r)}
                row.update(flatten(det))
                rows.append(row)
    df = pd.DataFrame(rows).drop_duplicates(["date", "code"])
    return df.sort_values("date").reset_index(drop=True)


def daily_ic(scores: np.ndarray, returns: np.ndarray, dates: np.ndarray,
              method: str = "spearman") -> Tuple[float, float]:
    """每日横截面 IC，返回 (mean, std)"""
    ics = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 5:
            continue
        s = scores[mask]
        r = returns[mask]
        if np.std(s) < 1e-9:
            continue
        if method == "spearman":
            c, _ = spearmanr(s, r)
        else:
            c = np.corrcoef(s, r)[0, 1]
        if np.isfinite(c):
            ics.append(float(c))
    if not ics:
        return 0.0, 0.0
    return float(np.mean(ics)), float(np.std(ics))


def main():
    sources = [
        BASE / "output" / "backtest_history" / "results_v7B.json",
        BASE / "output" / "backtest_history" / "results_v7C.json",
    ]
    sources = [f for f in sources if f.exists()]
    print(f"加载 {len(sources)} 个 results 文件:")
    for f in sources:
        print(f"  - {f.name}")

    df = load_panel(sources, horizon="return_t5")
    print(f"\nPanel: {len(df)} 行 (date×code 唯一)")
    print(f"  日期范围: {df['date'].min()} ~ {df['date'].max()} ({df['date'].nunique()} 天)")
    print(f"  特征覆盖: {sum(f in df.columns for f in FEATS)}/{len(FEATS)}")

    # 缺失填 0
    feats_present = [f for f in FEATS if f in df.columns]
    df_X = df[feats_present].fillna(0)
    df["label"] = (df["ret"] >= POS_THRESH).astype(int)

    # 时序切分: 前 70% 日期 train, 后 30% val
    uniq_dates = sorted(df["date"].unique())
    split_idx = int(len(uniq_dates) * 0.7)
    cutoff = uniq_dates[split_idx - 1] if split_idx > 0 else uniq_dates[0]
    tr = df[df["date"] <= cutoff]
    va = df[df["date"] >  cutoff]
    print(f"\n切分:")
    print(f"  train n={len(tr)} pos={int(tr['label'].sum())} ({tr['label'].mean():.1%})  日期≤{cutoff}")
    print(f"  val   n={len(va)} pos={int(va['label'].sum())} ({va['label'].mean():.1%})  日期 >{cutoff}")

    X_tr = df_X.loc[tr.index].values.astype(np.float32)
    y_tr = tr["label"].values.astype(np.int32)
    X_va = df_X.loc[va.index].values.astype(np.float32)
    y_va = va["label"].values.astype(np.int32)

    # LightGBM 二分类
    pw = (y_tr == 0).sum() / max(y_tr.sum(), 1)
    d_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=feats_present)
    d_va = lgb.Dataset(X_va, label=y_va, feature_name=feats_present, reference=d_tr)
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.04,
        "num_leaves": 6,
        "max_depth": 4,
        "min_child_samples": 30,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 3,
        "scale_pos_weight": pw,
        "lambda_l2": 0.5,
        "verbose": -1,
    }
    print(f"\n训练 LightGBM (pos_weight={pw:.2f})...")
    model = lgb.train(
        params, d_tr, num_boost_round=300,
        valid_sets=[d_tr, d_va], valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(30, verbose=False)])

    # 评估
    p_tr = model.predict(X_tr)
    p_va = model.predict(X_va)

    pr_tr = average_precision_score(y_tr, p_tr)
    pr_va = average_precision_score(y_va, p_va)
    roc_tr = roc_auc_score(y_tr, p_tr)
    roc_va = roc_auc_score(y_va, p_va)

    # daily IC (排序质量)
    ic_tr, ic_tr_std = daily_ic(p_tr, tr["ret"].values, tr["date"].values, "spearman")
    ic_va, ic_va_std = daily_ic(p_va, va["ret"].values, va["date"].values, "spearman")

    print(f"\n=== 评估 ===")
    print(f"  Train PR-AUC={pr_tr:.4f}  ROC={roc_tr:.4f}  RankIC={ic_tr:+.4f}±{ic_tr_std:.4f}  ICIR={ic_tr/(ic_tr_std+1e-9):.3f}")
    print(f"  Val   PR-AUC={pr_va:.4f}  ROC={roc_va:.4f}  RankIC={ic_va:+.4f}±{ic_va_std:.4f}  ICIR={ic_va/(ic_va_std+1e-9):.3f}")

    # vs baseline (单因子 wvma) 对比
    if "qlib_wvma" in feats_present:
        wvma_va = va["qlib_wvma"].fillna(0).values
        ic_wvma, ic_wvma_std = daily_ic(wvma_va, va["ret"].values, va["date"].values, "spearman")
        print(f"  Val   单因子 wvma 对照: RankIC={ic_wvma:+.4f}  ICIR={ic_wvma/(ic_wvma_std+1e-9):.3f}")

    # 特征重要性
    imp = model.feature_importance(importance_type="gain")
    imp_pairs = sorted(zip(feats_present, imp), key=lambda x: -x[1])
    print(f"\n=== 特征重要性 (gain) Top 10 ===")
    for f, g in imp_pairs[:10]:
        print(f"  {f:20s}  {g:.0f}")

    # 保存
    out_pkl = BASE / "output" / "quant_score_ml_t5.pkl"
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "lgb": model,
        "feature_names": feats_present,
        "horizon": "t5",
        "pos_thresh": POS_THRESH,
        "metrics": {
            "val_pr_auc": pr_va, "val_roc": roc_va,
            "val_rankic": ic_va, "val_rankicir": ic_va / (ic_va_std + 1e-9),
            "train_n": len(tr), "val_n": len(va),
        },
    }
    with open(out_pkl, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\n→ {out_pkl}")


if __name__ == "__main__":
    main()
