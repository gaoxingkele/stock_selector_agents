#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GP 因子挖掘 MVP — gplearn 符号回归在 22 维基础因子上找最佳组合公式

目的：
  - 替代 LightGBM 黑盒 v9_ml，得到可读公式
  - 实证 GP 框架可用，再按 7 级层级扩展（L2 / L5 / L6 缺口）

数据：与 train_quant_score_ml.py 同 panel (v7B+v7C 6931 行 × 22 特征)
切分：时序前 70% train / 后 30% val
fitness：daily spearman IC (cross-sectional)
算子：+, -, *, /, sqrt, log, abs, max, min
配置：population=500, generations=15, parsimony=0.001 (抑制公式膨胀)

输出：
  - output/gp_alpha_<timestamp>.txt  (最佳 5 个公式 + 评估指标)
  - 控制台 daily IC / RankIC 对比（vs wvma 单因子 / vs v9_ml）
"""
import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from gplearn.genetic import SymbolicRegressor
from gplearn.fitness import make_fitness
from scipy.stats import spearmanr

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent

FEATS = [
    "pattern_score", "trendline_score", "long_term_score",
    "weekly_kdj_k", "weekly_kdj_d", "weekly_rsi",
    "monthly_kdj_k", "monthly_kdj_d", "monthly_rsi",
    "adx", "mfi",
    "qlib_kmid", "qlib_klen", "qlib_kmid2", "qlib_kup", "qlib_klow",
    "qlib_ksft", "qlib_corr", "qlib_wvma", "qlib_rsqr", "qlib_slope", "qlib_rank",
]


def flatten(detail: dict) -> dict:
    out = {}
    for k, v in detail.items():
        if k == "qlib_factors" and isinstance(v, dict):
            for kk, vv in v.items():
                out[f"qlib_{kk}"] = vv
        elif isinstance(v, (int, float)):
            out[k] = v
    return out


def load_panel() -> pd.DataFrame:
    rows = []
    for f in [BASE/"output"/"backtest_history"/"results_v7B.json",
              BASE/"output"/"backtest_history"/"results_v7C.json"]:
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        for day in d:
            date = day["cutoff_date"]
            details = day.get("l1_details", {}) or {}
            perf = day.get("perf_l1") or {}
            stocks = perf.get("stocks", []) if isinstance(perf, dict) else []
            ret_map = {s["code"]: s.get("return_t5") for s in stocks}
            for code, det in details.items():
                r = ret_map.get(code)
                if r is None or not np.isfinite(r):
                    continue
                row = {"date": date, "code": code, "ret": float(r)}
                row.update(flatten(det))
                rows.append(row)
    return pd.DataFrame(rows).drop_duplicates(["date", "code"]).sort_values("date").reset_index(drop=True)


def daily_spearman_ic(scores: np.ndarray, returns: np.ndarray, dates: np.ndarray) -> float:
    """gplearn fitness：每日 cross-sectional spearman IC 的均值"""
    ics = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 5:
            continue
        s = scores[mask]
        r = returns[mask]
        if np.std(s) < 1e-9:
            continue
        c, _ = spearmanr(s, r)
        if np.isfinite(c):
            ics.append(c)
    return float(np.mean(ics)) if ics else 0.0


# 全局变量：gplearn 的 fitness 函数签名是 (y_true, y_pred, sample_weight)
# 但我们要按 date 分组算 IC，所以把 dates 存到全局
_DATES_GLOBAL = None

def _ic_fitness(y_true, y_pred, sample_weight):
    # gplearn 会用小数组 sanity check make_fitness；长度不一致时返回 0
    if _DATES_GLOBAL is None or len(y_true) != len(_DATES_GLOBAL):
        return 0.0
    return daily_spearman_ic(y_pred, y_true, _DATES_GLOBAL)


def main():
    print("加载 panel...")
    df = load_panel()
    feats_present = [f for f in FEATS if f in df.columns]
    print(f"  {len(df)} 行 × {len(feats_present)} 特征")

    df_X = df[feats_present].fillna(0)

    # 时序切分
    uniq = sorted(df["date"].unique())
    cutoff = uniq[int(len(uniq) * 0.7) - 1]
    tr = df[df["date"] <= cutoff]
    va = df[df["date"] >  cutoff]
    print(f"  train n={len(tr)}  val n={len(va)}")

    X_tr = df_X.loc[tr.index].values.astype(np.float64)
    y_tr = tr["ret"].values.astype(np.float64)
    X_va = df_X.loc[va.index].values.astype(np.float64)
    y_va = va["ret"].values.astype(np.float64)
    dates_tr = tr["date"].values
    dates_va = va["date"].values

    global _DATES_GLOBAL
    _DATES_GLOBAL = dates_tr  # gplearn fitness 在 train 集上评估

    fitness_fn = make_fitness(function=_ic_fitness, greater_is_better=True)

    print("\n开始 GP 搜索 (population=500, generations=15)...")
    t0 = time.time()
    sr = SymbolicRegressor(
        population_size=500,
        generations=15,
        function_set=("add", "sub", "mul", "div",
                       "sqrt", "log", "abs", "max", "min"),
        metric=fitness_fn,
        parsimony_coefficient=0.001,   # 抑制公式过于复杂
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        p_hoist_mutation=0.05,
        p_point_mutation=0.1,
        max_samples=0.9,                # 子样本以 0.9 比例
        verbose=1,
        feature_names=feats_present,
        random_state=42,
        n_jobs=1,
    )
    sr.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    print(f"\nGP 完成，耗时 {elapsed:.1f}s")

    # Top 5 个体
    top_indivs = sorted(sr._programs[-1], key=lambda p: p.fitness_, reverse=True)[:5]

    print("\n=== Top 5 GP 公式 ===")
    out_lines = ["# GP 因子挖掘结果\n", f"\n- 数据: v7B+v7C panel {len(df)} 行 × {len(feats_present)} 特征\n"]
    out_lines.append(f"- 切分: train n={len(tr)}, val n={len(va)} (cutoff {cutoff})\n")
    out_lines.append(f"- 算子: + - × / sqrt log abs max min\n")
    out_lines.append(f"- 配置: pop=500, gen=15, parsimony=0.001\n")
    out_lines.append(f"- 耗时: {elapsed:.1f}s\n\n")

    out_lines.append("## Top 5 公式 (按 train fitness)\n\n")
    for i, indiv in enumerate(top_indivs):
        # 在 val 集上评估
        _DATES_GLOBAL_save = _DATES_GLOBAL
        try:
            globals()["_DATES_GLOBAL"] = dates_va
            y_pred_va = indiv.execute(X_va)
            ic_va = daily_spearman_ic(y_pred_va, y_va, dates_va)
            ic_va_std = np.std([
                spearmanr(
                    y_pred_va[dates_va == d],
                    y_va[dates_va == d])[0]
                for d in np.unique(dates_va)
                if (dates_va == d).sum() >= 5
                and np.std(y_pred_va[dates_va == d]) > 1e-9
            ])
            icir_va = ic_va / (ic_va_std + 1e-9)
        finally:
            globals()["_DATES_GLOBAL"] = _DATES_GLOBAL_save

        ic_tr = indiv.fitness_
        line = (f"\n### #{i+1}\n"
                f"- 公式: `{str(indiv)}`\n"
                f"- Train IC = {ic_tr:+.4f}\n"
                f"- Val   RankIC = {ic_va:+.4f}, RankICIR = {icir_va:+.3f}\n"
                f"- 长度 = {indiv.length_}\n")
        out_lines.append(line)
        print(f"#{i+1} 长度={indiv.length_}  Train IC={ic_tr:+.4f}  Val RankIC={ic_va:+.4f}  Val ICIR={icir_va:+.3f}")
        print(f"     公式: {str(indiv)[:100]}")

    # 与 baseline 对比
    out_lines.append("\n## 对比 baseline (Val 集)\n\n")
    # wvma 单因子
    wvma_idx = feats_present.index("qlib_wvma") if "qlib_wvma" in feats_present else -1
    if wvma_idx >= 0:
        wvma_va = X_va[:, wvma_idx]
        ic_wvma = daily_spearman_ic(wvma_va, y_va, dates_va)
        out_lines.append(f"- 单因子 wvma         Val RankIC = {ic_wvma:+.4f}\n")

    # v9_ml LGBM
    try:
        import pickle
        bundle = pickle.load(open(BASE/"output"/"quant_score_ml_t5.pkl", "rb"))
        model = bundle["lgb"]
        feat_names = bundle["feature_names"]
        X_va_ml = np.array([[float(va.iloc[i][n]) if n in va.columns else 0.0
                              for n in feat_names] for i in range(len(va))])
        p_ml = model.predict(X_va_ml)
        ic_ml = daily_spearman_ic(p_ml, y_va, dates_va)
        out_lines.append(f"- v9_ml LGBM 融合分    Val RankIC = {ic_ml:+.4f}\n")
    except Exception as e:
        out_lines.append(f"- v9_ml 加载失败: {e}\n")

    # 写入
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = BASE / "output" / f"gp_alpha_{ts}.md"
    out_path.write_text("".join(out_lines), encoding="utf-8")
    print(f"\n→ {out_path}")


if __name__ == "__main__":
    main()
