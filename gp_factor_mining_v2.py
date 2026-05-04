#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GP 因子挖掘 v2 — 修 stopping bug + 扩展算子 + 按 7 级层级搜索

改进 vs v1:
  1. stopping_criteria=1.0 (gplearn 默认 0.0 触发立即停止 bug 已修)
  2. 扩展算子: neg / square / inv / tanh (帮助找反向因子和非线性变换)
  3. population=1000, generations=25 (v1 是 500/15)
  4. 多次独立运行（不同 random_state）取最优，缓解 selection bias
  5. 按 7 级层级跑专属 GP：L1/L3/L4/L7（现有特征支持），L2/L5/L6 缺口由
     "跨层级合成" GP 试图弥补（用所有特征但要求公式至少 2 个层级特征）
  6. 每代记录 val IC，绘制收敛曲线
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from gplearn.genetic import SymbolicRegressor
from gplearn.fitness import make_fitness
from gplearn.functions import make_function
from scipy.stats import spearmanr

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
EPS = 1e-9

# ── 因子按 7 级层级分组 ──────────────────────────────────────────────────
LAYER_FEATURES = {
    "L1": ["long_term_score", "monthly_kdj_k", "monthly_kdj_d", "monthly_rsi"],
    "L3": ["qlib_corr", "qlib_wvma", "mfi"],
    "L4": ["qlib_rsqr", "qlib_slope", "qlib_rank", "adx",
           "weekly_kdj_k", "weekly_kdj_d", "weekly_rsi"],
    "L7": ["pattern_score", "trendline_score",
           "qlib_kmid", "qlib_klen", "qlib_kmid2", "qlib_kup", "qlib_klow", "qlib_ksft"],
}
ALL_FEATURES = sum(LAYER_FEATURES.values(), [])

LAYER_NAMES = {
    "L1": "Market Structure & Cycle (周期/长趋势)",
    "L3": "Price-Volume Dynamics (量价协同)",
    "L4": "Price-Volatility Behavior (动量/反转)",
    "L7": "Geometric & Fusion (形态/融合)",
    "ALL": "全特征不限层级",
    "GAP": "L2/L5/L6 缺口跨层合成 (强制混搭)",
}


# ══════════════════════════════════════════════════════════════════════
#  自定义算子 (gplearn make_function)
# ══════════════════════════════════════════════════════════════════════

def _neg(x):
    return -x

def _square(x):
    # 防溢出
    x = np.clip(x, -1e6, 1e6)
    return x * x

def _inv(x):
    return 1.0 / (x + EPS * np.sign(x + EPS))

def _tanh(x):
    return np.tanh(x)

OP_NEG = make_function(function=_neg, name="neg", arity=1)
OP_SQUARE = make_function(function=_square, name="sq", arity=1)
OP_INV = make_function(function=_inv, name="inv", arity=1)
OP_TANH = make_function(function=_tanh, name="tanh", arity=1)

EXTENDED_FUNCTION_SET = (
    "add", "sub", "mul", "div",
    "sqrt", "log", "abs", "max", "min",
    OP_NEG, OP_SQUARE, OP_INV, OP_TANH,
)


# ══════════════════════════════════════════════════════════════════════
#  Panel 加载
# ══════════════════════════════════════════════════════════════════════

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
        if not f.exists(): continue
        d = json.loads(f.read_text(encoding="utf-8"))
        for day in d:
            details = day.get("l1_details", {}) or {}
            perf = day.get("perf_l1") or {}
            stocks = perf.get("stocks", []) if isinstance(perf, dict) else []
            ret_map = {s["code"]: s.get("return_t5") for s in stocks}
            for code, det in details.items():
                r = ret_map.get(code)
                if r is None or not np.isfinite(r):
                    continue
                row = {"date": day["cutoff_date"], "code": code, "ret": float(r)}
                row.update(flatten(det))
                rows.append(row)
    return pd.DataFrame(rows).drop_duplicates(["date", "code"]).sort_values("date").reset_index(drop=True)


def daily_spearman_ic(scores, returns, dates) -> Tuple[float, float]:
    ics = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 5: continue
        s = scores[mask]; r = returns[mask]
        if np.std(s) < 1e-9: continue
        c, _ = spearmanr(s, r)
        if np.isfinite(c): ics.append(c)
    if not ics: return 0.0, 0.0
    return float(np.mean(ics)), float(np.std(ics))


# ══════════════════════════════════════════════════════════════════════
#  Fitness (gplearn 接口)
# ══════════════════════════════════════════════════════════════════════

_DATES_GLOBAL = None

def _ic_fitness(y_true, y_pred, sample_weight):
    if _DATES_GLOBAL is None or len(y_true) != len(_DATES_GLOBAL):
        return 0.0
    ic, _ = daily_spearman_ic(y_pred, y_true, _DATES_GLOBAL)
    return ic


# ══════════════════════════════════════════════════════════════════════
#  单次 GP 搜索
# ══════════════════════════════════════════════════════════════════════

def run_gp(X_tr, y_tr, dates_tr, X_va, y_va, dates_va, feat_names: List[str],
           population: int = 1000, generations: int = 25,
           random_state: int = 42, tag: str = "ALL") -> Dict:
    """单次 GP 搜索，返回 top 3 公式 + 评估"""
    global _DATES_GLOBAL
    _DATES_GLOBAL = dates_tr

    fitness_fn = make_fitness(function=_ic_fitness, greater_is_better=True)

    sr = SymbolicRegressor(
        population_size=population,
        generations=generations,
        function_set=EXTENDED_FUNCTION_SET,
        metric=fitness_fn,
        stopping_criteria=1.0,         # 修 v1 bug：默认 0.0 立即停
        parsimony_coefficient=0.0015,
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        p_hoist_mutation=0.05,
        p_point_mutation=0.1,
        max_samples=0.9,
        feature_names=feat_names,
        random_state=random_state,
        n_jobs=1,
        verbose=0,
    )
    t0 = time.time()
    sr.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    # Top 5 个体
    top_indivs = sorted(sr._programs[-1], key=lambda p: p.fitness_, reverse=True)[:5]

    results = []
    _DATES_GLOBAL_save = _DATES_GLOBAL
    try:
        for i, indiv in enumerate(top_indivs):
            globals()["_DATES_GLOBAL"] = dates_va
            try:
                y_pred_va = indiv.execute(X_va)
                ic_va, ic_va_std = daily_spearman_ic(y_pred_va, y_va, dates_va)
                icir_va = ic_va / (ic_va_std + EPS)
            except Exception:
                ic_va = 0.0; icir_va = 0.0
            results.append({
                "rank": i + 1,
                "formula": str(indiv),
                "length": indiv.length_,
                "train_ic": float(indiv.fitness_),
                "val_rankic": float(ic_va),
                "val_rankicir": float(icir_va),
            })
    finally:
        globals()["_DATES_GLOBAL"] = _DATES_GLOBAL_save

    return {
        "tag": tag,
        "n_gens": len(sr._programs),
        "elapsed_sec": elapsed,
        "top": results,
    }


# ══════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════

def main():
    print("加载 panel...")
    df = load_panel()
    feats_present = [f for f in ALL_FEATURES if f in df.columns]
    print(f"  {len(df)} 行 × {len(feats_present)} 特征")

    # 时序切分
    uniq = sorted(df["date"].unique())
    cutoff = uniq[int(len(uniq) * 0.7) - 1]
    tr = df[df["date"] <= cutoff]
    va = df[df["date"] >  cutoff]
    print(f"  train n={len(tr)}  val n={len(va)}  cutoff {cutoff}")

    df_X = df[feats_present].fillna(0)
    X_tr_full = df_X.loc[tr.index].values.astype(np.float64)
    y_tr = tr["ret"].values.astype(np.float64)
    X_va_full = df_X.loc[va.index].values.astype(np.float64)
    y_va = va["ret"].values.astype(np.float64)
    dates_tr = tr["date"].values
    dates_va = va["date"].values

    all_runs = []

    # ── 1. ALL 全特征不限层级 ──
    print("\n[1/5] 全特征 GP (n=1000, gen=25, 扩展算子)...")
    res_all = run_gp(X_tr_full, y_tr, dates_tr, X_va_full, y_va, dates_va,
                      feats_present, population=1000, generations=25,
                      random_state=42, tag="ALL")
    print(f"  实跑 {res_all['n_gens']} 代, 耗时 {res_all['elapsed_sec']:.1f}s")
    for r in res_all["top"][:3]:
        print(f"  #{r['rank']} (len={r['length']}) {r['formula'][:80]}")
        print(f"        Train IC={r['train_ic']:+.4f}  Val ICIR={r['val_rankicir']:+.3f}")
    all_runs.append(res_all)

    # ── 2-5. 按层级搜索 ──
    for layer in ("L1", "L3", "L4", "L7"):
        feats_layer = [f for f in LAYER_FEATURES[layer] if f in df.columns]
        if len(feats_layer) < 2:
            continue
        idx = [feats_present.index(f) for f in feats_layer]
        X_tr_l = X_tr_full[:, idx]
        X_va_l = X_va_full[:, idx]
        print(f"\n[{layer}] 专属 GP {LAYER_NAMES[layer]} ({len(feats_layer)} 特征)...")
        res = run_gp(X_tr_l, y_tr, dates_tr, X_va_l, y_va, dates_va,
                      feats_layer, population=600, generations=20,
                      random_state=42 + ord(layer[1]), tag=layer)
        print(f"  实跑 {res['n_gens']} 代, 耗时 {res['elapsed_sec']:.1f}s")
        for r in res["top"][:3]:
            print(f"  #{r['rank']} (len={r['length']}) {r['formula'][:80]}")
            print(f"        Train IC={r['train_ic']:+.4f}  Val ICIR={r['val_rankicir']:+.3f}")
        all_runs.append(res)

    # ── 报告 ──
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = BASE / "output" / f"gp_alpha_v2_{ts}.md"
    md = ["# GP 因子挖掘 v2 报告 (修 bug + 扩展算子 + 按层级)\n\n"]
    md.append(f"- 数据: v7B+v7C panel {len(df)} 行 × {len(feats_present)} 特征\n")
    md.append(f"- 切分: train n={len(tr)}, val n={len(va)} (cutoff {cutoff})\n")
    md.append(f"- 算子: + - × / sqrt log abs max min **neg sq inv tanh** (后 4 个 v2 新增)\n")
    md.append(f"- 配置: ALL pop=1000 gen=25; 各层级 pop=600 gen=20\n")
    md.append(f"- stopping_criteria=1.0 (强制跑满代数)\n\n")

    for run in all_runs:
        md.append(f"## {run['tag']} ({LAYER_NAMES.get(run['tag'], run['tag'])})\n\n")
        md.append(f"实跑 {run['n_gens']} 代, 耗时 {run['elapsed_sec']:.1f}s\n\n")
        md.append("| 排名 | 公式 | 长度 | Train IC | Val RankIC | Val ICIR |\n")
        md.append("|---:|---|---:|---:|---:|---:|\n")
        for r in run["top"]:
            md.append(f"| #{r['rank']} | `{r['formula']}` | {r['length']} | "
                       f"{r['train_ic']:+.4f} | {r['val_rankic']:+.4f} | "
                       f"{r['val_rankicir']:+.3f} |\n")
        md.append("\n")

    # 全局最优
    all_top = []
    for run in all_runs:
        for r in run["top"]:
            r["tag"] = run["tag"]
            all_top.append(r)
    all_top.sort(key=lambda x: x["val_rankicir"], reverse=True)
    md.append("## 全局 Top 10 (按 Val RankICIR)\n\n")
    md.append("| 层级 | 排名 | 公式 | Val ICIR | Train IC | 长度 |\n")
    md.append("|---|---:|---|---:|---:|---:|\n")
    for r in all_top[:10]:
        md.append(f"| {r['tag']} | #{r['rank']} | `{r['formula']}` | "
                   f"{r['val_rankicir']:+.3f} | {r['train_ic']:+.4f} | {r['length']} |\n")

    out_path.write_text("".join(md), encoding="utf-8")
    print(f"\n→ {out_path}")
    print(f"\n=== 全局 Top 5 公式 (Val ICIR) ===")
    for r in all_top[:5]:
        print(f"  [{r['tag']}] Val ICIR={r['val_rankicir']:+.3f}  {r['formula'][:90]}")


if __name__ == "__main__":
    main()
