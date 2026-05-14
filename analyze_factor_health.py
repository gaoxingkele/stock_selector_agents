#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因子健康度诊断 (CogAlpha 5 指标 + 7 级层级)

输入: output/backtest_history/results_v7C.json (60 天 × 80 票 × 全因子)
输出: docs/features/factor-health/factor_health_report_<date>.md

5 指标:
  - IC      = mean(daily_pearson_corr(factor, return))
  - RankIC  = mean(daily_spearman_corr(factor, return))
  - ICIR    = IC / std(daily_IC)        # 稳定性
  - RankICIR= RankIC / std(daily_RankIC)
  - MI      = mutual_info_regression(factor, return)  # 非线性

7 级层级 (论文映射):
  L1 Market Structure & Cycle
  L2 Tail Risk & Fragility
  L3 Price-Volume Dynamics
  L4 Price-Volatility Behavior
  L5 Multi-Scale Complexity
  L6 Stability & Regime-Gating
  L7 Geometric & Fusion
"""
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
DEFAULT_RESULTS = BASE / "output" / "backtest_history" / "results_v7C.json"
OUT_DIR = BASE / "docs" / "features" / "factor-health"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 因子 → 7 级层级 (基于论文 Section 3.1 + 我们的因子语义)
FACTOR_LEVEL: Dict[str, str] = {
    # L1 Market Structure & Cycle: 长期趋势、周期
    "long_term_score":      "L1",
    "monthly_kdj_k":        "L1",
    "monthly_kdj_d":        "L1",
    "monthly_rsi":          "L1",
    # L2 Tail Risk & Fragility: 暴跌前兆、尾部风险
    "downside_vol_20d":     "L2",
    "max_dd_60d":           "L2",
    "tail_left_5pct_60d":   "L2",
    # L3 Price-Volume Dynamics: 量价协同、流动性
    "qlib_corr":            "L3",
    "qlib_wvma":            "L3",
    "mfi":                  "L3",
    # L4 Price-Volatility Behavior: 动量/反转/趋势强度
    "qlib_rsqr":            "L4",
    "qlib_slope":           "L4",
    "qlib_rank":            "L4",
    "adx":                  "L4",
    "weekly_rsi":           "L4",
    "weekly_kdj_k":         "L4",
    "weekly_kdj_d":         "L4",
    # L5 Multi-Scale Complexity: 跨尺度不规则性
    "vol_ratio_5_20d":      "L5",
    "hurst_60d":            "L5",
    # L6 Stability & Regime-Gating: 稳定性 + regime 门控
    "vol_z_60d":            "L6",
    "sign_entropy_20d":     "L6",
    # L7 Geometric & Fusion: 形态/K线/融合
    "pattern_score":        "L7",
    "trendline_score":      "L7",
    "qlib_kmid":            "L7",
    "qlib_klen":            "L7",
    "qlib_kmid2":           "L7",
    "qlib_kup":             "L7",
    "qlib_klow":            "L7",
    "qlib_ksft":            "L7",
    # 综合分（融合层）
    "quant_score":          "L7_FUSED",
    "quant_score_v7B":      "L7_FUSED",
    "quant_score_v7C":      "L7_FUSED",
}

LEVEL_NAMES = {
    "L1": "Market Structure & Cycle (周期/长趋势)",
    "L2": "Tail Risk & Fragility (尾部风险)",
    "L3": "Price-Volume Dynamics (量价协同)",
    "L4": "Price-Volatility Behavior (动量/反转)",
    "L5": "Multi-Scale Complexity (跨尺度复杂度)",
    "L6": "Stability & Regime-Gating (稳定性/regime门控)",
    "L7": "Geometric & Fusion (形态/融合)",
    "L7_FUSED": "Geometric & Fusion - 综合分",
}


def flatten_factors(detail: dict) -> dict:
    """把 l1_details[code] 里的嵌套 qlib_factors 展平到顶层"""
    out = {}
    for k, v in detail.items():
        if k == "qlib_factors" and isinstance(v, dict):
            for kk, vv in v.items():
                out[f"qlib_{kk}"] = vv
        elif isinstance(v, (int, float)) and k != "rec_close":
            out[k] = v
    return out


def load_panel(results_path: Path, return_horizon: str = "return_t5") -> pd.DataFrame:
    """读 results.json，构建 (date, code) × factors + future_return 的长表。"""
    data = json.loads(results_path.read_text(encoding="utf-8"))

    rows = []
    for day in data:
        date = day["cutoff_date"]
        l1d = day.get("l1_details", {}) or {}
        perf = day.get("perf_l1") or {}
        stocks = perf.get("stocks", []) if isinstance(perf, dict) else []
        ret_map = {s["code"]: s.get(return_horizon) for s in stocks}

        for code, det in l1d.items():
            r = ret_map.get(code)
            if r is None or not np.isfinite(r):
                continue
            row = {"date": date, "code": code, "ret": float(r)}
            row.update(flatten_factors(det))
            rows.append(row)

    df = pd.DataFrame(rows)
    return df


def daily_corr(df: pd.DataFrame, factor: str, method: str = "pearson") -> List[float]:
    """每日 (date 内) 计算 factor vs ret 的相关系数"""
    out = []
    for date, grp in df.groupby("date"):
        grp = grp.dropna(subset=[factor, "ret"])
        if len(grp) < 5:
            continue
        if grp[factor].std() < 1e-9:  # 因子全相同
            continue
        try:
            if method == "pearson":
                c, _ = pearsonr(grp[factor], grp["ret"])
            else:
                c, _ = spearmanr(grp[factor], grp["ret"])
            if np.isfinite(c):
                out.append(float(c))
        except Exception:
            pass
    return out


def factor_metrics(df: pd.DataFrame, factor: str) -> dict:
    """计算单因子 5 指标"""
    ic_daily = daily_corr(df, factor, "pearson")
    rankic_daily = daily_corr(df, factor, "spearman")

    if not ic_daily or not rankic_daily:
        return {"factor": factor, "n_days": 0,
                "IC": np.nan, "RankIC": np.nan,
                "ICIR": np.nan, "RankICIR": np.nan, "MI": np.nan,
                "n_samples": 0, "ic_t": np.nan}

    ic_mean = float(np.mean(ic_daily))
    ic_std  = float(np.std(ic_daily))
    rankic_mean = float(np.mean(rankic_daily))
    rankic_std  = float(np.std(rankic_daily))

    # MI
    sub = df.dropna(subset=[factor, "ret"])
    if len(sub) > 30:
        try:
            mi = float(mutual_info_regression(
                sub[[factor]].values, sub["ret"].values,
                random_state=42, n_neighbors=5)[0])
        except Exception:
            mi = np.nan
    else:
        mi = np.nan

    # IC t 统计 (h0: IC=0)
    ic_t = ic_mean / (ic_std / np.sqrt(len(ic_daily))) if ic_std > 1e-9 else np.nan

    return {
        "factor": factor,
        "n_days": len(ic_daily),
        "n_samples": len(sub),
        "IC":     round(ic_mean, 4),
        "RankIC": round(rankic_mean, 4),
        "ICIR":   round(ic_mean / ic_std, 3) if ic_std > 1e-9 else np.nan,
        "RankICIR": round(rankic_mean / rankic_std, 3) if rankic_std > 1e-9 else np.nan,
        "MI":     round(mi, 4) if np.isfinite(mi) else np.nan,
        "ic_t":   round(ic_t, 2) if np.isfinite(ic_t) else np.nan,
    }


def correlation_matrix(df: pd.DataFrame, factors: List[str]) -> pd.DataFrame:
    """因子两两相关性 (用于发现冗余)"""
    sub = df[factors].dropna()
    return sub.corr(method="spearman")


def main():
    results_path = DEFAULT_RESULTS
    if len(sys.argv) > 1:
        results_path = Path(sys.argv[1])
    if not results_path.exists():
        print(f"[错误] 找不到 {results_path}")
        sys.exit(1)

    print(f"加载: {results_path.name}")

    # 多 horizon 横向对比
    horizons = ["return_t3", "return_t5", "return_t10", "return_t20"]
    horizon_metrics: Dict[str, pd.DataFrame] = {}

    for h in horizons:
        df = load_panel(results_path, return_horizon=h)
        if df.empty:
            print(f"  [跳过] {h}: 无数据")
            continue
        print(f"  {h}: 样本 {len(df)} (date×code)，"
              f"日期 {df['date'].nunique()}，因子列 {len(df.columns)-3}")

        # 自动发现因子列 (排除 date/code/ret)
        skip = {"date", "code", "ret", "rec_close"}
        all_factors = [c for c in df.columns if c not in skip
                       and pd.api.types.is_numeric_dtype(df[c])]

        rows = [factor_metrics(df, f) for f in all_factors]
        m = pd.DataFrame(rows).set_index("factor")
        m["level"] = m.index.map(lambda f: FACTOR_LEVEL.get(f, "?"))
        m = m.sort_values("RankICIR", ascending=False, na_position="last")
        horizon_metrics[h] = m

    # ─── 报告生成 ───────────────────────────────────────────
    today = datetime.now().strftime("%Y%m%d")
    md_path = OUT_DIR / f"factor_health_report_{today}.md"
    md = []
    md.append(f"# 因子健康度报告 (CogAlpha 5 指标 × 7 级层级)\n")
    md.append(f"\n- 数据源: `{results_path.name}` ({len(json.loads(results_path.read_text(encoding='utf-8')))} 个交易日)")
    md.append(f"\n- 生成时间: {today}")
    md.append(f"\n- 评估指标: IC / RankIC / ICIR / RankICIR / MI（论文 CogAlpha §3.4）\n")

    # 主表: 以 T+5 为主，每行加各 horizon RankIC 对比
    main_h = "return_t5"
    if main_h in horizon_metrics:
        m = horizon_metrics[main_h].copy()

        md.append(f"\n## 一、单因子 5 指标 (主 horizon: T+5)\n\n")
        md.append("按 RankICIR 降序。**RankICIR > 0.3 视为有效**（论文 60th percentile≈0.05+ 是合格、80th 是 elite）。\n\n")
        md.append("| 因子 | 层级 | RankIC | RankICIR | IC | ICIR | MI | ic_t | n_days |\n")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for f, row in m.iterrows():
            lvl = row["level"]
            md.append(f"| {f} | {lvl} | {row['RankIC']:+.4f} | {row['RankICIR']:+.3f} | "
                      f"{row['IC']:+.4f} | {row['ICIR']:+.3f} | {row['MI']:.4f} | "
                      f"{row['ic_t']:+.2f} | {row['n_days']} |\n")

        # ─ 多 horizon 对比表 ────────────────────────────────
        md.append(f"\n## 二、多 horizon RankIC 对比\n\n")
        cols = []
        for h in horizons:
            if h in horizon_metrics:
                hm = horizon_metrics[h][["RankIC", "RankICIR"]].rename(
                    columns={"RankIC": f"RankIC_{h.split('_t')[1]}d",
                             "RankICIR": f"RankICIR_{h.split('_t')[1]}d"})
                cols.append(hm)
        if cols:
            wide = cols[0].join(cols[1:], how="outer")
            wide["level"] = wide.index.map(lambda f: FACTOR_LEVEL.get(f, "?"))
            wide = wide.sort_values(f"RankICIR_5d", ascending=False, na_position="last")
            md.append("| 因子 | 层级 | "
                      + " | ".join([c for c in wide.columns if c != "level"]) + " |\n")
            md.append("|---|---|" + "---:|" * (len(wide.columns) - 1) + "\n")
            for f, row in wide.iterrows():
                lvl = row["level"]
                vals = " | ".join(
                    f"{row[c]:+.3f}" if isinstance(row[c], float) and np.isfinite(row[c]) else "—"
                    for c in wide.columns if c != "level")
                md.append(f"| {f} | {lvl} | {vals} |\n")

        # ─ 7 级层级覆盖 ────────────────────────────────────
        md.append(f"\n## 三、7 级层级覆盖审计\n\n")
        m_main = horizon_metrics[main_h].copy()
        coverage: Dict[str, list] = {lvl: [] for lvl in LEVEL_NAMES}
        for f, row in m_main.iterrows():
            lvl = row["level"]
            if lvl in coverage:
                coverage[lvl].append((f, row["RankIC"], row["RankICIR"]))

        md.append("| 层级 | 名称 | 因子数 | 最优因子 | 最优 RankICIR |\n")
        md.append("|---|---|---:|---|---:|\n")
        for lvl, name in LEVEL_NAMES.items():
            facs = coverage[lvl]
            if not facs:
                md.append(f"| {lvl} | {name} | **0 ❌** | — | — |\n")
            else:
                best = max(facs, key=lambda x: x[2] if np.isfinite(x[2]) else -99)
                md.append(f"| {lvl} | {name} | {len(facs)} | {best[0]} | {best[2]:+.3f} |\n")

        # ─ 因子两两相关性 (Top 8) ────────────────────────
        md.append(f"\n## 四、Top 8 因子相关性矩阵 (Spearman)\n\n")
        top8 = list(m_main.head(8).index)
        df_main = load_panel(results_path, return_horizon=main_h)
        cm = correlation_matrix(df_main, top8)
        md.append("| | " + " | ".join(top8) + " |\n")
        md.append("|---|" + "---|" * len(top8) + "\n")
        for f in top8:
            md.append(f"| {f} | " + " | ".join(
                f"{cm.loc[f, g]:.2f}" for g in top8) + " |\n")

        # ─ 自动判读 ────────────────────────────────────────
        md.append(f"\n## 五、自动判读\n\n")
        # 失效因子 (RankICIR 接近 0 或负)
        dead = m_main[(m_main["RankICIR"].abs() < 0.1) | m_main["RankICIR"].isna()]
        md.append(f"### 5.1 候选失效因子 (|RankICIR| < 0.1，共 {len(dead)})\n")
        if not dead.empty:
            md.append("| 因子 | RankIC | RankICIR | MI |\n|---|---:|---:|---:|\n")
            for f, row in dead.iterrows():
                md.append(f"| {f} | {row['RankIC']:+.4f} | {row['RankICIR']:+.3f} | {row['MI']:.4f} |\n")

        # 反向因子 (RankIC 显著负)
        inv = m_main[m_main["RankIC"] < -0.02]
        md.append(f"\n### 5.2 反向因子候选 (RankIC < -0.02，可考虑取负，共 {len(inv)})\n")
        if not inv.empty:
            md.append("| 因子 | RankIC | RankICIR | 层级 |\n|---|---:|---:|---|\n")
            for f, row in inv.iterrows():
                md.append(f"| {f} | {row['RankIC']:+.4f} | {row['RankICIR']:+.3f} | {row['level']} |\n")

        # 优秀因子 (|RankICIR| > 0.3)
        good = m_main[m_main["RankICIR"].abs() > 0.3]
        md.append(f"\n### 5.3 优秀因子 (|RankICIR| > 0.3，共 {len(good)})\n")
        if not good.empty:
            md.append("| 因子 | RankIC | RankICIR | 层级 |\n|---|---:|---:|---|\n")
            for f, row in good.iterrows():
                md.append(f"| {f} | {row['RankIC']:+.4f} | {row['RankICIR']:+.3f} | {row['level']} |\n")

        # 7 级缺口
        gaps = [lvl for lvl, name in LEVEL_NAMES.items()
                if not coverage[lvl] or all(np.isnan(x[2]) or abs(x[2]) < 0.1 for x in coverage[lvl])]
        md.append(f"\n### 5.4 7 级层级缺口\n")
        if gaps:
            for g in gaps:
                md.append(f"- **{g}** ({LEVEL_NAMES[g]}): 无有效因子\n")
        else:
            md.append(f"- 无显著缺口\n")

    md_path.write_text("".join(md), encoding="utf-8")
    print(f"\n报告写入: {md_path}")
    print()
    print("=== 摘要 (T+5 horizon Top 8) ===")
    if main_h in horizon_metrics:
        print(horizon_metrics[main_h].head(8).to_string())


if __name__ == "__main__":
    main()
