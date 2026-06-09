#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1b A/B 实验：v10 固定因子权重 vs AlphaForge 式动态调权（滚动 RankICIR）

动机：v10 的 5 个分量权重(0.45/0.25/0.15/0.10/0.05)是 2026-05-07 一次性 RankICIR
诊断的快照、写死的。AlphaForge(AAAI'25, A股验证)证明按因子近期时序表现动态调权本身
就贡献增益。本实验在 analyze_factor_health 的同一面板(results_v10.json 选中股×日)上，
对比固定权重 vs 动态权重(按各分量滚动 RankICIR 归一)。

面板缺 L2 分量(tail_left/downside_vol/max_dd)，用 DataEngine(tushare gap 补全)的价格
历史补算 calc_l2_factors。分量变换严格复用 factor_lib(_norm_l2 / compose_wvma_score_v8)。

口径：面板是 L1 选中股(~38/日)，评估=composite vs 前向 ret 的 RankIC/RankICIR
(衡量池内排序质量，与 v10 权重当初的选择口径一致)。
"""
import sys, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
ROLL_WIN = 60          # 滚动 RankICIR 窗口(交易日)
COMPONENTS = ["tail_n", "wvma_s", "dv_n", "qsv6_n", "dd_n"]
FIXED_W = {"tail_n":0.45, "wvma_s":0.25, "dv_n":0.15, "qsv6_n":0.10, "dd_n":0.05}


def _load_afh():
    spec = importlib.util.spec_from_file_location("afh", BASE/"analyze_factor_health.py")
    m = importlib.util.module_from_spec(spec)
    try: spec.loader.exec_module(m)
    except SystemExit: pass
    return m


def build_full_panel():
    """面板 + 补算 L2 分量 → 含 5 个变换后分量 + ret 的长表。"""
    from factor_lib import calc_l2_factors, _norm_l2, compose_wvma_score_v8
    from data_engine import DataEngine
    from config import load_config
    import gap_fill_tushare

    afh = _load_afh()
    df = afh.load_panel(BASE/"output"/"backtest_history"/"results_v10.json")
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["date"] = df["date"].astype(str)
    print(f"  面板 {df.shape}, {df.date.nunique()} 日, {df.code.nunique()} 股")

    de = DataEngine(load_config())
    gap_fill_tushare.patch_engine(de, verbose=False)

    # 每个 code 的 close 序列(日期升序) + date→idx
    close_cache = {}
    for code in df.code.unique():
        try:
            d = de._tdx.daily(symbol=code)
            if d is None or len(d) < 60: continue
            ds = pd.to_datetime(d.index).strftime("%Y%m%d").values
            close_cache[code] = (ds, d["close"].astype(float).values)
        except Exception:
            pass
    print(f"  价格缓存 {len(close_cache)}/{df.code.nunique()} 股")

    tail, dd, dv = [], [], []
    for _, r in df.iterrows():
        cc = close_cache.get(r["code"])
        if cc is None:
            tail.append(np.nan); dd.append(np.nan); dv.append(np.nan); continue
        ds, cl = cc
        idx = np.searchsorted(ds, r["date"], side="right") - 1  # ≤ date 的最后一根
        if idx < 59 or idx >= len(cl) or ds[idx] > r["date"]:
            tail.append(np.nan); dd.append(np.nan); dv.append(np.nan); continue
        f = calc_l2_factors(cl[:idx+1])
        tail.append(f.get("tail_left_5pct_60d", np.nan))
        dd.append(f.get("max_dd_60d", np.nan))
        dv.append(f.get("downside_vol_20d", np.nan))
    df["tail_left"], df["max_dd"], df["downside_vol"] = tail, dd, dv

    # 变换为 v10 同口径分量
    tn, ddn, dvn = [], [], []
    for _, r in df.iterrows():
        if not np.isfinite(r["tail_left"]):
            tn.append(np.nan); ddn.append(np.nan); dvn.append(np.nan); continue
        a, b, c = _norm_l2(r["tail_left"], r["max_dd"], r["downside_vol"])
        tn.append(a); ddn.append(b); dvn.append(c)
    df["tail_n"], df["dd_n"], df["dv_n"] = tn, ddn, dvn
    df["wvma_s"] = df["qlib_wvma"].apply(lambda v: compose_wvma_score_v8(v) if np.isfinite(v) else np.nan)
    df["qsv6_n"] = df["quant_score"].clip(0, 100)  # 兜底分(面板的综合 quant_score 作 v6 代理)

    df = df.dropna(subset=COMPONENTS + ["ret"]).reset_index(drop=True)
    print(f"  完整面板 {df.shape} (5 分量+ret 非空)")
    return df


def daily_rankic(df, col):
    """每日 col vs ret 的 spearman，返回 date→rankic。"""
    out = {}
    for date, g in df.groupby("date"):
        g = g.dropna(subset=[col, "ret"])
        if len(g) < 5 or g[col].std() < 1e-9: continue
        c, _ = spearmanr(g[col], g["ret"])
        if np.isfinite(c): out[date] = float(c)
    return out


def composite_rankicir(df, score_col):
    ic = list(daily_rankic(df, score_col).values())
    if len(ic) < 5: return np.nan, np.nan
    m, s = np.mean(ic), np.std(ic)
    return round(m, 4), round(m/s, 3) if s > 1e-9 else np.nan


def main():
    print("[1/3] 构建完整面板 (补算 L2 分量)")
    df = build_full_panel()
    dates = sorted(df.date.unique())

    print("[2/3] 计算各分量逐日 RankIC → 滚动动态权重")
    comp_ic = {c: daily_rankic(df, c) for c in COMPONENTS}

    # A: 固定权重 composite
    df["score_fixed"] = sum(FIXED_W[c] * df[c] for c in COMPONENTS)

    # B: 动态权重 —— 每日用 [t-ROLL_WIN, t-1] 的各分量 RankICIR(clip≥0) 归一
    dyn_scores = []
    for i, t in enumerate(dates):
        win = dates[max(0, i-ROLL_WIN):i]   # 严格过去，无 look-ahead
        if len(win) < 10:
            w = FIXED_W   # 暖启动用固定权重
        else:
            icir = {}
            for c in COMPONENTS:
                vals = [comp_ic[c][d] for d in win if d in comp_ic[c]]
                if len(vals) >= 5 and np.std(vals) > 1e-9:
                    icir[c] = max(0.0, np.mean(vals)/np.std(vals))
                else:
                    icir[c] = 0.0
            tot = sum(icir.values())
            w = {c: icir[c]/tot for c in COMPONENTS} if tot > 1e-9 else FIXED_W
        g = df[df.date == t]
        s = sum(w[c] * g[c] for c in COMPONENTS)
        dyn_scores.append(pd.Series(s, index=g.index))
    df["score_dyn"] = pd.concat(dyn_scores).sort_index()

    print("[3/3] A/B 对比 (composite vs ret 的 RankIC/RankICIR)")
    # 全期 + OOS(暖启动后)
    warm = dates[ROLL_WIN:]
    oos = df[df.date.isin(warm)]
    rows = []
    for lab, d in [("全期", df), (f"动态生效期(>{ROLL_WIN}日)", oos)]:
        fic, ficir = composite_rankicir(d, "score_fixed")
        dic, dicir = composite_rankicir(d, "score_dyn")
        rows.append({"期":lab, "日数":d.date.nunique(),
                     "固定_RankIC":fic, "固定_ICIR":ficir,
                     "动态_RankIC":dic, "动态_ICIR":dicir,
                     "ΔRankIC":round((dic or 0)-(fic or 0),4),
                     "ΔICIR":round((dicir or 0)-(ficir or 0),3)})
    rep = pd.DataFrame(rows)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n=== v10 固定权重 vs 动态调权 ===")
    print(rep.to_string(index=False))

    out = BASE/"output"/"exp_dynamic_weight_ab.md"
    out.write_text("# v10 固定权重 vs AlphaForge 式动态调权 A/B\n\n"
                   f"面板=results_v10.json 选中股×日；滚动窗口 {ROLL_WIN}日；"
                   "composite vs 前向 ret 的 RankIC/RankICIR。\n\n"+rep.to_markdown(index=False)+"\n", encoding="utf-8")
    print(f"\n报告 → {out}")


if __name__ == "__main__":
    main()
