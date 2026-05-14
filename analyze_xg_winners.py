#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 output/xang_backtest_36m.json 选出 周三/周四 的强势 XG 命中
（T+5 >= 3% 且 T+20 >= 8%），对照同回测里的其他 XG 命中（输家/中性）
在推荐日计算 Qlib 12 因子 + ADX/MFI，分析差异。

输出:
  output/xg_winners_wed_thu.csv         winner 清单
  output/xg_winner_factor_analysis.md   分布对比
"""
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import data_engine  # noqa: F401  (代理关闭)
from config import load_config
from data_engine import DataEngine
from factor_lib import calc_qlib_factors
from talib_factors import calc_talib_factors

BASE_DIR = Path(__file__).parent
JSON_PATH = BASE_DIR / "output" / "xang_backtest_36m.json"

# ── 强势定义 ──
T5_MIN = 3.0
T20_MIN = 8.0
WEEKDAYS = {2: "Wed", 3: "Thu"}


def classify(hit):
    t5 = hit.get("return_t5")
    t20 = hit.get("return_t20")
    if t5 is None or t20 is None:
        return "unknown"
    if t5 >= T5_MIN and t20 >= T20_MIN:
        return "winner"
    if t5 <= -T5_MIN and t20 <= -T20_MIN:
        return "loser"
    return "neutral"


def load_hits():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    rows = []
    for day in data["daily"]:
        d = day["date"]
        wd = datetime.strptime(d, "%Y%m%d").weekday()
        if wd not in WEEKDAYS:
            continue
        for h in day["xg_hits"]:
            cls = classify(h)
            rows.append({
                "date": d, "weekday": WEEKDAYS[wd],
                "code": h["code"], "rec_close": h["rec_close"],
                "bwl": h.get("bwl"), "swma_llv_bars": h.get("swma_llv"),
                "t5": h.get("return_t5"), "t10": h.get("return_t10"),
                "t20": h.get("return_t20"), "t30": h.get("return_t30"),
                "t40": h.get("return_t40"),
                "class": cls,
            })
    return rows


def extract_ohlcv_upto(tdx, code, cutoff_date, n_bars=500):
    df = tdx.daily(symbol=code)
    if df is None or len(df) == 0:
        return None

    if "date" in df.columns:
        ds = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
    else:
        ds = pd.Series(df.index).apply(lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
    mask = ds <= cutoff_date
    f = df[mask]
    if len(f) < 61:
        return None
    f = f.tail(n_bars).copy()

    # 列名统一 → Open/High/Low/Close/Volume
    rename = {}
    col_map = {"open":"Open","high":"High","low":"Low","close":"Close",
               "开盘":"Open","最高":"High","最低":"Low","收盘":"Close",
               "volume":"Volume","vol":"Volume","成交量":"Volume"}
    for c in f.columns:
        if c in col_map:
            rename[c] = col_map[c]
    f = f.rename(columns=rename)
    need = {"Open","High","Low","Close","Volume"}
    if not need.issubset(set(f.columns)):
        return None
    return f[["Open","High","Low","Close","Volume"]].astype(float).reset_index(drop=True)


def main():
    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    rows = load_hits()
    print(f"Wed/Thu XG 命中总数: {len(rows)}")
    dist = pd.Series([r["class"] for r in rows]).value_counts().to_dict()
    print(f"分类分布: {dist}")

    # 为所有三类样本计算因子（winner 要看清单；loser/neutral 用作对照分布）
    print(f"\n计算因子 (T+5≥{T5_MIN}%, T+20≥{T20_MIN}% = winner)...")
    factor_rows = []
    cache = {}  # code -> df
    for i, r in enumerate(rows):
        code = r["code"]
        df = cache.get(code)
        if df is None:
            try:
                df = de._tdx.daily(symbol=code)
            except Exception:
                continue
            cache[code] = df

        bars = extract_ohlcv_upto_from_cached(df, r["date"])
        if bars is None:
            continue
        q = calc_qlib_factors(bars)
        t = calc_talib_factors(bars)
        rr = {**r, **q, "adx": t["adx"], "mfi": t["mfi"]}
        # 额外衍生：20日涨幅、60日涨幅（Momentum）、MA20/MA60 偏离
        close = bars["Close"].values
        rr["mom20"] = (close[-1] / close[-21] - 1) * 100 if len(close) >= 21 else np.nan
        rr["mom60"] = (close[-1] / close[-61] - 1) * 100 if len(close) >= 61 else np.nan
        ma20 = pd.Series(close).rolling(20).mean().iloc[-1]
        ma60 = pd.Series(close).rolling(60).mean().iloc[-1]
        rr["px_vs_ma20"] = (close[-1] / ma20 - 1) * 100 if ma20 > 0 else np.nan
        rr["px_vs_ma60"] = (close[-1] / ma60 - 1) * 100 if ma60 > 0 else np.nan
        # 近 5 日 / 20 日量比
        vol = bars["Volume"].values
        rr["vol_ratio_5_20"] = float(np.mean(vol[-5:]) / np.mean(vol[-20:])) if len(vol) >= 20 else np.nan
        factor_rows.append(rr)
        if (i+1) % 200 == 0:
            print(f"  {i+1}/{len(rows)}")

    df_all = pd.DataFrame(factor_rows)
    print(f"\n有效因子样本: {len(df_all)}")

    # 写 winner 清单
    df_win = df_all[df_all["class"] == "winner"].sort_values(["date","code"])
    out_win = BASE_DIR / "output" / "xg_winners_wed_thu.csv"
    df_win.to_csv(out_win, index=False, encoding="utf-8-sig")
    print(f"\nWinner 清单 ({len(df_win)} 条) → {out_win}")

    # 写全量（含 winner/neutral/loser）
    out_all = BASE_DIR / "output" / "xg_all_wed_thu_factors.csv"
    df_all.sort_values(["date","code"]).to_csv(out_all, index=False, encoding="utf-8-sig")
    print(f"全量因子数据 ({len(df_all)} 条) → {out_all}")

    # ─ XG2 过滤：mom20 <= +1% AND px_vs_ma20 <= +2% ─
    xg2_mask = (df_all["mom20"] <= 1.0) & (df_all["px_vs_ma20"] <= 2.0)
    xg2 = df_all[xg2_mask]
    print(f"\n=== XG2 过滤 (mom20<=1% AND px_vs_ma20<=2%) ===")
    print(f"XG 原始 n={len(df_all)}  →  XG2 n={len(xg2)} (保留 {len(xg2)/len(df_all)*100:.1f}%)")
    for label, df_ in [("XG (原)", df_all), ("XG2 (过滤后)", xg2)]:
        vc = df_["class"].value_counts()
        n = len(df_)
        w = vc.get("winner", 0); l = vc.get("loser", 0); ne = vc.get("neutral", 0)
        print(f"  {label:<14}: n={n:>4}  winner={w}({w/n*100:.1f}%)  neutral={ne}({ne/n*100:.1f}%)  loser={l}({l/n*100:.1f}%)")
    # 期望收益对比
    print("\n--- 平均 T+N 收益对比 ---")
    for col in ["t5","t10","t20","t30","t40"]:
        v_all = df_all[col].dropna()
        v_xg2 = xg2[col].dropna()
        wr_all = (v_all > 0).mean() * 100
        wr_xg2 = (v_xg2 > 0).mean() * 100
        print(f"  {col.upper():>4}: XG avg={v_all.mean():+.2f}% wr={wr_all:.1f}%  |  "
              f"XG2 avg={v_xg2.mean():+.2f}% wr={wr_xg2:.1f}%  "
              f"(Δavg={v_xg2.mean()-v_all.mean():+.2f}pp, Δwr={wr_xg2-wr_all:+.1f}pp)")

    # 分布对比
    factor_cols = ["kmid","klen","kmid2","kup","klow","ksft",
                   "corr","wvma","rsqr","slope","rank",
                   "adx","mfi","mom20","mom60","px_vs_ma20","px_vs_ma60","vol_ratio_5_20"]
    stats = []
    for f in factor_cols:
        row = {"factor": f}
        for cls in ["winner","neutral","loser"]:
            sub = df_all[df_all["class"] == cls][f].dropna()
            if len(sub) == 0:
                row[f"{cls}_n"] = 0
                continue
            row[f"{cls}_n"] = len(sub)
            row[f"{cls}_median"] = round(float(np.median(sub)), 4)
            row[f"{cls}_mean"] = round(float(np.mean(sub)), 4)
        # winner - loser spread
        if "winner_median" in row and "loser_median" in row:
            row["spread_W-L"] = round(row["winner_median"] - row["loser_median"], 4)
        stats.append(row)
    stats_df = pd.DataFrame(stats)
    out_stats = BASE_DIR / "output" / "xg_winner_factor_analysis.md"

    lines = [
        "# XG 强势命中 (周三/周四, T+5≥3%, T+20≥8%) 因子分析",
        "",
        f"- 周三/周四 XG 命中总数: {len(rows)}",
        f"- 分类: {dist}",
        f"- 有效因子样本: {len(df_all)}",
        f"- Winner: {dist.get('winner',0)} 条",
        "",
        "## 因子中位数对比（Winner vs Neutral vs Loser）",
        "",
        "| 因子 | Winner 中位 | Neutral 中位 | Loser 中位 | W-L 差 |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in stats_df.iterrows():
        lines.append(
            f"| {row['factor']} | "
            f"{row.get('winner_median','-')} | "
            f"{row.get('neutral_median','-')} | "
            f"{row.get('loser_median','-')} | "
            f"{row.get('spread_W-L','-')} |"
        )

    lines += ["", "## 因子说明", "",
              "- kmid/klen/kmid2/kup/klow/ksft: KBAR 形态（当日日内结构）",
              "- corr: 20日价量相关性",
              "- wvma: 20日成交量加权均线偏离",
              "- rsqr: 20日线性回归拟合度（趋势纯度）",
              "- slope: 20日回归斜率",
              "- rank: 60日收盘价百分位",
              "- adx: 14日趋势强度（> 25 为强趋势）",
              "- mfi: 14日资金流强度",
              "- mom20/mom60: 近 20/60 日涨幅 %",
              "- px_vs_ma20/ma60: 当前价偏离均线 %",
              "- vol_ratio_5_20: 近5日 vs 20日平均量比",
              ]
    out_stats.write_text("\n".join(lines), encoding="utf-8")
    print(f"因子分析 → {out_stats}")


def extract_ohlcv_upto_from_cached(df, cutoff_date, n_bars=500):
    """与 extract_ohlcv_upto 相同，但从已缓存的 df 直接提取"""
    if df is None or len(df) == 0:
        return None
    if "date" in df.columns:
        ds = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
    else:
        ds = pd.Series(df.index).apply(lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
    mask = ds <= cutoff_date
    f = df[mask]
    if len(f) < 61:
        return None
    f = f.tail(n_bars).copy()
    col_map = {"open":"Open","high":"High","low":"Low","close":"Close",
               "开盘":"Open","最高":"High","最低":"Low","收盘":"Close",
               "volume":"Volume","vol":"Volume","成交量":"Volume"}
    rename = {c: col_map[c] for c in f.columns if c in col_map}
    f = f.rename(columns=rename)
    need = {"Open","High","Low","Close","Volume"}
    if not need.issubset(set(f.columns)):
        return None
    return f[["Open","High","Low","Close","Volume"]].astype(float).reset_index(drop=True)


if __name__ == "__main__":
    main()
