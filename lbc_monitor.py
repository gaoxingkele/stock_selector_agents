#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LBC 漂移 & 性能监控 — 每周复盘用

读 output/lbc_history/lbc_signal_<date>.csv + _summary.csv，对每日 Top-20 回看
20 日后的真实 max_dd / r5_peak / r10_peak / r20_peak，计算 KPI：
  - Top-20 真 label 命中率（真满足 DD≥-5 + r5>3% + r10>8% + r20>12%）
  - Top-20 T+20 peak 均值
  - p_mean 漂移
  - Alpha vs 当日池随机抽 20 只

输出 output/lbc_monitor_weekly.md
"""
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import data_engine  # noqa: F401
from config import load_config
from data_engine import DataEngine

BASE_DIR = Path(__file__).parent
HISTORY_DIR = BASE_DIR / "output" / "lbc_history"


def evaluate_signal_file(signal_csv: Path, de: DataEngine):
    """读一个日度 signal CSV，对每只票回看 T+20"""
    df = pd.read_csv(signal_csv, dtype={"code": str})
    df["code"] = df["code"].str.zfill(6)
    cutoff = signal_csv.stem.replace("lbc_signal_", "")

    rows = []
    for _, r in df.iterrows():
        code = r["code"]
        try:
            k = de._tdx.daily(symbol=code)
        except Exception:
            continue
        if k is None or len(k) == 0:
            continue
        if "date" in k.columns:
            dates = pd.to_datetime(k["date"]).dt.strftime("%Y%m%d").values
        else:
            dates = pd.Series(k.index).apply(
                lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
        idx = np.searchsorted(dates, cutoff, side="right") - 1
        if idx < 0 or dates[idx] != cutoff:
            continue
        entry_idx = idx + 1
        if entry_idx + 20 >= len(dates):
            continue

        o_col = "open" if "open" in k.columns else "开盘"
        h_col = "high" if "high" in k.columns else "最高"
        l_col = "low"  if "low"  in k.columns else "最低"
        c_col = "close" if "close" in k.columns else "收盘"
        entry_open = float(k[o_col].iloc[entry_idx])
        fut_low   = k[l_col].iloc[entry_idx+1 : entry_idx+21].values
        fut_close = k[c_col].iloc[entry_idx+1 : entry_idx+21].values
        if entry_open <= 0 or len(fut_close) < 20:
            continue

        max_dd = (fut_low.min() - entry_open) / entry_open * 100
        r5  = (fut_close[:5].max()  - entry_open) / entry_open * 100
        r10 = (fut_close[:10].max() - entry_open) / entry_open * 100
        r20 = (fut_close[:20].max() - entry_open) / entry_open * 100
        label = int(max_dd >= -5 and r5 > 3 and r10 > 8 and r20 > 12)
        rows.append({
            "cutoff": cutoff, "code": code, "p": r.get("p"),
            "rank": r.get("rank"),
            "max_dd": max_dd, "r5": r5, "r10": r10, "r20": r20, "label": label,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30, help="回看最近 N 天（需 T+20 已可用）")
    args = ap.parse_args()

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    today = datetime.now()
    cutoff_buffer = today - timedelta(days=28)   # 需至少 T+20 日才能评估
    files = sorted(HISTORY_DIR.glob("lbc_signal_*.csv"))
    if not files:
        print("[monitor] 无历史信号文件"); return

    valid_files = []
    for f in files:
        d = f.stem.replace("lbc_signal_", "")
        try:
            dt = datetime.strptime(d, "%Y%m%d")
            if dt <= cutoff_buffer:
                valid_files.append(f)
        except Exception:
            pass
    valid_files = valid_files[-args.days:]

    print(f"[monitor] 评估 {len(valid_files)} 个历史日")
    all_df = pd.concat([evaluate_signal_file(f, de) for f in valid_files],
                        ignore_index=True)
    if len(all_df) == 0:
        print("[monitor] 无有效数据"); return

    # KPI
    hit_rate = all_df["label"].mean()
    r20_mean = all_df["r20"].mean()
    r10_mean = all_df["r10"].mean()
    r5_mean  = all_df["r5"].mean()
    dd_mean  = all_df["max_dd"].mean()
    p_mean   = all_df["p"].mean() if "p" in all_df.columns else None

    lines = [
        f"# LBC 漂移 & 性能监控 ({datetime.now():%Y-%m-%d})",
        "",
        f"- 评估窗口: 最近 {len(valid_files)} 个有 T+20 回看的交易日",
        f"- 样本总数: {len(all_df)} (Top-20/日 × {len(valid_files)} 日)",
        "",
        "## 核心 KPI",
        "",
        f"- **Top-20 真 label 命中率**: {hit_rate:.3f} {'✅' if hit_rate > 0.06 else '⚠️' if hit_rate > 0.04 else '🚨'}",
        f"- **Top-20 T+20 peak 均值**: {r20_mean:+.2f}% {'✅' if r20_mean > 5 else '⚠️' if r20_mean > 2 else '🚨'}",
        f"- **Top-20 T+10 peak 均值**: {r10_mean:+.2f}%",
        f"- **Top-20 T+5 peak 均值**: {r5_mean:+.2f}%",
        f"- **Top-20 平均 max_dd**: {dd_mean:+.2f}%",
    ]
    if p_mean is not None:
        lines.append(f"- **Top-20 概率均值**: {p_mean:.3f}")

    # 按日度分布
    lines += ["", "## 日度分布", "", "| 日期 | n | 命中率 | T+20 均值 | p_mean |",
              "|---|---:|---:|---:|---:|"]
    for cutoff, g in all_df.groupby("cutoff"):
        lines.append(f"| {cutoff} | {len(g)} | {g.label.mean():.3f} | "
                     f"{g.r20.mean():+.2f}% | {g.p.mean():.3f} |")

    out = BASE_DIR / "output" / "lbc_monitor_weekly.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {out}")

    # 同步写 CSV
    out_csv = BASE_DIR / "output" / "lbc_monitor_raw.csv"
    all_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"→ {out_csv}")

    # 控制台摘要
    print(f"\n命中率: {hit_rate:.3f}  T+20均值: {r20_mean:+.2f}%  p_mean: {p_mean:.3f}")


if __name__ == "__main__":
    main()
