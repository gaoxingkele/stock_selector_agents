#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
局部底分类器 — 实盘模拟回测

每天从当日所有预测样本中选 Top-N 最高概率，假设 D+1 开盘买入，
20 日持仓（或按 label 的 r5/r10/r20 peak 收益），对比 XG 基线。

策略:
  - 每日取 Top-N（默认 10）概率最高的样本
  - 买入价 = entry_open (已在 labels 中)
  - 卖出 = 20 日收盘（用 r20_peak 作为代理）
  - 日度组合 = 等权 N 只
  - 对比：随机抽样 N 只 + XG 全命中均值
"""
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--start", default="20250701", help="回测开始日期（test 段）")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--out", default="output/bottom_signal_backtest.md")
    args = ap.parse_args()

    print(f"[加载] model={args.model}  data={args.npz}")
    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["lgb"]

    d = np.load(args.npz, allow_pickle=True)
    X = np.where(np.isnan(d["X"]), 0.0, d["X"]).astype(np.float32)
    y = d["y"].astype(int)
    dates = d["date"]
    codes = d["code"]
    r5 = d["r5"].astype(float)
    r10 = d["r10"].astype(float)
    r20 = d["r20"].astype(float)
    dd = d["dd"].astype(float)

    # 过滤 test 段
    mask = dates >= args.start
    if mask.sum() == 0:
        print(f"  test 段无样本"); return
    Xf = X[mask].reshape(mask.sum(), -1)
    y_te = y[mask]; dates_te = dates[mask]
    codes_te = codes[mask]
    r5_te = r5[mask]; r10_te = r10[mask]; r20_te = r20[mask]; dd_te = dd[mask]
    print(f"  test 段 {len(Xf)} 条 (pos {y_te.sum()})")

    # 预测
    p = model.predict(Xf)
    print(f"  预测完成 p mean={p.mean():.4f} max={p.max():.4f}")

    # 按日分组，取 Top-N
    df = pd.DataFrame({
        "date": dates_te, "code": codes_te, "p": p, "y": y_te,
        "r5": r5_te, "r10": r10_te, "r20": r20_te, "dd": dd_te,
    })

    daily_port = []
    daily_rand = []
    all_days = sorted(df["date"].unique())
    rng = np.random.default_rng(42)
    for d_ in all_days:
        sub = df[df.date == d_]
        if len(sub) < args.top_n:
            continue
        top = sub.nlargest(args.top_n, "p")
        rand = sub.sample(args.top_n, random_state=int(d_))
        daily_port.append({
            "date": d_,
            "port_r5":  float(top.r5.mean()),
            "port_r10": float(top.r10.mean()),
            "port_r20": float(top.r20.mean()),
            "port_dd":  float(top.dd.mean()),
            "hit_rate": float(top.y.mean()),
            "pool_size": len(sub),
        })
        daily_rand.append({
            "date": d_,
            "rand_r5":  float(rand.r5.mean()),
            "rand_r10": float(rand.r10.mean()),
            "rand_r20": float(rand.r20.mean()),
        })

    port = pd.DataFrame(daily_port)
    rand = pd.DataFrame(daily_rand)
    print(f"\n=== 回测: 每日 Top-{args.top_n} ===")
    print(f"有效交易日: {len(port)}")
    print(f"  port r5:  mean={port.port_r5.mean():+.2f}%  std={port.port_r5.std():.2f}")
    print(f"  port r10: mean={port.port_r10.mean():+.2f}%  std={port.port_r10.std():.2f}")
    print(f"  port r20: mean={port.port_r20.mean():+.2f}%  std={port.port_r20.std():.2f}")
    print(f"  port dd:  mean={port.port_dd.mean():+.2f}%")
    print(f"  hit_rate (真 label 占比): mean={port.hit_rate.mean():.3f}")
    print(f"\n  rand r5:  mean={rand.rand_r5.mean():+.2f}%")
    print(f"  rand r10: mean={rand.rand_r10.mean():+.2f}%")
    print(f"  rand r20: mean={rand.rand_r20.mean():+.2f}%")
    # Sharpe annualized (assuming 20d holding = 1 period)
    if port.port_r20.std() > 0:
        sharpe_20d = port.port_r20.mean() / port.port_r20.std()
        sharpe_ann = sharpe_20d * np.sqrt(252/20)
        print(f"\n  Sharpe (T+20 周期): {sharpe_20d:.3f}  年化: {sharpe_ann:.3f}")

    # 输出
    out = BASE_DIR / args.out
    lines = [f"# Bottom Signal 回测 (Top-{args.top_n})", "",
             f"- Model: {args.model}",
             f"- Data: {args.npz}",
             f"- Test: {args.start} 起  {len(port)} 个交易日",
             f"- 池均值: {port.pool_size.mean():.0f} 只/天", "",
             "## Top-N 组合 vs 随机抽 N 只", "",
             "| 周期 | Top-N 均值 | Top-N σ | 随机均值 | Alpha |",
             "|---|---:|---:|---:|---:|"]
    for col, lbl in [("r5","T+5"),("r10","T+10"),("r20","T+20")]:
        top_m = port[f"port_{col}"].mean()
        top_s = port[f"port_{col}"].std()
        rand_m = rand[f"rand_{col}"].mean()
        lines.append(f"| {lbl} | {top_m:+.2f}% | {top_s:.2f} | {rand_m:+.2f}% | "
                     f"{top_m - rand_m:+.2f}pp |")
    lines += ["", f"- 命中率（Top-N 中真 label 占比）: {port.hit_rate.mean():.3f}",
              f"- Top-N 平均 max_dd: {port.port_dd.mean():+.2f}%"]
    if port.port_r20.std() > 0:
        sr = port.port_r20.mean() / port.port_r20.std()
        lines.append(f"- T+20 周期 Sharpe: {sr:.3f}  年化: {sr*np.sqrt(252/20):.3f}")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
