#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
为 5 方法选股的 93 只股票绘制资金流对比图（4x4 grid）

每个 subplot 显示（最近 60 个交易日）:
  - 蓝色: 个股 机构主力净流入率（特大单净 / 当日成交额）MA5
  - 红色: 个股 游资净流入率（大单净 / 当日成交额）MA5
  - 灰色: 个股 散户净流入率（小单净 / 当日成交额）MA5
  - 黑虚线: 市场 主力均值（参考基准）MA5

输出:
  output/moneyflow_grids/grid_<n>_of_<total>.png
"""
import argparse
import os
import sys
import io
import time
from pathlib import Path

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BASE_DIR = Path(__file__).parent
OUT_DIR = BASE_DIR / "output" / "moneyflow_grids"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def to_ts(c):
    return c + (".SH" if c.startswith(("60", "68")) else ".SZ")


def fetch_moneyflow(pro, code, start, end):
    """单股多日 moneyflow，返回 DataFrame (sorted by date)"""
    retry = 0
    while retry < 3:
        try:
            df = pro.moneyflow(ts_code=to_ts(code), start_date=start, end_date=end)
            return df.sort_values("trade_date").reset_index(drop=True) if df is not None else None
        except Exception:
            retry += 1
            time.sleep(2)
    return None


def fetch_daily_amount(pro, code, start, end):
    """单股多日成交额，与 moneyflow 对齐"""
    retry = 0
    while retry < 3:
        try:
            df = pro.daily(ts_code=to_ts(code), start_date=start, end_date=end)
            if df is not None:
                return df[["trade_date", "amount"]].sort_values("trade_date").reset_index(drop=True)
        except Exception:
            retry += 1
            time.sleep(2)
    return None


def compute_market_avg(pro, dates):
    """全市场主力净流入率均值（按 trade_date 一次性拉）"""
    rows = []
    for d in dates:
        retry = 0
        while retry < 3:
            try:
                df_m = pro.moneyflow(trade_date=d)
                df_d = pro.daily(trade_date=d)
                if df_m is None or df_d is None or len(df_m) == 0 or len(df_d) == 0:
                    break
                df_m["main_net"] = (df_m.buy_lg_amount + df_m.buy_elg_amount
                                    - df_m.sell_lg_amount - df_m.sell_elg_amount)
                # 市场主力均值率（万元 / 千元 → 转换：amount in 千元；moneyflow in 万元）
                # tushare daily amount 单位千元，× 0.1 = 万元
                amt_total = df_d["amount"].sum() * 0.1   # 千元 → 万元
                main_total = df_m["main_net"].sum()
                rate = main_total / amt_total * 100 if amt_total > 0 else 0
                rows.append({"trade_date": d, "market_main_rate": rate})
                break
            except Exception:
                retry += 1
                time.sleep(3)
        time.sleep(0.3)
    return pd.DataFrame(rows)


def load_picks(cutoff):
    """重用 track_picks_daily 的 load_picks"""
    from track_picks_daily import load_picks as _lp
    return _lp(cutoff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="20260424")
    ap.add_argument("--days", type=int, default=60, help="回看天数")
    ap.add_argument("--ma", type=int, default=10, help="MA 窗口（rate/roll 模式用）")
    ap.add_argument("--mode", default="cum", choices=["cum","roll","rate"],
                    help="cum 累计 | roll 滚动N日和 | rate 每日率MA")
    ap.add_argument("--roll-n", type=int, default=10, help="roll 模式的窗口")
    ap.add_argument("--clip-pct", type=float, default=99.0,
                    help="rate 模式 winsorize 上下分位")
    args = ap.parse_args()

    import tushare as ts
    from config import load_config
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()

    print(f"[加载 picks] cutoff={args.cutoff}")
    picks = load_picks(args.cutoff)
    print(f"  {len(picks)} 只")

    from datetime import datetime, timedelta
    start = (datetime.strptime(args.cutoff, "%Y%m%d") - timedelta(days=args.days * 2)).strftime("%Y%m%d")

    # 拉每只股的 moneyflow + amount
    print(f"\n[拉数据] 每只股 moneyflow + 日 amount (start={start} end={args.cutoff})")
    stock_data = {}
    t0 = time.time()
    for i, r in enumerate(picks.itertuples()):
        code = r.code
        mf = fetch_moneyflow(pro, code, start, args.cutoff)
        if mf is None or len(mf) < 10:
            continue
        amt = fetch_daily_amount(pro, code, start, args.cutoff)
        if amt is None or len(amt) < 10:
            continue
        # merge
        df = mf.merge(amt, on="trade_date", how="left")
        df["amount_w"] = df["amount"] * 0.1   # 千元 → 万元
        df["elg_net"] = df.buy_elg_amount - df.sell_elg_amount
        df["lg_net"]  = df.buy_lg_amount  - df.sell_lg_amount
        df["md_net"]  = df.buy_md_amount  - df.sell_md_amount
        df["sm_net"]  = df.buy_sm_amount  - df.sell_sm_amount
        df["main_net"] = df.elg_net + df.lg_net
        # 流入率（相对当日成交额）
        for col in ["elg_net", "lg_net", "md_net", "sm_net", "main_net"]:
            df[f"{col}_rate"] = df[col] / np.maximum(df["amount_w"], 1) * 100
        df["dt"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")

        # ── 三种平滑模式 ──
        for col in ["elg_net", "lg_net", "sm_net", "main_net"]:
            if args.mode == "cum":
                # 累计净流入（万元，自窗口起）
                df[f"{col}_smooth"] = df[col].cumsum()
            elif args.mode == "roll":
                # 滚动 N 日累计（万元）
                df[f"{col}_smooth"] = df[col].rolling(args.roll_n).sum()
            else:  # rate
                # 每日率 + winsorize + MA
                rate = df[col] / np.maximum(df["amount_w"], 1) * 100
                lo, hi = np.nanpercentile(rate, [100-args.clip_pct, args.clip_pct])
                rate = rate.clip(lower=lo, upper=hi)
                df[f"{col}_smooth"] = rate.rolling(args.ma).mean()
        df = df.tail(args.days)
        stock_data[code] = (r.name, df)
        time.sleep(0.12)
        if (i+1) % 20 == 0:
            print(f"  {i+1}/{len(picks)}  耗时 {time.time()-t0:.1f}s")

    print(f"[拉数据] 完成 {len(stock_data)}/{len(picks)}, 耗时 {time.time()-t0:.1f}s")

    # 全市场基准
    print(f"\n[市场基准] 拉每日全市场快照...")
    sample_dates = sorted(list(stock_data.values())[0][1]["trade_date"].tolist())[-args.days:]
    market_df = compute_market_avg(pro, sample_dates)
    if len(market_df) > 0:
        market_df["dt"] = pd.to_datetime(market_df["trade_date"], format="%Y%m%d")
        market_df["market_main_rate_ma"] = market_df["market_main_rate"].rolling(args.ma).mean()
        # 累计市场基准（仅 cum 模式有意义）
        market_df["market_main_rate_cum"] = market_df["market_main_rate"].cumsum()
    print(f"  {len(market_df)} 日基准")

    # 画图
    codes = list(stock_data.keys())
    n_per_fig = 16
    n_figs = (len(codes) + n_per_fig - 1) // n_per_fig
    print(f"\n[绘图] {len(codes)} 只 → {n_figs} 张图")

    for fig_idx in range(n_figs):
        sub_codes = codes[fig_idx * n_per_fig : (fig_idx + 1) * n_per_fig]
        n = len(sub_codes)
        ncols = 4
        nrows = (n + 3) // 4
        fig, axes = plt.subplots(nrows, ncols, figsize=(22, nrows * 3.5))
        if nrows == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for ax_i, code in enumerate(sub_codes):
            name, df = stock_data[code]
            ax = axes[ax_i]
            # 主力（特大+大）
            ax.plot(df["dt"], df["main_net_smooth"], color="#d62728",
                    linewidth=1.6, label="主力(大+特大)")
            # 特大单（机构）
            ax.plot(df["dt"], df["elg_net_smooth"], color="#1f77b4",
                    linewidth=1.1, label="机构(特大)", alpha=0.85)
            # 大单（游资）
            ax.plot(df["dt"], df["lg_net_smooth"], color="#ff7f0e",
                    linewidth=1.1, label="游资(大单)", alpha=0.85)
            # 散户
            ax.plot(df["dt"], df["sm_net_smooth"], color="#2ca02c",
                    linewidth=0.9, label="散户(小单)", alpha=0.75, linestyle="--")
            ax.axhline(0, color="gray", linewidth=0.5, alpha=0.6)
            ax.fill_between(df["dt"], 0, df["main_net_smooth"],
                            where=df["main_net_smooth"]>0, color="#d62728", alpha=0.08)
            ax.fill_between(df["dt"], 0, df["main_net_smooth"],
                            where=df["main_net_smooth"]<0, color="#2ca02c", alpha=0.08)

            ax.set_title(f"{code} {name}", fontsize=10)
            ax.tick_params(labelsize=7)
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            ax.grid(True, alpha=0.3)
            if ax_i == 0:
                ax.legend(fontsize=7, loc="upper left", ncol=2)
            ylabel = {"cum":"累计净 (万元)", "roll":f"滚{args.roll_n}日和(万元)",
                       "rate":"日率MA (%)"}[args.mode]
            ax.set_ylabel(ylabel, fontsize=8)

        # 隐藏多余的 axes
        for ax_i in range(n, nrows * ncols):
            axes[ax_i].axis("off")

        mode_lbl = {"cum":"累计净", "roll":f"滚{args.roll_n}日和", "rate":f"日率MA{args.ma}"}[args.mode]
        fig.suptitle(f"五方法选股 资金流对比 [{mode_lbl}] 近{args.days}日 — Page {fig_idx+1}/{n_figs}",
                     fontsize=14, y=1.0)
        plt.tight_layout()

        out_fp = OUT_DIR / f"moneyflow_{args.cutoff}_{args.mode}_grid_{fig_idx+1}_of_{n_figs}.png"
        plt.savefig(out_fp, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {out_fp}")

    print(f"\n全部完成，{n_figs} 张图位于: {OUT_DIR}")


if __name__ == "__main__":
    main()
