#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
五档位股票综合分析图（K线+均线+量+MACD+资金流，方法命中用箭头标记）

每档一张大图，含多只股票，每只占一列 4 个面板:
  - 主图: 日线 K 线 + MA5/20/60/100 + 五方法命中三角箭头
  - 副图1: 成交量
  - 副图2: MACD
  - 副图3: 累计资金流（4 类）
"""
import argparse
import os
import sys
import time
from pathlib import Path

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
if sys.stdout.encoding != 'utf-8':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec

BASE_DIR = Path(__file__).parent
OUT_DIR = BASE_DIR / "output" / "tier_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

# 档位定义
TIERS = {
    "S+ 重仓 2.0x": ["002392", "002803"],
    "A 重仓 1.5x":  ["600763", "300562", "600170"],
    "B 标准 1.0x":  ["000404", "001301", "600741", "002595"],
    "C 轻仓 0.5x 潜在":  ["300373", "002734", "002324", "002920"],
    "D 剔除（散户接盘）": ["688336", "605056", "603456", "601128", "603587", "603202", "603766", "688046"],
}

# 方法颜色
METHOD_COLORS = {
    "LBC":          "#d62728",  # red
    "XG-bull":      "#1f77b4",  # blue
    "DB_precursor": "#ff7f0e",  # orange
    "CL_precursor": "#2ca02c",  # green
}

CUTOFF = "20260424"


def to_ts(c):
    return c + (".SH" if c.startswith(("60", "68")) else ".SZ")


def fetch_daily(pro, code, start, end):
    """日线 OHLCV（含 vol/amount）"""
    retry = 0
    while retry < 3:
        try:
            df = pro.daily(ts_code=to_ts(code), start_date=start, end_date=end)
            if df is None or len(df) == 0: return None
            return df.sort_values("trade_date").reset_index(drop=True)
        except Exception:
            retry += 1; time.sleep(2)
    return None


def fetch_moneyflow(pro, code, start, end):
    retry = 0
    while retry < 3:
        try:
            df = pro.moneyflow(ts_code=to_ts(code), start_date=start, end_date=end)
            if df is None or len(df) == 0: return None
            return df.sort_values("trade_date").reset_index(drop=True)
        except Exception:
            retry += 1; time.sleep(2)
    return None


def compute_macd(close, fast=12, slow=26, signal=9):
    ema_fast = pd.Series(close).ewm(span=fast, adjust=False).mean()
    ema_slow = pd.Series(close).ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd = (dif - dea) * 2
    return dif.values, dea.values, macd.values


def detect_method_hits(code):
    """检查 code 在哪些方法里被选中"""
    hits = []
    for fname, mname in [
        (f"lbc_signal_{CUTOFF}.csv",       "LBC"),
        (f"signal_xgbull_{CUTOFF}.csv",    "XG-bull"),
        (f"precursor_dblbtm_{CUTOFF}.csv", "DB_precursor"),
        (f"precursor_chanlun_{CUTOFF}.csv","CL_precursor"),
    ]:
        fp = BASE_DIR / "output" / "lbc_history" / fname
        if not fp.exists(): continue
        df = pd.read_csv(fp, dtype={"code": str})
        df["code"] = df["code"].str.zfill(6)
        if mname in ("DB_precursor", "CL_precursor"):
            df = df.head(20)
        elif mname == "LBC":
            df = df.head(20)
        # XG-bull no head
        if code in df["code"].values:
            hits.append(mname)
    return hits


def get_name(code):
    """从 stock_list.json 拿名（含乱码 fallback 到 Tushare basic）"""
    import json
    sl = json.loads((BASE_DIR / "output" / "stock_list.json").read_text(encoding="utf-8"))["data"]
    return sl.get(code, {}).get("name", "")


def plot_one_stock(fig, gs_col, code, name, df_d, df_m, hits):
    """在 gs_col 这一列画 4 个 panel"""
    # 4 个子轴
    axK   = fig.add_subplot(gs_col[0])
    axVol = fig.add_subplot(gs_col[1], sharex=axK)
    axMa  = fig.add_subplot(gs_col[2], sharex=axK)
    axMf  = fig.add_subplot(gs_col[3], sharex=axK)

    n = len(df_d)
    x = np.arange(n)
    dt = pd.to_datetime(df_d["trade_date"], format="%Y%m%d")

    o = df_d["open"].values
    h = df_d["high"].values
    l = df_d["low"].values
    c = df_d["close"].values
    v = df_d["vol"].values

    # === K 线 ===
    width = 0.6
    for i in range(n):
        color = "#d62728" if c[i] >= o[i] else "#2ca02c"
        # body
        bot = min(o[i], c[i]); top = max(o[i], c[i])
        if abs(top - bot) < 1e-6:
            top = bot + 1e-6
        axK.add_patch(Rectangle((x[i] - width/2, bot), width, top - bot,
                                 facecolor=color, edgecolor=color, linewidth=0.5))
        # wick
        axK.plot([x[i], x[i]], [l[i], h[i]], color=color, linewidth=0.5)

    # MA
    cs = pd.Series(c)
    for win, col in [(5, "#1f77b4"), (20, "#ff7f0e"), (60, "#9467bd"), (100, "#7f7f7f")]:
        ma = cs.rolling(win).mean()
        axK.plot(x, ma, color=col, linewidth=0.9, label=f"MA{win}")

    # 方法命中三角箭头（在 cutoff 上方）
    cutoff_idx = n - 1   # 最后一根 = cutoff
    cutoff_high = h[cutoff_idx]
    y_offset = (h.max() - l.min()) * 0.05
    arrow_y = cutoff_high + y_offset
    for i, m in enumerate(hits):
        col = METHOD_COLORS.get(m, "black")
        axK.annotate(m, xy=(cutoff_idx, cutoff_high),
                     xytext=(cutoff_idx, arrow_y + i * y_offset * 1.2),
                     fontsize=7, color=col, ha="center",
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4,
                                      connectionstyle="arc3"))
    axK.set_title(f"{code} {name}", fontsize=11, weight="bold")
    axK.legend(fontsize=6, loc="upper left", ncol=2)
    axK.grid(alpha=0.3)
    axK.set_ylabel("Price", fontsize=8)
    axK.tick_params(labelsize=7, labelbottom=False)

    # === 成交量 ===
    colors = ["#d62728" if c[i] >= o[i] else "#2ca02c" for i in range(n)]
    axVol.bar(x, v, color=colors, width=width, alpha=0.7)
    axVol.set_ylabel("Vol", fontsize=8)
    axVol.tick_params(labelsize=7, labelbottom=False)
    axVol.grid(alpha=0.3)

    # === MACD ===
    dif, dea, macd = compute_macd(c)
    axMa.plot(x, dif, color="#1f77b4", linewidth=0.8, label="DIF")
    axMa.plot(x, dea, color="#ff7f0e", linewidth=0.8, label="DEA")
    macd_colors = ["#d62728" if m >= 0 else "#2ca02c" for m in macd]
    axMa.bar(x, macd, color=macd_colors, width=width, alpha=0.6)
    axMa.axhline(0, color="gray", linewidth=0.4)
    axMa.set_ylabel("MACD", fontsize=8)
    axMa.legend(fontsize=6, loc="upper left")
    axMa.tick_params(labelsize=7, labelbottom=False)
    axMa.grid(alpha=0.3)

    # === 资金流（累计）===
    if df_m is not None and len(df_m) > 0:
        df_m = df_m.copy()
        df_m["elg"] = df_m.buy_elg_amount - df_m.sell_elg_amount
        df_m["lg"]  = df_m.buy_lg_amount  - df_m.sell_lg_amount
        df_m["sm"]  = df_m.buy_sm_amount  - df_m.sell_sm_amount
        df_m["main"] = df_m["elg"] + df_m["lg"]
        # 对齐到 df_d 日期
        merged = df_d[["trade_date"]].merge(df_m[["trade_date","elg","lg","sm","main"]],
                                              on="trade_date", how="left").fillna(0)
        for col, color, label, lw, ls in [
            ("main", "#d62728", "主力", 1.5, "-"),
            ("elg",  "#1f77b4", "机构", 1.0, "-"),
            ("lg",   "#ff7f0e", "游资", 1.0, "-"),
            ("sm",   "#2ca02c", "散户", 0.8, "--"),
        ]:
            cum = merged[col].cumsum()
            axMf.plot(x, cum, color=color, linewidth=lw, label=label,
                      linestyle=ls, alpha=0.85)
            axMf.fill_between(x, 0, cum, where=(cum>0) & (col=="main"),
                              color=color, alpha=0.06)
            axMf.fill_between(x, 0, cum, where=(cum<0) & (col=="main"),
                              color="#2ca02c", alpha=0.06)
        axMf.axhline(0, color="gray", linewidth=0.4)
    axMf.set_ylabel("累计资金(万元)", fontsize=8)
    axMf.legend(fontsize=6, loc="upper left", ncol=2)
    axMf.tick_params(labelsize=7)
    axMf.grid(alpha=0.3)

    # X 轴标签（只在最底）
    n_ticks = min(6, n)
    tick_idx = np.linspace(0, n-1, n_ticks).astype(int)
    axMf.set_xticks(tick_idx)
    axMf.set_xticklabels([dt.iloc[i].strftime("%m-%d") for i in tick_idx], fontsize=7)


def plot_tier(tier_name, codes, days, pro):
    print(f"\n[档位] {tier_name} - {len(codes)} 只")
    if len(codes) == 0:
        return
    from datetime import datetime, timedelta
    start = (datetime.strptime(CUTOFF, "%Y%m%d") - timedelta(days=days*2.5)).strftime("%Y%m%d")

    # 拉数据
    data = []
    for c in codes:
        d_d = fetch_daily(pro, c, start, CUTOFF)
        d_m = fetch_moneyflow(pro, c, start, CUTOFF)
        if d_d is None:
            print(f"  {c}: 无 daily")
            continue
        d_d = d_d.tail(days)  # 最近 N 天
        if d_m is not None:
            d_m = d_m.tail(days)
        hits = detect_method_hits(c)
        name = get_name(c)
        data.append((c, name, d_d, d_m, hits))
        time.sleep(0.15)

    n = len(data)
    if n == 0: return
    # Figure: cols × 4 rows
    width_per_col = 4.5
    fig = plt.figure(figsize=(width_per_col * n, 12))
    gs_main = GridSpec(1, n, figure=fig, wspace=0.25)

    for i, (c, nm, d_d, d_m, hits) in enumerate(data):
        gs_col = gs_main[0, i].subgridspec(4, 1, height_ratios=[3, 1, 1, 1.5], hspace=0.05)
        plot_one_stock(fig, gs_col, c, nm, d_d, d_m, hits)

    fig.suptitle(f"档位: {tier_name}  (cutoff={CUTOFF})", fontsize=15, weight="bold", y=0.995)

    # 全局 method legend
    legend_handles = []
    for m, col in METHOD_COLORS.items():
        legend_handles.append(plt.Line2D([0],[0], marker='v', color=col, markersize=10,
                                          linestyle='', label=m))
    fig.legend(handles=legend_handles, loc="lower center", ncol=5,
               fontsize=10, bbox_to_anchor=(0.5, -0.005))

    safe_name = tier_name.replace(" ", "_").replace("（", "_").replace("）", "_").replace("/", "")
    out_fp = OUT_DIR / f"tier_{safe_name}_{CUTOFF}.png"
    plt.savefig(out_fp, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out_fp}")
    return out_fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120)
    args = ap.parse_args()

    import tushare as ts
    from config import load_config
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()

    saved = []
    for tier_name, codes in TIERS.items():
        fp = plot_tier(tier_name, codes, args.days, pro)
        if fp: saved.append(fp)

    print(f"\n[完成] {len(saved)} 张图位于 {OUT_DIR}")
    # 拷贝到斑节虾
    import shutil
    bd = Path("D:/BaiduSyncdisk/2026-04/斑节虾/资金流图")
    bd.mkdir(parents=True, exist_ok=True)
    for fp in saved:
        shutil.copy2(fp, bd / fp.name)
        print(f"  copied {fp.name}")


if __name__ == "__main__":
    main()
