#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
趋势线检测库对比测试

用同一只股票的真实TDX日线数据，分别调用4个库进行支撑线/阻力线检测，
将结果绘制到统一的K线图上，方便视觉对比精准度。

用法:
  python compare_trendline_libs.py                    # 默认 000001 日线
  python compare_trendline_libs.py --code 002460      # 指定股票
  python compare_trendline_libs.py --code 000001 --period weekly  # 周线
  python compare_trendline_libs.py --days 120         # 最近120根K线
"""

import argparse
import os
import struct
import sys
import warnings
from datetime import datetime
from pathlib import Path

# Windows 控制台 UTF-8 输出
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
import mplfinance as mpf
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ===================================================================== #
#  TDX 数据读取（独立，不依赖 data_engine）                                #
# ===================================================================== #

TDX_DIR = Path("D:/tdx")

def read_tdx_day(code: str) -> pd.DataFrame:
    """读取 TDX .day 文件，返回标准 OHLCV DataFrame"""
    if code.startswith(("6", "5", "9")):
        fpath = TDX_DIR / "vipdoc" / "sh" / "lday" / f"sh{code}.day"
    else:
        fpath = TDX_DIR / "vipdoc" / "sz" / "lday" / f"sz{code}.day"

    if not fpath.exists():
        raise FileNotFoundError(f"TDX文件不存在: {fpath}")

    data = fpath.read_bytes()
    n = len(data) // 32
    rows = []
    for i in range(n):
        rec = struct.unpack("IIIIIfII", data[i*32:(i+1)*32])
        date_int, o, h, l, c, vol, amount, _ = rec
        rows.append({
            "date": pd.Timestamp(str(date_int)),
            "Open": o / 100, "High": h / 100,
            "Low": l / 100, "Close": c / 100,
            "Volume": int(vol),
        })
    df = pd.DataFrame(rows)
    df.set_index("date", inplace=True)
    return df


def daily_to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """日线合成周线"""
    return df.resample("W-FRI").agg({
        "Open": "first", "High": "max",
        "Low": "min", "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Open"])


# ===================================================================== #
#  ZigZag 纯 Python 实现（等价于 jbn/ZigZag 的 core.pyx）                  #
# ===================================================================== #

PEAK = 1
VALLEY = -1


def zigzag_pivots(X, up_thresh=0.05, down_thresh=-0.05):
    """
    ZigZag 峰谷检测（纯Python/NumPy实现）

    参数:
      X: 一维价格序列 (ndarray/Series/list)
      up_thresh: 正数，如0.05表示5%反弹标记谷
      down_thresh: 负数，如-0.05表示5%回落标记峰

    返回:
      与X等长的数组: 1=峰, -1=谷, 0=非拐点
    """
    if isinstance(X, pd.Series):
        X = X.values
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    pivots = np.zeros(n, dtype=np.int64)

    # 确定第一个点是峰还是谷
    up_t = up_thresh + 1
    down_t = down_thresh + 1
    initial_pivot = PEAK  # default

    x0 = X[0]
    max_x, min_x = x0, x0
    max_t_idx, min_t_idx = 0, 0
    for t in range(1, n):
        xt = X[t]
        if xt / min_x >= up_t:
            initial_pivot = VALLEY if min_t_idx == 0 else PEAK
            break
        if xt / max_x <= down_t:
            initial_pivot = PEAK if max_t_idx == 0 else VALLEY
            break
        if xt > max_x:
            max_x, max_t_idx = xt, t
        if xt < min_x:
            min_x, min_t_idx = xt, t
    else:
        initial_pivot = VALLEY if X[0] < X[-1] else PEAK

    pivots[0] = initial_pivot
    trend = -initial_pivot
    last_pivot_x = X[0]
    last_pivot_t = 0

    for t in range(1, n):
        x = X[t]
        r = x / last_pivot_x

        if trend == -1:  # 寻找谷底
            if r >= up_t:
                pivots[last_pivot_t] = VALLEY
                trend = PEAK
                last_pivot_x = x
                last_pivot_t = t
            elif x < last_pivot_x:
                last_pivot_x = x
                last_pivot_t = t
        else:  # 寻找峰顶
            if r <= down_t:
                pivots[last_pivot_t] = PEAK
                trend = VALLEY
                last_pivot_x = x
                last_pivot_t = t
            elif x > last_pivot_x:
                last_pivot_x = x
                last_pivot_t = t

    # 最后一个点
    if last_pivot_t == n - 1:
        pivots[last_pivot_t] = trend
    elif pivots[n - 1] == 0:
        pivots[n - 1] = -trend

    return pivots


def zigzag_adaptive(df: pd.DataFrame, atr_mult=1.5, atr_period=14):
    """ATR自适应ZigZag: 用ATR*倍数作为阈值，波动率自适应"""
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    tr = np.maximum(highs - lows,
                    np.maximum(np.abs(highs - np.roll(closes, 1)),
                               np.abs(lows - np.roll(closes, 1))))
    tr[0] = highs[0] - lows[0]
    atr = pd.Series(tr).rolling(atr_period).mean().values
    avg_atr = np.nanmean(atr)
    thresh = (avg_atr * atr_mult) / np.nanmean(closes)
    return zigzag_pivots(closes, up_thresh=thresh, down_thresh=-thresh), thresh


# ===================================================================== #
#  库 1: trendln                                                         #
# ===================================================================== #

def run_trendln(df: pd.DataFrame):
    """运行trendln，返回支撑线和阻力线列表 [(x1,y1,x2,y2,label), ...]"""
    import trendln

    closes = df["Close"].values
    lows = df["Low"].values
    highs = df["High"].values

    lines = []
    try:
        # 用 (Low, High) 分别算支撑和阻力
        mins, maxs = trendln.calc_support_resistance(
            (lows, highs),
            method=trendln.METHOD_NSQUREDLOGN
        )
        minimaIdxs, pmin, mintrend, minwindows = mins
        maximaIdxs, pmax, maxtrend, maxwindows = maxs

        # 取前3条最佳支撑线
        for i, trend_info in enumerate(mintrend[:3]):
            pts, (slope, intercept, *_) = trend_info
            x1, x2 = pts[0], pts[-1]
            y1 = slope * x1 + intercept
            y2 = slope * x2 + intercept
            lines.append((x1, y1, x2, y2, f"trendln-S{i+1}"))

        # 取前3条最佳阻力线
        for i, trend_info in enumerate(maxtrend[:3]):
            pts, (slope, intercept, *_) = trend_info
            x1, x2 = pts[0], pts[-1]
            y1 = slope * x1 + intercept
            y2 = slope * x2 + intercept
            lines.append((x1, y1, x2, y2, f"trendln-R{i+1}"))

        return {
            "lines": lines,
            "support_pivots": minimaIdxs.tolist() if hasattr(minimaIdxs, 'tolist') else list(minimaIdxs),
            "resist_pivots": maximaIdxs.tolist() if hasattr(maximaIdxs, 'tolist') else list(maximaIdxs),
            "error": None,
        }
    except Exception as e:
        return {"lines": [], "support_pivots": [], "resist_pivots": [], "error": str(e)}


# ===================================================================== #
#  库 2: freqtrade/technical                                             #
# ===================================================================== #

def run_technical(df: pd.DataFrame):
    """运行 freqtrade/technical 的 gentrends + segtrends"""
    from technical.trendline import gentrends, segtrends

    closes = df["Close"].values
    n = len(closes)
    lines = []

    try:
        # gentrends: 全局极值趋势线
        result = gentrends(pd.DataFrame({"close": closes}), field="close",
                           window=1/3, charts=False)
        if result is not None and len(result) > 0:
            max_line = result["Max Line"].values
            min_line = result["Min Line"].values
            # 提取首尾坐标
            lines.append((0, min_line[0], n-1, min_line[-1], "tech-genS"))
            lines.append((0, max_line[0], n-1, max_line[-1], "tech-genR"))
    except Exception as e:
        pass

    try:
        # segtrends: 分段趋势线
        result2 = segtrends(pd.DataFrame({"close": closes}), field="close",
                            segments=4, charts=False)
        if result2 is not None and len(result2) > 0:
            max_line2 = result2["Max Line"].values
            min_line2 = result2["Min Line"].values
            lines.append((0, min_line2[0], n-1, min_line2[-1], "tech-segS"))
            lines.append((0, max_line2[0], n-1, max_line2[-1], "tech-segR"))
    except Exception as e:
        pass

    return {"lines": lines, "error": None if lines else "no lines generated"}


# ===================================================================== #
#  库 3: ZigZag (纯Python实现)                                           #
# ===================================================================== #

def run_zigzag(df: pd.DataFrame):
    """运行 ZigZag 峰谷检测 + 简单趋势线拟合"""
    closes = df["Close"].values
    n = len(closes)

    # 固定阈值
    pivots_fixed = zigzag_pivots(closes, up_thresh=0.05, down_thresh=-0.05)
    # ATR自适应阈值
    pivots_atr, thresh = zigzag_adaptive(df)

    lines = []

    # 对ATR自适应的结果做简单趋势线：连接最近的两个谷（支撑）和两个峰（阻力）
    peak_idxs = np.where(pivots_atr == PEAK)[0]
    valley_idxs = np.where(pivots_atr == VALLEY)[0]

    if len(valley_idxs) >= 2:
        # 最近两个谷
        v1, v2 = valley_idxs[-2], valley_idxs[-1]
        lines.append((v1, closes[v1], v2, closes[v2], "zz-S(recent)"))
    if len(peak_idxs) >= 2:
        p1, p2 = peak_idxs[-2], peak_idxs[-1]
        lines.append((p1, closes[p1], p2, closes[p2], "zz-R(recent)"))

    # 全部谷做线性回归 → 长期支撑趋势线
    if len(valley_idxs) >= 2:
        slope, intercept = np.polyfit(valley_idxs, closes[valley_idxs], 1)
        y1 = slope * valley_idxs[0] + intercept
        y2 = slope * valley_idxs[-1] + intercept
        lines.append((valley_idxs[0], y1, valley_idxs[-1], y2, "zz-S(reg)"))

    if len(peak_idxs) >= 2:
        slope, intercept = np.polyfit(peak_idxs, closes[peak_idxs], 1)
        y1 = slope * peak_idxs[0] + intercept
        y2 = slope * peak_idxs[-1] + intercept
        lines.append((peak_idxs[0], y1, peak_idxs[-1], y2, "zz-R(reg)"))

    return {
        "lines": lines,
        "pivots_fixed": pivots_fixed,
        "pivots_atr": pivots_atr,
        "atr_thresh": thresh,
        "peak_idxs": peak_idxs.tolist(),
        "valley_idxs": valley_idxs.tolist(),
        "error": None,
    }


# ===================================================================== #
#  库 4: PatternPy                                                       #
# ===================================================================== #

def run_patternpy(df: pd.DataFrame):
    """运行 PatternPy 的趋势线和支撑阻力检测"""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "_libs", "PatternPy"))
    from tradingpatterns.tradingpatterns import (
        detect_trendline, calculate_support_resistance,
        detect_triangle_pattern, detect_channel, detect_wedge,
    )

    # PatternPy 需要整数索引
    df_work = df[["Open", "High", "Low", "Close", "Volume"]].copy().reset_index(drop=True)
    n = len(df_work)
    lines = []
    patterns = {}

    try:
        df_tl = detect_trendline(df_work.copy())
        if "support" in df_tl.columns:
            sup = df_tl["support"].dropna()
            res = df_tl["resistance"].dropna()
            if len(sup) >= 2:
                lines.append((int(sup.index[0]), float(sup.iloc[0]),
                               int(sup.index[-1]), float(sup.iloc[-1]), "pp-S(trend)"))
            if len(res) >= 2:
                lines.append((int(res.index[0]), float(res.iloc[0]),
                               int(res.index[-1]), float(res.iloc[-1]), "pp-R(trend)"))
    except Exception as e:
        patterns["trendline_error"] = str(e)

    try:
        df_sr = calculate_support_resistance(df_work.copy())
        if "support" in df_sr.columns:
            sup_val = df_sr["support"].dropna().iloc[-1] if len(df_sr["support"].dropna()) > 0 else None
            res_val = df_sr["resistance"].dropna().iloc[-1] if len(df_sr["resistance"].dropna()) > 0 else None
            if sup_val is not None:
                lines.append((0, sup_val, n-1, sup_val, "pp-S(level)"))
            if res_val is not None:
                lines.append((0, res_val, n-1, res_val, "pp-R(level)"))
    except Exception as e:
        patterns["sr_error"] = str(e)

    try:
        df_tri = detect_triangle_pattern(df_work.copy())
        if "triangle_pattern" in df_tri.columns:
            tp = df_tri["triangle_pattern"].dropna()
            if len(tp) > 0:
                patterns["triangle"] = tp.value_counts().to_dict()
    except Exception:
        pass

    try:
        df_ch = detect_channel(df_work.copy())
        if "channel_pattern" in df_ch.columns:
            ch = df_ch["channel_pattern"].dropna()
            if len(ch) > 0:
                patterns["channel"] = ch.value_counts().to_dict()
    except Exception:
        pass

    try:
        df_wd = detect_wedge(df_work.copy())
        if "wedge_pattern" in df_wd.columns:
            wd = df_wd["wedge_pattern"].dropna()
            if len(wd) > 0:
                patterns["wedge"] = wd.value_counts().to_dict()
    except Exception:
        pass

    return {"lines": lines, "patterns": patterns, "error": None if lines else "no lines"}


# ===================================================================== #
#  统一可视化（4张子图 + 1张总图）                                         #
# ===================================================================== #

LIB_COLORS = {
    "trendln":   {"support": "#2196F3", "resist": "#F44336", "pivot": "#9C27B0"},
    "technical": {"support": "#4CAF50", "resist": "#FF9800", "pivot": "#795548"},
    "zigzag":    {"support": "#00BCD4", "resist": "#E91E63", "pivot": "#607D8B"},
    "patternpy": {"support": "#8BC34A", "resist": "#FF5722", "pivot": "#9E9E9E"},
}


def plot_comparison(df: pd.DataFrame, results: dict, code: str, period: str,
                    out_dir: str = "output/compare"):
    """生成对比图: 4张独立子图 + 1张叠加总图"""
    os.makedirs(out_dir, exist_ok=True)
    n = len(df)
    dates = df.index
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values

    # ---------- 4张独立子图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(24, 16))
    fig.suptitle(f"趋势线检测库对比 — {code} {period}线 ({n}根K线)",
                 fontsize=16, fontweight="bold")

    lib_order = ["trendln", "technical", "zigzag", "patternpy"]
    lib_titles = ["① trendln (Hough/凸包)", "② freqtrade/technical (极值连线)",
                  "③ ZigZag (ATR自适应峰谷)", "④ PatternPy (滚动窗口)"]

    for idx, (lib_name, title) in enumerate(zip(lib_order, lib_titles)):
        ax = axes[idx // 2][idx % 2]
        result = results.get(lib_name, {})

        # 画K线（简化为收盘折线+高低范围）
        ax.fill_between(range(n), lows, highs, alpha=0.15, color="gray")
        ax.plot(range(n), closes, color="black", linewidth=0.8, alpha=0.7, label="Close")

        # 画峰谷标记
        if lib_name == "zigzag" and "pivots_atr" in result:
            pv = result["pivots_atr"]
            peak_i = np.where(pv == 1)[0]
            valley_i = np.where(pv == -1)[0]
            ax.scatter(peak_i, closes[peak_i], color=LIB_COLORS[lib_name]["resist"],
                       marker="v", s=60, zorder=5, label="Peak")
            ax.scatter(valley_i, closes[valley_i], color=LIB_COLORS[lib_name]["support"],
                       marker="^", s=60, zorder=5, label="Valley")

        if lib_name == "trendln":
            sp = result.get("support_pivots", [])
            rp = result.get("resist_pivots", [])
            if sp:
                valid_sp = [i for i in sp if 0 <= i < n]
                if valid_sp:
                    ax.scatter(valid_sp, lows[valid_sp], color=LIB_COLORS[lib_name]["support"],
                               marker="^", s=50, zorder=5, label="Support Pivot")
            if rp:
                valid_rp = [i for i in rp if 0 <= i < n]
                if valid_rp:
                    ax.scatter(valid_rp, highs[valid_rp], color=LIB_COLORS[lib_name]["resist"],
                               marker="v", s=50, zorder=5, label="Resist Pivot")

        # 画趋势线
        lines = result.get("lines", [])
        for x1, y1, x2, y2, label in lines:
            is_support = "S" in label or "support" in label.lower()
            color = LIB_COLORS[lib_name]["support" if is_support else "resist"]
            ls = "-" if is_support else "--"
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=2, linestyle=ls,
                    alpha=0.8, label=label)

        # 错误信息
        err = result.get("error")
        if err:
            ax.text(0.5, 0.02, f"⚠ {err}", transform=ax.transAxes,
                    fontsize=9, color="red", ha="center")

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(fontsize=8, loc="upper left", ncol=2)
        ax.set_xlim(0, n - 1)
        ax.grid(True, alpha=0.3)

        # X轴日期标签（等间隔取）
        tick_step = max(1, n // 8)
        tick_pos = list(range(0, n, tick_step))
        tick_labels = [dates[i].strftime("%m/%d") for i in tick_pos]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels, fontsize=8, rotation=30)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fname = f"{out_dir}/compare_{code}_{period}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[对比图] {fname}")

    # ---------- 叠加总图 ----------
    fig2, ax2 = plt.subplots(figsize=(20, 10))
    ax2.fill_between(range(n), lows, highs, alpha=0.12, color="gray")
    ax2.plot(range(n), closes, color="black", linewidth=1, alpha=0.6, label="Close")

    for lib_name in lib_order:
        result = results.get(lib_name, {})
        lines = result.get("lines", [])
        for x1, y1, x2, y2, label in lines:
            is_support = "S" in label or "support" in label.lower()
            color = LIB_COLORS[lib_name]["support" if is_support else "resist"]
            ls = "-" if is_support else "--"
            ax2.plot([x1, x2], [y1, y2], color=color, linewidth=1.5,
                     linestyle=ls, alpha=0.7, label=f"{lib_name}:{label}")

    ax2.set_title(f"全部趋势线叠加 — {code} {period}线", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=7, loc="upper left", ncol=4, framealpha=0.8)
    ax2.set_xlim(0, n - 1)
    ax2.grid(True, alpha=0.3)
    tick_step = max(1, n // 10)
    tick_pos = list(range(0, n, tick_step))
    tick_labels = [dates[i].strftime("%m/%d") for i in tick_pos]
    ax2.set_xticks(tick_pos)
    ax2.set_xticklabels(tick_labels, fontsize=8, rotation=30)

    fname2 = f"{out_dir}/overlay_{code}_{period}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    fig2.savefig(fname2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"[叠加图] {fname2}")

    return fname, fname2


# ===================================================================== #
#  打印评分摘要                                                          #
# ===================================================================== #

def print_summary(results: dict):
    """打印各库结果摘要"""
    print("\n" + "=" * 70)
    print("  各库检测结果摘要")
    print("=" * 70)

    for lib_name in ["trendln", "technical", "zigzag", "patternpy"]:
        r = results.get(lib_name, {})
        lines = r.get("lines", [])
        err = r.get("error")
        print(f"\n  [{lib_name}]")
        if err:
            print(f"    ⚠ 错误: {err}")
        print(f"    检测到 {len(lines)} 条线:")
        for x1, y1, x2, y2, label in lines:
            slope = (y2 - y1) / max(x2 - x1, 1)
            direction = "↗" if slope > 0.001 else ("↘" if slope < -0.001 else "→")
            print(f"      {label:20s}  [{x1:>3d}→{x2:>3d}]  "
                  f"¥{y1:.2f}→¥{y2:.2f}  斜率={slope:+.4f} {direction}")

        # ZigZag 额外信息
        if lib_name == "zigzag":
            print(f"    ATR阈值: {r.get('atr_thresh', 0):.4f} "
                  f"({r.get('atr_thresh', 0)*100:.2f}%)")
            print(f"    峰: {len(r.get('peak_idxs', []))}个  "
                  f"谷: {len(r.get('valley_idxs', []))}个")

        # PatternPy 形态
        if lib_name == "patternpy":
            patterns = r.get("patterns", {})
            if patterns:
                for k, v in patterns.items():
                    if not k.endswith("_error"):
                        print(f"    形态-{k}: {v}")

    print("\n" + "=" * 70)


# ===================================================================== #
#  主程序                                                                #
# ===================================================================== #

def main():
    parser = argparse.ArgumentParser(description="趋势线检测库对比测试")
    parser.add_argument("--code", default="000001", help="股票代码 (默认 000001)")
    parser.add_argument("--period", default="daily", choices=["daily", "weekly"],
                        help="周期: daily/weekly")
    parser.add_argument("--days", type=int, default=250, help="K线根数 (默认250)")
    parser.add_argument("--libs", default="all",
                        help="要测试的库，逗号分隔 (trendln,technical,zigzag,patternpy)")
    args = parser.parse_args()

    # 设置中文字体
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 读取数据
    print(f"读取 {args.code} TDX数据...")
    df = read_tdx_day(args.code)
    if args.period == "weekly":
        df = daily_to_weekly(df)
    df = df.tail(args.days)
    print(f"  {args.period}线: {len(df)}根  "
          f"({df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')})")

    # 选择要跑的库
    if args.libs == "all":
        libs_to_run = ["trendln", "technical", "zigzag", "patternpy"]
    else:
        libs_to_run = [x.strip() for x in args.libs.split(",")]

    results = {}

    # 逐库运行
    for lib_name in libs_to_run:
        print(f"\n运行 [{lib_name}]...")
        try:
            if lib_name == "trendln":
                results["trendln"] = run_trendln(df)
            elif lib_name == "technical":
                results["technical"] = run_technical(df)
            elif lib_name == "zigzag":
                results["zigzag"] = run_zigzag(df)
            elif lib_name == "patternpy":
                results["patternpy"] = run_patternpy(df)
            print(f"  ✓ 完成")
        except Exception as e:
            print(f"  ✗ 失败: {e}")
            import traceback
            traceback.print_exc()
            results[lib_name] = {"lines": [], "error": str(e)}

    # 摘要
    print_summary(results)

    # 绘图
    print("\n生成对比图...")
    f1, f2 = plot_comparison(df, results, args.code, args.period)

    print(f"\n完成！请查看:")
    print(f"  {f1}")
    print(f"  {f2}")


if __name__ == "__main__":
    main()
