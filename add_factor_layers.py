#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
为 results_v7C.json 增补 L2 / L5 / L6 层级因子，填补因子健康度报告的缺口。

输入: output/backtest_history/results_v7C.json
输出: output/backtest_history/results_v7C_enriched.json
       (每个 l1_details[code] 增加新字段)

新增因子 (point-in-time, 仅用 cutoff_date 及之前的 TDX 数据):

  L2 Tail Risk & Fragility:
    - downside_vol_20d   : 过去 20 日仅负收益的标准差 (年化)
    - max_dd_60d         : 过去 60 日最大回撤 (最大跌幅 %)
    - tail_left_5pct_60d : 过去 60 日日收益 5% 分位数

  L5 Multi-Scale Complexity:
    - vol_ratio_5_20d    : 5 日波动率 / 20 日波动率
    - hurst_60d          : Hurst 指数 (R/S 法简化, 60 日)

  L6 Stability & Regime-Gating:
    - vol_z_60d          : 当前 5 日波动率 vs 60 日均值的 z-score
    - sign_entropy_20d   : 过去 20 日收益符号熵 (0=趋势/1=随机)

需要本地 TDX (mootdx) 数据。运行约 5-10 分钟（6000+ 个 (date, code) 对）。
"""
import json
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
SRC = BASE / "output" / "backtest_history" / "results_v7C.json"
DST = BASE / "output" / "backtest_history" / "results_v7C_enriched.json"


# ── 因子计算 ──────────────────────────────────────────────────

def _safe_returns(close: np.ndarray) -> np.ndarray:
    """日收益序列 (剔除前导 nan/0)"""
    if len(close) < 2:
        return np.array([])
    r = np.diff(close) / close[:-1]
    r = r[np.isfinite(r)]
    return r


def downside_vol_20d(close: np.ndarray) -> Optional[float]:
    r = _safe_returns(close[-21:])
    if len(r) < 10:
        return None
    neg = r[r < 0]
    if len(neg) < 3:
        return 0.0
    return float(np.std(neg) * np.sqrt(252))


def max_dd_60d(close: np.ndarray) -> Optional[float]:
    if len(close) < 30:
        return None
    seq = close[-60:]
    peak = np.maximum.accumulate(seq)
    dd = (seq - peak) / peak
    return float(np.min(dd))  # 负数, 越深越差


def tail_left_5pct_60d(close: np.ndarray) -> Optional[float]:
    r = _safe_returns(close[-61:])
    if len(r) < 30:
        return None
    return float(np.percentile(r, 5))


def vol_ratio_5_20d(close: np.ndarray) -> Optional[float]:
    r = _safe_returns(close[-21:])
    if len(r) < 20:
        return None
    s5 = float(np.std(r[-5:]))
    s20 = float(np.std(r))
    if s20 < 1e-9:
        return None
    return s5 / s20


def hurst_60d(close: np.ndarray) -> Optional[float]:
    """简化版 Hurst (R/S 法) - 用 60 日对数收益。
    H ≈ 0.5: 随机游走; H > 0.5: 趋势性; H < 0.5: 均值回归。
    """
    if len(close) < 60:
        return None
    seq = close[-60:]
    log_ret = np.diff(np.log(seq))
    if len(log_ret) < 50 or np.std(log_ret) < 1e-9:
        return None
    # R/S 多 lag 估计
    lags = [5, 10, 15, 20, 30]
    rs_vals = []
    for n in lags:
        if len(log_ret) < n + 1:
            continue
        # 切成 m 段
        m = len(log_ret) // n
        if m < 1:
            continue
        rs_segs = []
        for i in range(m):
            seg = log_ret[i*n:(i+1)*n]
            if len(seg) < 3 or np.std(seg) < 1e-12:
                continue
            mean = np.mean(seg)
            cum = np.cumsum(seg - mean)
            R = np.ptp(cum)  # range
            S = np.std(seg, ddof=0)
            if S > 1e-12:
                rs_segs.append(R / S)
        if rs_segs:
            rs_vals.append((n, np.mean(rs_segs)))
    if len(rs_vals) < 3:
        return None
    xs = np.log([n for n, _ in rs_vals])
    ys = np.log([rs for _, rs in rs_vals])
    if np.std(xs) < 1e-9:
        return None
    slope, _ = np.polyfit(xs, ys, 1)
    return float(slope)


def vol_z_60d(close: np.ndarray) -> Optional[float]:
    """当前 5 日波动率 vs 60 日 5 日波动率均值的 z-score"""
    if len(close) < 65:
        return None
    r = _safe_returns(close[-65:])
    if len(r) < 60:
        return None
    # rolling 5d std
    rolling5 = pd.Series(r).rolling(5).std()
    rolling5 = rolling5.dropna().values
    if len(rolling5) < 30:
        return None
    cur = rolling5[-1]
    mu = np.mean(rolling5)
    sd = np.std(rolling5)
    if sd < 1e-9:
        return None
    return float((cur - mu) / sd)


def sign_entropy_20d(close: np.ndarray) -> Optional[float]:
    """20 日收益符号熵: H = -sum(p log p) 归一化到 [0, 1].
    1 = 涨跌均匀(随机), 0 = 全涨或全跌(强趋势).
    """
    r = _safe_returns(close[-21:])
    if len(r) < 15:
        return None
    pos = (r > 0).sum()
    neg = (r <= 0).sum()
    n = pos + neg
    if n == 0:
        return None
    p_pos = pos / n
    p_neg = neg / n
    H = 0.0
    for p in (p_pos, p_neg):
        if p > 1e-9:
            H -= p * np.log(p)
    return float(H / np.log(2))  # normalize to [0,1]


def compute_factors(close_series: np.ndarray) -> dict:
    """对单只股票的截止日收盘价序列, 计算 7 个新因子"""
    return {
        "downside_vol_20d":   downside_vol_20d(close_series),
        "max_dd_60d":         max_dd_60d(close_series),
        "tail_left_5pct_60d": tail_left_5pct_60d(close_series),
        "vol_ratio_5_20d":    vol_ratio_5_20d(close_series),
        "hurst_60d":          hurst_60d(close_series),
        "vol_z_60d":          vol_z_60d(close_series),
        "sign_entropy_20d":   sign_entropy_20d(close_series),
    }


# ── 主流程 ─────────────────────────────────────────────────────

def main():
    if not SRC.exists():
        print(f"[错误] 找不到 {SRC}")
        sys.exit(1)
    print(f"加载: {SRC.name}")
    data = json.loads(SRC.read_text(encoding="utf-8"))
    print(f"  天数: {len(data)}")

    # 初始化 TDX
    print("初始化 TDX...")
    from mootdx.reader import Reader as TdxReader
    tdx = TdxReader.factory(market="std", tdxdir="d:/tdx")

    # 收集所有需要的 (code, cutoff_date) 对，按 code 分组以最小化磁盘 I/O
    code_to_dates = {}
    for day in data:
        cd = day["cutoff_date"]
        for code in (day.get("l1_details") or {}).keys():
            code_to_dates.setdefault(code, set()).add(cd)
    n_pairs = sum(len(s) for s in code_to_dates.values())
    print(f"  待计算 (code, date) 对: {n_pairs} ({len(code_to_dates)} 只代码)")

    # cache: code -> DataFrame (full history)
    code_factors: dict = {}  # (code, date) -> {factor: value}
    n_loaded = 0
    n_skipped_no_data = 0

    for ci, (code, dates_set) in enumerate(code_to_dates.items()):
        try:
            df = tdx.daily(symbol=code)
            if df is None or len(df) < 70:
                n_skipped_no_data += len(dates_set)
                continue
            n_loaded += 1
            # 标准化 date 列
            if "date" in df.columns:
                date_idx = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
            else:
                date_idx = pd.Series(df.index).apply(
                    lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
            close = df["close"].values.astype(float)

            for cd in dates_set:
                # 找到 cutoff_date 当日或之前的最近一根
                mask = date_idx <= cd
                if not mask.any():
                    continue
                end_idx = mask.sum()
                # 取过去 80 根, 保证 60 日 lookback 充足
                start_idx = max(0, end_idx - 80)
                window = close[start_idx:end_idx]
                if len(window) < 30:
                    continue
                code_factors[(code, cd)] = compute_factors(window)
        except Exception as e:
            n_skipped_no_data += len(dates_set)
            continue

        if (ci + 1) % 200 == 0:
            print(f"  ...{ci+1}/{len(code_to_dates)} 只代码已处理 (累计 {len(code_factors)} 个 cell)")

    print(f"\n完成因子计算: {len(code_factors)}/{n_pairs} 个 cell (跳过 {n_skipped_no_data})")
    print(f"  已加载代码: {n_loaded}/{len(code_to_dates)}")

    # 注入到 results 副本
    n_injected = 0
    for day in data:
        cd = day["cutoff_date"]
        l1d = day.get("l1_details") or {}
        for code, det in l1d.items():
            f = code_factors.get((code, cd))
            if not f:
                continue
            for k, v in f.items():
                if v is not None and np.isfinite(v):
                    det[k] = round(float(v), 6)
            n_injected += 1

    print(f"已注入 {n_injected}/{n_pairs} 个 cell 的因子")

    # 写出
    DST.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"\n写出: {DST.name}")


if __name__ == "__main__":
    main()
