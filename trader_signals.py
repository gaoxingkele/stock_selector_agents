#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
操盘手经验选股 — 触发检测模块

策略 1：MA150 回踩/突破站稳（中线）
  1A 回踩不破：
     - bar[-3] 最低价 ≤ MA150 ≤ 最高价 且 收盘 > MA150（踩线收回）
     - bar[-2], bar[-1] 收盘都 ≥ MA150
     - 最近 3 日均量 ≤ 前 10 日均量 × 70%
  1B 突破站稳：
     - bar[-3] 收盘从下方穿越 MA150（前一日收盘 < MA150，当日收盘 ≥ MA150）
     - 过去 20 日内没有其他相同的"上穿"事件（首次突破）
     - bar[-2], bar[-1] 收盘都 ≥ MA150

策略 2：涨停后缩半量（超短线）
  - cutoff 往前 3~7 个交易日内有 D0 涨停（涨幅 ≥ 9.8%）
  - D1 = D0 次日，量 > 前 5 日均量 × 1.5，且 D1 非涨停
  - cutoff 日量 ≤ D1 量 × 50%

接口：
  detect_signals(df, cutoff_ts) -> List[Dict]
    返回 0..3 条命中记录（S1_A / S1_B / S2，互不排斥）
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ── 参数常量 ─────────────────────────────────────────────────────────────
MA_WIN = 150                       # MA 窗口
S1_VOL_PRIOR_WIN = 10              # 策略1 前期均量窗口
S1_VOL_SHRINK_RATIO = 0.7          # 策略1 缩量阈值
S1_BREAKOUT_LOOKBACK = 20          # 策略1B 首次突破回溯窗口
S2_MAX_LOOKBACK = 7                # 策略2 D0 最远回溯交易日数
S2_MIN_LOOKBACK = 3                # 策略2 D0 最近回溯（D3 检查起点）
S2_LIMIT_UP_PCT = 9.8              # 涨停幅度阈值（主板）
S2_D1_VOL_PRIOR_WIN = 5            # D1 放量参考前 N 日均量
S2_D1_VOL_MULT = 1.5               # D1 放量倍数
S2_SHRINK_HALF = 0.5               # 缩半量阈值


def _compute_ma(close: np.ndarray, win: int) -> np.ndarray:
    """SMA，首 win-1 项为 NaN"""
    if len(close) < win:
        return np.full_like(close, np.nan, dtype=float)
    ma = np.full_like(close, np.nan, dtype=float)
    cumsum = np.cumsum(np.insert(close.astype(float), 0, 0.0))
    ma[win - 1:] = (cumsum[win:] - cumsum[:-win]) / win
    return ma


def _detect_s1(df: pd.DataFrame) -> Optional[Dict]:
    """
    策略 1：MA150 回踩/突破站稳
    df: 截断到 cutoff 的 OHLCV，列 Open/High/Low/Close/Volume
    返回 1A / 1B 命中 dict，或 None
    """
    n = len(df)
    if n < MA_WIN + S1_BREAKOUT_LOOKBACK + 5:
        return None

    close = df["Close"].values.astype(float)
    low = df["Low"].values.astype(float)
    high = df["High"].values.astype(float)
    volume = df["Volume"].values.astype(float)
    ma150 = _compute_ma(close, MA_WIN)

    # 3 日确认窗口：bar[-3] 触发日 / bar[-2], bar[-1] 后续两日
    if np.isnan(ma150[-3]) or np.isnan(ma150[-2]) or np.isnan(ma150[-1]):
        return None

    # 后两日收盘都 ≥ MA150（共同确认条件）
    if close[-2] < ma150[-2] or close[-1] < ma150[-1]:
        return None

    # ── 1A 回踩不破 ────────────────────────────────────────
    m_trig = ma150[-3]
    trig_touch = (low[-3] <= m_trig <= high[-3]) and (close[-3] > m_trig)

    trig_volume_ok = False
    if trig_touch:
        recent_3_avg = volume[-3:].mean()
        prior_start = -3 - S1_VOL_PRIOR_WIN
        prior_end = -3
        if n + prior_start >= 0:
            prior_avg = volume[prior_start:prior_end].mean()
            if prior_avg > 0:
                trig_volume_ok = recent_3_avg <= prior_avg * S1_VOL_SHRINK_RATIO

    if trig_touch and trig_volume_ok:
        return {
            "strategy": "S1_A",
            "ma150": round(float(m_trig), 2),
            "touch_close": round(float(close[-3]), 2),
            "touch_low": round(float(low[-3]), 2),
            "recent_3_vol_avg": int(volume[-3:].mean()),
            "prior_10_vol_avg": int(volume[-13:-3].mean()),
            "vol_ratio": round(float(volume[-3:].mean() / volume[-13:-3].mean()), 2),
        }

    # ── 1B 突破站稳 ────────────────────────────────────────
    # bar[-3] 是突破日：前一日收盘 < MA150[-4]，当日收盘 ≥ MA150[-3]
    if np.isnan(ma150[-4]):
        return None
    breakout_trig = (close[-4] < ma150[-4]) and (close[-3] >= ma150[-3])

    if breakout_trig:
        # 检查 20 日内首次突破：bar[-22] ... bar[-4] 之间没有其他上穿事件
        lookback_start = -3 - S1_BREAKOUT_LOOKBACK  # -23
        if n + lookback_start >= 1:  # 需要 i-1 可访问
            has_prior_breakout = False
            for i in range(n + lookback_start, n - 3):
                if np.isnan(ma150[i - 1]) or np.isnan(ma150[i]):
                    continue
                if close[i - 1] < ma150[i - 1] and close[i] >= ma150[i]:
                    has_prior_breakout = True
                    break
            if not has_prior_breakout:
                return {
                    "strategy": "S1_B",
                    "ma150": round(float(ma150[-3]), 2),
                    "breakout_close": round(float(close[-3]), 2),
                    "prev_close": round(float(close[-4]), 2),
                }

    return None


def _detect_s2(df: pd.DataFrame) -> Optional[Dict]:
    """
    策略 2：涨停后缩半量
    df: 截断到 cutoff 的 OHLCV
    返回命中 dict，或 None
    """
    n = len(df)
    # 需要 D0 最远 7 日前，D0 的前 5 日均量参考，再前 1 日算 D_-1
    min_len = S2_MAX_LOOKBACK + S2_D1_VOL_PRIOR_WIN + 2
    if n < min_len:
        return None

    close = df["Close"].values.astype(float)
    volume = df["Volume"].values.astype(float)

    cutoff_vol = volume[-1]
    cutoff_close = close[-1]

    # 遍历候选 D0：cutoff 往前 3~7 个交易日
    # 负索引：D0 = -4 (D3), -5 (D4), -6 (D5), -7 (D6), -8 (D7)
    # 因为 D0 到 cutoff 共 k+1 天，k=3..7，所以 D0 索引 = -(k+1) = -4..-8
    best_hit = None
    for k in range(S2_MIN_LOOKBACK, S2_MAX_LOOKBACK + 1):
        d0_idx = -(k + 1)
        d1_idx = d0_idx + 1
        dm1_idx = d0_idx - 1
        # 边界检查
        if n + d0_idx < S2_D1_VOL_PRIOR_WIN + 1:
            continue
        if dm1_idx < -n:
            continue

        # D0 涨停判定
        d0_pct = (close[d0_idx] / close[dm1_idx] - 1) * 100
        if d0_pct < S2_LIMIT_UP_PCT:
            continue

        # D1 非涨停
        d1_pct = (close[d1_idx] / close[d0_idx] - 1) * 100
        if d1_pct >= S2_LIMIT_UP_PCT:
            continue

        # D1 放量：D1 量 > 前 5 日均量 × 1.5
        prior_vol_start = d0_idx - S2_D1_VOL_PRIOR_WIN
        prior_vol = volume[prior_vol_start:d0_idx]
        if len(prior_vol) < S2_D1_VOL_PRIOR_WIN:
            continue
        prior_avg = prior_vol.mean()
        if prior_avg <= 0:
            continue
        d1_vol_ratio = volume[d1_idx] / prior_avg
        if d1_vol_ratio < S2_D1_VOL_MULT:
            continue

        # cutoff 缩半量
        if volume[d1_idx] <= 0:
            continue
        shrink_ratio = cutoff_vol / volume[d1_idx]
        if shrink_ratio > S2_SHRINK_HALF:
            continue

        # 命中，取最近的 D0（k 小者优先）
        hit = {
            "strategy": "S2",
            "d0_offset": -k - 1,       # D0 距 cutoff 的交易日偏移
            "d0_pct": round(float(d0_pct), 2),
            "d1_vol_ratio": round(float(d1_vol_ratio), 2),
            "d1_close": round(float(close[d1_idx]), 2),
            "cutoff_close": round(float(cutoff_close), 2),
            "shrink_ratio": round(float(shrink_ratio), 2),
            "days_since_d0": k,
        }
        if best_hit is None or k < best_hit["days_since_d0"]:
            best_hit = hit

    return best_hit


def detect_signals(df: pd.DataFrame, cutoff_ts: Optional[pd.Timestamp] = None) -> List[Dict]:
    """
    检测 cutoff 日的所有命中信号。
    df 必须按日期升序排列，且已截断到 cutoff（包含 cutoff 当天）。
    返回 0..2 条命中记录（S1 和 S2 可同时命中）。
    """
    if cutoff_ts is not None:
        df = df[df.index <= cutoff_ts]
    if len(df) < 30:
        return []

    hits = []
    s1 = _detect_s1(df)
    if s1:
        hits.append(s1)
    s2 = _detect_s2(df)
    if s2:
        hits.append(s2)
    return hits


# ══════════════════════════════════════════════════════════════════════
#  自测
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 构造一个能触发 S1_A 的合成样例
    import datetime as dt
    dates = pd.bdate_range(end=dt.date.today(), periods=200)
    closes = np.concatenate([
        np.linspace(10, 15, 150),     # 长上升
        np.linspace(15, 12, 40),      # 回调到 MA150 附近
        np.array([11.95, 12.05, 12.10, 12.15, 12.20, 12.18, 12.25, 12.30, 12.35, 12.40]),
    ])
    highs = closes * 1.01
    lows = closes * 0.99
    volumes = np.concatenate([
        np.full(190, 1e7),
        np.full(10, 5e6),
    ])
    df = pd.DataFrame({
        "Open": closes, "High": highs, "Low": lows,
        "Close": closes, "Volume": volumes,
    }, index=dates)
    hits = detect_signals(df)
    print("Self-test hits:", hits)
