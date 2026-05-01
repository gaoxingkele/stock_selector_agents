#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TA-Lib 因子封装 — ADX（趋势强度门控）+ MFI（资金流 RSI）

定位：补充 factor_lib.py 的 12 核心因子之外的"速度敏感"指标
- ADX：趋势强度判定 → quant_score_v7C 的门控系数
- MFI：价量综合超买超卖 → 独立评分项

依赖：
  pip install TA-Lib (Windows 需预编译 wheel)
  本环境已确认 TA-Lib 0.6.8 可用
"""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_talib = None
_TALIB_AVAILABLE = None


def _ensure_talib():
    """延迟导入 + 缓存可用性标记"""
    global _talib, _TALIB_AVAILABLE
    if _TALIB_AVAILABLE is None:
        try:
            import talib
            _talib = talib
            _TALIB_AVAILABLE = True
        except ImportError:
            _TALIB_AVAILABLE = False
            logger.warning("TA-Lib 未安装，使用 pandas 降级实现")
    return _TALIB_AVAILABLE


# ══════════════════════════════════════════════════════════════════════
#  降级实现（pandas/numpy，TA-Lib 装不上时使用）
# ══════════════════════════════════════════════════════════════════════

def _adx_pandas(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                period: int = 14) -> float:
    """ADX 降级实现（Wilder 平滑）"""
    n = len(close)
    if n < period * 2 + 1:
        return np.nan

    high = high.astype(float)
    low = low.astype(float)
    close = close.astype(float)

    # True Range
    tr1 = high[1:] - low[1:]
    tr2 = np.abs(high[1:] - close[:-1])
    tr3 = np.abs(low[1:] - close[:-1])
    tr = np.maximum(np.maximum(tr1, tr2), tr3)

    # +DM / -DM
    up_move = high[1:] - high[:-1]
    down_move = low[:-1] - low[1:]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    # Wilder 平滑
    def wilder_smooth(x, p):
        out = np.zeros_like(x)
        out[p - 1] = x[:p].sum()
        for i in range(p, len(x)):
            out[i] = out[i - 1] - out[i - 1] / p + x[i]
        return out

    atr = wilder_smooth(tr, period)
    plus_dm_sm = wilder_smooth(plus_dm, period)
    minus_dm_sm = wilder_smooth(minus_dm, period)

    plus_di = 100 * plus_dm_sm / (atr + 1e-12)
    minus_di = 100 * minus_dm_sm / (atr + 1e-12)
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-12)

    # ADX 再平滑一次
    adx = np.zeros_like(dx)
    adx[period * 2 - 2] = dx[period - 1:period * 2 - 1].mean()
    for i in range(period * 2 - 1, len(dx)):
        adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period

    return float(adx[-1])


def _mfi_pandas(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                volume: np.ndarray, period: int = 14) -> float:
    """MFI 降级实现"""
    n = len(close)
    if n < period + 1:
        return np.nan

    tp = (high + low + close) / 3
    mf = tp * volume
    pos_mf = np.zeros(n)
    neg_mf = np.zeros(n)
    for i in range(1, n):
        if tp[i] > tp[i - 1]:
            pos_mf[i] = mf[i]
        elif tp[i] < tp[i - 1]:
            neg_mf[i] = mf[i]

    pos_sum = pos_mf[-period:].sum()
    neg_sum = neg_mf[-period:].sum()
    if neg_sum < 1e-12:
        return 100.0
    mr = pos_sum / neg_sum
    return float(100 - 100 / (1 + mr))


# ══════════════════════════════════════════════════════════════════════
#  主入口
# ══════════════════════════════════════════════════════════════════════

def calc_talib_factors(df: pd.DataFrame,
                       adx_period: int = 14,
                       mfi_period: int = 14) -> Dict[str, float]:
    """
    计算 ADX + MFI。
    df: 升序 OHLCV，列 Open/High/Low/Close/Volume
    返回 {adx, mfi}；数据不足返回 NaN（调用方需判空）
    """
    result = {"adx": float("nan"), "mfi": float("nan")}

    if df is None or len(df) < adx_period * 2 + 1:
        return result

    high = df["High"].values.astype(np.float64)
    low = df["Low"].values.astype(np.float64)
    close = df["Close"].values.astype(np.float64)
    volume = df["Volume"].values.astype(np.float64)

    if _ensure_talib():
        try:
            adx_arr = _talib.ADX(high, low, close, timeperiod=adx_period)
            mfi_arr = _talib.MFI(high, low, close, volume, timeperiod=mfi_period)
            result["adx"] = float(adx_arr[-1]) if not np.isnan(adx_arr[-1]) else float("nan")
            result["mfi"] = float(mfi_arr[-1]) if not np.isnan(mfi_arr[-1]) else float("nan")
        except Exception as e:
            logger.debug(f"TA-Lib 计算失败降级: {e}")
            result["adx"] = _adx_pandas(high, low, close, adx_period)
            result["mfi"] = _mfi_pandas(high, low, close, volume, mfi_period)
    else:
        result["adx"] = _adx_pandas(high, low, close, adx_period)
        result["mfi"] = _mfi_pandas(high, low, close, volume, mfi_period)

    return result


def adx_gate_coefficient(adx: float) -> float:
    """
    ADX 门控系数：
      ADX < 20 → 0.7（震荡降权）
      ADX > 25 → 1.0（强趋势不干预）
      20~25 线性插值
    NaN 默认中性 0.85
    """
    if adx is None or np.isnan(adx):
        return 0.85
    if adx < 20:
        return 0.7
    if adx > 25:
        return 1.0
    return 0.7 + (adx - 20) * 0.06


# ══════════════════════════════════════════════════════════════════════
#  自测
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import time

    np.random.seed(7)
    n = 200
    closes = np.cumprod(1 + np.random.randn(n) * 0.02) * 100
    highs = closes * (1 + np.abs(np.random.randn(n)) * 0.01)
    lows = closes * (1 - np.abs(np.random.randn(n)) * 0.01)
    opens = closes * (1 + np.random.randn(n) * 0.005)
    volumes = np.random.randint(1_000_000, 5_000_000, size=n).astype(float)
    dates = pd.date_range(end="2026-04-20", periods=n, freq="B")
    df = pd.DataFrame({
        "Open": opens, "High": highs, "Low": lows,
        "Close": closes, "Volume": volumes,
    }, index=dates)

    t0 = time.time()
    f = calc_talib_factors(df)
    dt = (time.time() - t0) * 1000
    print(f"TA-Lib 可用: {_ensure_talib()}")
    print(f"耗时：{dt:.2f} ms")
    print(f"ADX = {f['adx']:.2f}")
    print(f"MFI = {f['mfi']:.2f}")
    print(f"ADX 门控系数 = {adx_gate_coefficient(f['adx']):.2f}")
