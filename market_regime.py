#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大盘状态判定模块（Layer 1 市场择时硬约束）

基于上证指数 sh000001 和沪深 300 sh000300 的历史日线数据，
在任意 cutoff_date 判定当日市场状态：
    - "空头急跌"：极端下跌，L1 应空单或仅保留 top 3
    - "弱势"：下行趋势，L1 应缩减到 3%
    - "震荡"：常态，正常流程
    - "强势"：上行趋势，正常流程（可略放宽）

阶段 1：只输出状态判定结果，不影响选股流程；
阶段 2+：接入 top_pct 控制。

设计原则：
  - 使用硬量化规则，避免情绪分这类主观化指标
  - OR 逻辑（任一条件触发则升级），保持敏感度
  - Point-in-time：只用 cutoff_date 及之前的数据
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class RegimeResult:
    regime: str                       # "空头急跌" / "弱势" / "震荡" / "强势"
    reason: str                       # 触发原因
    indicators: Dict[str, float]      # 关键指标快照

    def to_dict(self) -> Dict:
        return {
            "regime":      self.regime,
            "regime_reason": self.reason,
            "indicators":  self.indicators,
        }


# ═══════════════════════════════════════════════════════════════════════════
#  阈值配置（Proposal 4.5 节已确认）
# ═══════════════════════════════════════════════════════════════════════════

# 空头急跌
CRASH_2D_PCT   = -1.5   # 连续 2 日每日跌幅 > 1.5%
CRASH_5D_PCT   = -5.0   # 5 日累计跌幅 > 5%
CRASH_1D_PCT   = -2.5   # 单日跌幅 > 2.5%

# 弱势
WEAK_MA20_DOWN       = True    # MA20 向下
WEAK_5D_CUMRET_PCT   = -2.0    # 5 日累计跌 > 2%

# 强势
STRONG_MA20_UP_PCT   = 1.02    # 收盘 > MA20 × 1.02
STRONG_5D_CUMRET_PCT = 3.0     # 5 日累计涨 > 3%


# ═══════════════════════════════════════════════════════════════════════════
#  指数数据加载
# ═══════════════════════════════════════════════════════════════════════════

def _load_index_bars(tdx, symbol: str, cutoff_date: str, days: int = 30) -> Optional[pd.DataFrame]:
    """从 TDX 加载指数 OHLCV，并截断到 cutoff_date（含）之前。"""
    try:
        df = tdx.daily(symbol=symbol)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None

    # 日期列处理
    if "date" in df.columns:
        df = df.copy()
        df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d")
    else:
        df = df.copy()
        try:
            df["date_str"] = pd.Series(df.index).apply(
                lambda x: pd.to_datetime(x).strftime("%Y%m%d")
            ).values
        except Exception:
            return None

    df = df[df["date_str"] <= cutoff_date].tail(days)
    if len(df) < 5:
        return None
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  核心判定函数
# ═══════════════════════════════════════════════════════════════════════════

def classify_market_regime(tdx, cutoff_date: str) -> RegimeResult:
    """
    根据 cutoff_date 的上证指数历史数据判定市场状态。

    参数:
        tdx: TdxReader 或类似接口（有 .daily(symbol=...) 方法）
        cutoff_date: YYYYMMDD 字符串

    返回: RegimeResult
    """
    # 加载上证 30 日数据（足够计算 MA20 + 5 日累计）
    df = _load_index_bars(tdx, "sh000001", cutoff_date, days=30)
    if df is None or len(df) < 21:
        return RegimeResult(
            regime="震荡", reason="数据不足，默认震荡",
            indicators={}
        )

    close = df["close"].astype(float).values
    # 计算指标
    prev_close = close[:-1]
    cur_close  = close[-1]

    # 单日涨跌
    day_1_ret = (cur_close - close[-2]) / close[-2] * 100
    day_2_ret = (close[-2] - close[-3]) / close[-3] * 100 if len(close) >= 3 else 0.0

    # 5 日累计
    if len(close) >= 6:
        ret_5d = (cur_close - close[-6]) / close[-6] * 100
    else:
        ret_5d = 0.0

    # MA20
    ma20_current  = float(np.mean(close[-20:]))  if len(close) >= 20 else cur_close
    ma20_prev_5   = float(np.mean(close[-25:-5])) if len(close) >= 25 else ma20_current
    ma20_trend    = (ma20_current - ma20_prev_5) / ma20_prev_5 * 100 if ma20_prev_5 else 0.0
    close_vs_ma20 = cur_close / ma20_current if ma20_current else 1.0

    indicators = {
        "close":         round(cur_close, 2),
        "day_1_ret_pct": round(day_1_ret, 2),
        "day_2_ret_pct": round(day_2_ret, 2),
        "ret_5d_pct":    round(ret_5d, 2),
        "ma20":          round(ma20_current, 2),
        "ma20_trend_pct": round(ma20_trend, 2),
        "close_vs_ma20":  round(close_vs_ma20, 4),
    }

    # ── Layer 1.1 空头急跌（最高优先级）──────────────────
    if day_1_ret < CRASH_1D_PCT:
        return RegimeResult(
            regime="空头急跌",
            reason=f"单日跌幅 {day_1_ret:.2f}% < {CRASH_1D_PCT}%",
            indicators=indicators,
        )
    if day_1_ret < CRASH_2D_PCT and day_2_ret < CRASH_2D_PCT:
        return RegimeResult(
            regime="空头急跌",
            reason=f"连续 2 日跌幅 {day_2_ret:.2f}%, {day_1_ret:.2f}%",
            indicators=indicators,
        )
    if ret_5d < CRASH_5D_PCT:
        return RegimeResult(
            regime="空头急跌",
            reason=f"5 日累计跌 {ret_5d:.2f}% < {CRASH_5D_PCT}%",
            indicators=indicators,
        )

    # ── Layer 1.2 强势 ────────────────────────────────
    if close_vs_ma20 > STRONG_MA20_UP_PCT and ma20_trend > 0:
        return RegimeResult(
            regime="强势",
            reason=f"收盘高于 MA20×{STRONG_MA20_UP_PCT} 且 MA20 向上",
            indicators=indicators,
        )
    if ret_5d > STRONG_5D_CUMRET_PCT and ma20_trend > 0:
        return RegimeResult(
            regime="强势",
            reason=f"5 日涨幅 {ret_5d:.2f}% 且 MA20 向上",
            indicators=indicators,
        )

    # ── Layer 1.3 弱势 ────────────────────────────────
    if ma20_trend < 0 and ret_5d < WEAK_5D_CUMRET_PCT:
        return RegimeResult(
            regime="弱势",
            reason=f"MA20 向下 ({ma20_trend:.2f}%) 且 5 日跌 {ret_5d:.2f}%",
            indicators=indicators,
        )
    if ret_5d < WEAK_5D_CUMRET_PCT:
        return RegimeResult(
            regime="弱势",
            reason=f"5 日跌幅 {ret_5d:.2f}%",
            indicators=indicators,
        )

    # ── 默认震荡 ──────────────────────────────────────
    return RegimeResult(
        regime="震荡", reason="常态",
        indicators=indicators,
    )
