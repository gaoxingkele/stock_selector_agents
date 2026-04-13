#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
趋势线突破评分模块 v2

基于 trendln 库检测支撑线/阻力线，判断当前价格相对趋势线的位置，
输出 trendline_score（正=看多，0=无信号）。

v2 改进（基于34天×5086样本回测）：
  - 只对「强突破 + 放量」给高分（回测验证 T+5 +0.8% alpha）
  - 去掉弱信号加分（tl 1~19 回测证明是陷阱，T+5 -0.38%）
  - 去掉看空排除（跌破支撑的超跌反弹收益反而更好）
  - 趋势线窗口限120根，要求触及点近60根内有效
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_trendln = None

def _ensure_trendln():
    global _trendln
    if _trendln is None:
        try:
            import trendln
            _trendln = trendln
        except ImportError:
            logger.warning("trendln 未安装 (pip install trendln)")
    return _trendln


def _daily_to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return df
    return df.resample("W-FRI").agg({
        "Open": "first", "High": "max",
        "Low": "min", "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Open"])


def calc_trendline_score(df: pd.DataFrame,
                         df_weekly: Optional[pd.DataFrame] = None,
                         ) -> Dict:
    """
    计算趋势线突破评分。

    返回:
      trendline_score: 0~50（只加分不扣分，回测证明扣分无效）
      trendline_status: breakout_up / near_breakout_up / neutral
      及支撑/阻力价位等辅助信息
    """
    result = {
        "trendline_score": 0,
        "trendline_status": "neutral",
        "trendline_detail": "",
        "resist_price": None,
        "support_price": None,
        "resist_dist_pct": 0.0,
        "support_dist_pct": 0.0,
        "weekly_score": 0,
    }

    trendln = _ensure_trendln()
    if trendln is None or len(df) < 60:
        return result

    # ── 日线评分 ──
    daily_score, daily_status, daily_detail, resist_p, support_p, r_dist, s_dist = \
        _score_single_timeframe(trendln, df, "日线")

    result["trendline_score"] = daily_score
    result["trendline_status"] = daily_status
    result["trendline_detail"] = daily_detail
    result["resist_price"] = resist_p
    result["support_price"] = support_p
    result["resist_dist_pct"] = r_dist
    result["support_dist_pct"] = s_dist

    # ── 周线评分（共振加成）──
    if df_weekly is None and len(df) >= 100:
        df_weekly = _daily_to_weekly(df)

    if df_weekly is not None and len(df_weekly) >= 20:
        w_score, w_status, w_detail, _, _, _, _ = \
            _score_single_timeframe(trendln, df_weekly, "周线")
        result["weekly_score"] = w_score

        if w_score > 0 and daily_score > 0:
            bonus = min(w_score, 15)
            result["trendline_score"] = min(50, daily_score + bonus)
            result["trendline_detail"] += f" | 周线共振+{bonus}"

    return result


def _score_single_timeframe(trendln, df: pd.DataFrame, label: str
                            ) -> Tuple[int, str, str, Optional[float], Optional[float], float, float]:
    try:
        lows = df["Low"].values.astype(np.float64)
        highs = df["High"].values.astype(np.float64)
        closes = df["Close"].values.astype(np.float64)
        volumes = df["Volume"].values.astype(np.float64)
    except KeyError:
        return (0, "neutral", "缺少OHLCV列", None, None, 0.0, 0.0)

    n = len(df)
    current_price = closes[-1]
    window = min(120, n // 2)

    try:
        mins, maxs = trendln.calc_support_resistance(
            (lows, highs),
            method=trendln.METHOD_NSQUREDLOGN,
            window=window,
        )
    except Exception as e:
        logger.debug(f"[{label}] trendln 计算失败: {e}")
        return (0, "neutral", f"计算失败: {e}", None, None, 0.0, 0.0)

    minimaIdxs, pmin, mintrend, minwindows = mins
    maximaIdxs, pmax, maxtrend, maxwindows = maxs

    # ── 取最佳趋势线（要求近期有效）──
    support_price = None
    resist_price = None
    recency_cutoff = n - 60

    if mintrend:
        for trend_info in mintrend[:5]:
            pts, (slope, intercept, *_) = trend_info
            if len(pts) >= 2 and max(pts) >= recency_cutoff:
                support_price = slope * (n - 1) + intercept
                break

    if maxtrend:
        for trend_info in maxtrend[:5]:
            pts, (slope, intercept, *_) = trend_info
            if len(pts) >= 2 and max(pts) >= recency_cutoff:
                resist_price = slope * (n - 1) + intercept
                break

    # ── 距离计算 ──
    resist_dist_pct = 0.0
    support_dist_pct = 0.0
    if resist_price and resist_price > 0:
        resist_dist_pct = (resist_price - current_price) / current_price * 100
    if support_price and support_price > 0:
        support_dist_pct = (current_price - support_price) / current_price * 100

    # ── 量能确认 ──
    vol_5 = np.mean(volumes[-5:]) if n >= 5 else volumes[-1]
    vol_20 = np.mean(volumes[-20:]) if n >= 20 else vol_5
    volume_expanding = vol_5 > vol_20 * 1.2

    # ── 评分（v2: 只对强突破加分，去掉弱信号和看空扣分）──
    score = 0
    status = "neutral"
    detail = ""

    if resist_price and resist_price > 0:
        overshoot = -resist_dist_pct  # 正数=价格已超过阻力线

        if 0 < overshoot <= 5 and volume_expanding:
            # 核心信号：刚突破阻力线 + 放量确认
            score = 35
            status = "breakout_up"
            detail = f"{label}放量突破阻力¥{resist_price:.2f}(+{overshoot:.1f}%)"

        elif 0 < overshoot <= 3:
            # 刚突破但量能一般（降级）
            score = 20
            status = "breakout_up"
            detail = f"{label}突破阻力¥{resist_price:.2f}(+{overshoot:.1f}%)"

        elif resist_dist_pct > 0 and resist_dist_pct < 2 and volume_expanding:
            # 即将突破 + 放量蓄势（回测中弱信号不如强信号，只给小分）
            score = 20
            status = "near_breakout_up"
            detail = f"{label}逼近阻力¥{resist_price:.2f}({resist_dist_pct:.1f}%)放量蓄势"

        # 其他情况不给分（回测证明弱信号无alpha甚至负alpha）

    if not detail:
        detail = f"{label}中间区域(支撑{support_dist_pct:.1f}%/阻力{resist_dist_pct:.1f}%)"

    return (score, status, detail, resist_price, support_price,
            resist_dist_pct, support_dist_pct)
