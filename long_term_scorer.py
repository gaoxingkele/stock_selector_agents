#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
长线评分模块 v2（周线 + 月线 KDJ/RSI）

设计哲学（基于回测反馈调整）：
  - KDJ 是"滞后信号"：金叉时多头已发生，死叉时空头已发生
    → 金叉不加分（避免追高买入）；死叉作为过滤器扣分（空头趋势通常延续）
  - RSI 单纯超买超卖是"瞬时触碰"，无预测力
    → 改为"低位震荡后拐头向上"（真买入信号）、"高位震荡后向下"（真卖出信号）

参数（用户确认）：
  - KDJ：(9, 3, 3)
  - RSI：周期 14，超卖 30 / 超买 70

评分规则：
  看空（扣分）：
    - 月线 KDJ 死叉（最近 1 期）：-30
    - 周线 KDJ 死叉（最近 1~2 期）：-15
    - 月线 RSI 高位震荡后转向下：-25
    - 周线 RSI 高位震荡后转向下：-15

  看多（加分）：
    - 月线 RSI 低位震荡后拐头向上：+30
    - 周线 RSI 低位震荡后拐头向上：+20

  中性（不加不扣）：
    - KDJ 金叉（滞后信号，已错过最佳入场）
    - RSI 单次超买/超卖触碰（无震荡积累）

震荡定义：
  - 低位震荡：过去 3~4 期 RSI 最大值 < 45，且至少有一期 < 30
  - 高位震荡：过去 3~4 期 RSI 最小值 > 55，且至少有一期 > 70

拐头定义：
  - 上拐：当期 RSI > 上期（震荡盘整后首次抬升）
  - 下拐：当期 RSI < 上期（震荡后首次回落）

输入：日线 DataFrame，列名 Open/High/Low/Close/Volume（已标准化）
输出：Dict，含 long_term_score（封顶 [-80, +60]）、过滤标签等
"""

from typing import Dict

import numpy as np
import pandas as pd


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """日线重采样到周/月线。rule: 'W-FRI' 或 'ME'"""
    if df.empty:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)
    agg = df.resample(rule).agg({
        "Open": "first", "High": "max", "Low": "min",
        "Close": "last", "Volume": "sum",
    }).dropna(subset=["Open"])
    return agg


def _kdj(df: pd.DataFrame, n: int = 9) -> pd.DataFrame:
    low_n = df["Low"].rolling(n, min_periods=1).min()
    high_n = df["High"].rolling(n, min_periods=1).max()
    rsv = ((df["Close"] - low_n) / (high_n - low_n + 1e-9) * 100).fillna(50)
    k = rsv.ewm(com=2, adjust=False).mean()
    d = k.ewm(com=2, adjust=False).mean()
    j = 3 * k - 2 * d
    return pd.DataFrame({"K": k, "D": d, "J": j}, index=df.index)


def _rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(com=period - 1, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-9)
    return (100 - 100 / (1 + rs)).fillna(50)


def _kdj_dead_cross_recent(k: pd.Series, d: pd.Series, lookback: int = 2) -> bool:
    """最近 lookback 期内是否发生 K 下穿 D（死叉）。"""
    if len(k) < lookback + 1:
        return False
    for i in range(1, lookback + 1):
        if k.iloc[-i - 1] >= d.iloc[-i - 1] and k.iloc[-i] < d.iloc[-i]:
            return True
    return False


def _rsi_low_oscillation_turn_up(rsi: pd.Series, lookback: int = 4) -> bool:
    """
    低位震荡后拐头向上：
      - 过去 lookback 期 RSI 最大值 < 45（整体在低位）
      - 过去 lookback 期内至少有一期 < 30（触及过超卖）
      - 当期 RSI > 上期（开始上拐）
      - 上期 RSI <= 再上期（前一期还在跌或持平，确认拐点）
    """
    if len(rsi) < lookback + 1:
        return False
    prior = rsi.iloc[-lookback - 1:-1]  # 过去 lookback 期（不含当期）
    if prior.max() >= 45:
        return False
    if prior.min() >= 30:
        return False
    if rsi.iloc[-1] <= rsi.iloc[-2]:
        return False
    if rsi.iloc[-2] > rsi.iloc[-3]:  # 上期已经在涨，说明不是刚拐头
        return False
    return True


def _rsi_high_oscillation_turn_down(rsi: pd.Series, lookback: int = 4) -> bool:
    """
    高位震荡后转向下：
      - 过去 lookback 期 RSI 最小值 > 55
      - 过去 lookback 期内至少有一期 > 70
      - 当期 RSI < 上期（开始下拐）
      - 上期 RSI >= 再上期（前一期还在涨或持平，确认拐点）
    """
    if len(rsi) < lookback + 1:
        return False
    prior = rsi.iloc[-lookback - 1:-1]
    if prior.min() <= 55:
        return False
    if prior.max() <= 70:
        return False
    if rsi.iloc[-1] >= rsi.iloc[-2]:
        return False
    if rsi.iloc[-2] < rsi.iloc[-3]:
        return False
    return True


def calc_long_term_score(daily_df: pd.DataFrame) -> Dict:
    """
    计算长线评分（周/月 KDJ + RSI v2）。

    返回: Dict，含 long_term_score、明细字段
    """
    result = {
        "long_term_score":   0,
        "long_term_status":  "无信号",
        "long_term_detail":  "",
        "long_term_filter":  None,   # 过滤标签（死叉触发 / 高位转跌触发）
        "weekly_kdj_k":      None,
        "weekly_kdj_d":      None,
        "weekly_rsi":        None,
        "monthly_kdj_k":     None,
        "monthly_kdj_d":     None,
        "monthly_rsi":       None,
    }

    if daily_df is None or len(daily_df) < 100:
        result["long_term_status"] = "数据不足"
        return result

    needed = {"Open", "High", "Low", "Close", "Volume"}
    if not needed.issubset(set(daily_df.columns)):
        result["long_term_status"] = "列缺失"
        return result

    score = 0
    tags = []
    filters = []

    # ── 周线 ──────────────────────────────────────────
    weekly = _resample(daily_df, "W-FRI")
    if len(weekly) >= 15:
        w_kdj = _kdj(weekly, n=9)
        w_rsi = _rsi(weekly, period=14)

        result["weekly_kdj_k"] = round(float(w_kdj["K"].iloc[-1]), 2)
        result["weekly_kdj_d"] = round(float(w_kdj["D"].iloc[-1]), 2)
        result["weekly_rsi"]   = round(float(w_rsi.iloc[-1]), 2)

        # 周 KDJ 死叉（最近 2 期）→ 过滤器扣分
        if _kdj_dead_cross_recent(w_kdj["K"], w_kdj["D"], lookback=2):
            score -= 15
            tags.append("周KDJ死叉-15")
            filters.append("周KDJ死叉")

        # 周 RSI 低位震荡后拐头向上 → 加分
        if _rsi_low_oscillation_turn_up(w_rsi, lookback=4):
            score += 20
            tags.append("周RSI低位拐头+20")

        # 周 RSI 高位震荡后转向下 → 扣分
        if _rsi_high_oscillation_turn_down(w_rsi, lookback=4):
            score -= 15
            tags.append("周RSI高位转跌-15")
            filters.append("周RSI高位转跌")

    # ── 月线 ──────────────────────────────────────────
    monthly = _resample(daily_df, "ME")
    if len(monthly) < 6:
        try:
            monthly = _resample(daily_df, "M")
        except Exception:
            pass

    if len(monthly) >= 10:
        m_kdj = _kdj(monthly, n=9)
        m_rsi = _rsi(monthly, period=14)

        result["monthly_kdj_k"] = round(float(m_kdj["K"].iloc[-1]), 2)
        result["monthly_kdj_d"] = round(float(m_kdj["D"].iloc[-1]), 2)
        result["monthly_rsi"]   = round(float(m_rsi.iloc[-1]), 2)

        # 月 KDJ 死叉（最近 1 期）→ 强过滤器
        if _kdj_dead_cross_recent(m_kdj["K"], m_kdj["D"], lookback=1):
            score -= 30
            tags.append("月KDJ死叉-30")
            filters.append("月KDJ死叉")

        # 月 RSI 低位震荡后拐头向上
        if _rsi_low_oscillation_turn_up(m_rsi, lookback=3):
            score += 30
            tags.append("月RSI低位拐头+30")

        # 月 RSI 高位震荡后转向下
        if _rsi_high_oscillation_turn_down(m_rsi, lookback=3):
            score -= 25
            tags.append("月RSI高位转跌-25")
            filters.append("月RSI高位转跌")

    # ── 封顶 ──────────────────────────────────────────
    score = int(max(-80, min(60, score)))

    result["long_term_score"]  = score
    result["long_term_detail"] = " | ".join(tags) if tags else "无信号"
    result["long_term_filter"] = " / ".join(filters) if filters else None

    if score >= 30:
        result["long_term_status"] = "长线看多"
    elif score >= 15:
        result["long_term_status"] = "长线偏多"
    elif score <= -30:
        result["long_term_status"] = "长线强空"
    elif score <= -15:
        result["long_term_status"] = "长线偏空"
    else:
        result["long_term_status"] = "中性"

    return result
