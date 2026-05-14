#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
量价信号 + K线形态 特征（向量化，输出整段时序）

迁移/改造自 stockagent-analysis/src/stockagent_analysis/data_backend.py:
  _detect_volume_price_signals  → 5 个连续/二值特征
  _detect_advanced_kline_patterns → 4 个汇总特征（bull/bear confidence + count）
"""
import numpy as np
import pandas as pd


# ════════════════════════════════════════════════════════════════════
#  Volume-Price 5 个特征（每天一个值）
# ════════════════════════════════════════════════════════════════════

def compute_volume_price_features(close, high, low, volume):
    """返回 dict of np.array，长度 = len(close)"""
    n = len(close)
    c = np.asarray(close, float); h = np.asarray(high, float)
    lo = np.asarray(low, float);  v = np.asarray(volume, float)

    vol5 = pd.Series(v).rolling(5).mean().values
    vol20 = pd.Series(v).rolling(20).mean().values
    vr5_20 = vol5 / np.where(vol20 > 0, vol20, np.nan)
    last_vr = v / np.where(vol20 > 0, vol20, np.nan)

    # 20 日高点
    high20 = pd.Series(h).rolling(20).max().shift(1).values  # 前 20 日最高，排除今日
    # 放量突破
    volume_breakout = (c > high20) & (last_vr > 1.5)

    # 缩量回踩：近3日价格回调 + 逐日缩量 + vr<0.8
    c_lag3 = pd.Series(c).shift(3).values
    price_down = c < c_lag3
    # 逐日缩量 3 日
    vol_dec_3d = (v < pd.Series(v).shift(1).values) & \
                 (pd.Series(v).shift(1).values < pd.Series(v).shift(2).values) & \
                 (pd.Series(v).shift(2).values < pd.Series(v).shift(3).values)
    shrink_pullback = price_down & vol_dec_3d & (vr5_20 < 0.8)

    # 底部放量异动：60 日低位区间 + 量比 >2
    low60 = pd.Series(c).rolling(60).min().values
    high60 = pd.Series(c).rolling(60).max().values
    near_bottom = (c - low60) / np.where(high60 - low60 > 0, high60 - low60, np.nan) < 0.25
    volume_anomaly = near_bottom & (last_vr > 2.0)

    # 天量滞涨：量创 20 日新高 + 价格停滞 + 近顶
    vol20_max = pd.Series(v).rolling(20).max().values
    is_max_vol = v >= vol20_max * 0.95
    c_lag1 = pd.Series(c).shift(1).values
    weak_price = (np.abs(c / np.where(c_lag1 > 0, c_lag1, np.nan) - 1) < 0.01) | (c < c_lag1)
    near_top = (c - low60) / np.where(high60 - low60 > 0, high60 - low60, np.nan) > 0.8
    climax_volume = is_max_vol & weak_price & near_top

    # OBV 斜率 20 日
    pct = np.concatenate([[0.0], np.diff(c)])
    obv = np.cumsum(np.where(pct > 0, v, np.where(pct < 0, -v, 0)))
    obv_s = pd.Series(obv.astype(float))
    # 20 日斜率相对 OBV 幅度
    obv_slope = np.full(n, np.nan)
    for i in range(19, n):
        y = obv[i-19:i+1]; x = np.arange(20); x_c = x - x.mean()
        den = (x_c**2).sum()
        y_c = y - y.mean()
        slope = (x_c * y_c).sum() / den
        scale = np.abs(y).mean() + 1e-6
        obv_slope[i] = slope / scale

    return {
        "vp_volume_breakout": volume_breakout.astype(np.float32),
        "vp_shrink_pullback": shrink_pullback.astype(np.float32),
        "vp_volume_anomaly":  volume_anomaly.astype(np.float32),
        "vp_climax_volume":   climax_volume.astype(np.float32),
        "vp_obv_divergence":  obv_slope.astype(np.float32),
    }


# ════════════════════════════════════════════════════════════════════
#  Kline 形态 4 个汇总特征（向量化版，只覆盖单根/两根典型）
# ════════════════════════════════════════════════════════════════════

def compute_kline_pattern_features(open_, high, low, close):
    """
    看涨/看跌 K 线形态的汇总：
      bull_conf: 当日 bullish 形态的最大 confidence (没有 → 0)
      bear_conf: 当日 bearish 形态的最大 confidence
      n_bull:    当日 bullish 形态个数
      n_bear:    当日 bearish 形态个数

    覆盖形态：
      单根: 锤子/上吊/射击之星/倒锤头/大阳/大阴/十字
      两根: 看涨/看跌吞噬/孕线/穿刺/乌云盖顶/反击线
    """
    n = len(close)
    o = np.asarray(open_, float); h = np.asarray(high, float)
    lo = np.asarray(low, float); c = np.asarray(close, float)
    body = c - o; abs_body = np.abs(body); rng = np.maximum(h - lo, 1e-8)
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - lo

    # 近 5 日趋势斜率
    c_s = pd.Series(c)
    slope5 = np.full(n, np.nan)
    for i in range(4, n):
        y = c[i-4:i+1]; x = np.arange(5, dtype=float)
        slope5[i] = np.polyfit(x, y, 1)[0]
    uptrend = slope5 > 0
    downtrend = slope5 < 0

    bull_confs = []
    bear_confs = []

    def _add_bull(mask, conf):
        arr = np.where(mask, conf, 0.0)
        bull_confs.append(arr)

    def _add_bear(mask, conf):
        arr = np.where(mask, conf, 0.0)
        bear_confs.append(arr)

    ab_eps = np.maximum(abs_body, rng * 0.04)

    # 锤子线 / 倒锤头 (下跌末端)
    hammer = (lower_wick >= 2 * ab_eps) & (upper_wick < rng * 0.15) & downtrend
    _add_bull(hammer, 74)
    inv_hammer = (upper_wick >= 2 * ab_eps) & (lower_wick < rng * 0.15) & downtrend
    _add_bull(inv_hammer, 61)

    # 上吊线 / 射击之星 (上涨末端)
    hanged = (lower_wick >= 2 * ab_eps) & (upper_wick < rng * 0.15) & uptrend
    _add_bear(hanged, 66)
    shooting = (upper_wick >= 2 * ab_eps) & (lower_wick < rng * 0.15) & uptrend
    _add_bear(shooting, 74)

    # 大阳 / 大阴
    big_bull = body > rng * 0.6
    big_bear = body < -rng * 0.6
    _add_bull(big_bull, 67)
    _add_bear(big_bear, 67)

    # 十字星（neutral，不计入 bull/bear）

    # 两根 K 线
    o1 = pd.Series(o).shift(1).values; c1 = pd.Series(c).shift(1).values
    h1 = pd.Series(h).shift(1).values; l1 = pd.Series(lo).shift(1).values
    body1 = c1 - o1; rng1 = np.maximum(h1 - l1, 1e-8); ab1 = np.abs(body1)

    # 看涨吞噬：前阴后阳，阳实体完全包住
    bull_engulf = (body1 < -rng1 * 0.25) & (body > 0) & (o <= c1) & (c >= o1)
    _add_bull(bull_engulf, 79)
    # 看跌吞噬
    bear_engulf = (body1 > rng1 * 0.25) & (body < 0) & (o >= c1) & (c <= o1)
    _add_bear(bear_engulf, 79)

    # 看涨孕线
    bull_harami = (body1 < -rng1 * 0.35) & (body > 0) & (o > c1) & (c < o1) & (abs_body < ab1 * 0.55)
    _add_bull(bull_harami, 63)
    # 看跌孕线
    bear_harami = (body1 > rng1 * 0.35) & (body < 0) & (o < c1) & (c > o1) & (abs_body < ab1 * 0.55)
    _add_bear(bear_harami, 63)

    # 穿刺 / 乌云盖顶
    piercing = (body1 < -rng1 * 0.3) & (body > 0) & (o < l1) & (c > (o1 + c1) / 2)
    _add_bull(piercing, 73)
    dark_cloud = (body1 > rng1 * 0.3) & (body < 0) & (o > h1) & (c < (o1 + c1) / 2)
    _add_bear(dark_cloud, 73)

    # 汇总
    bull_stack = np.stack(bull_confs, axis=0)  # (n_patterns, T)
    bear_stack = np.stack(bear_confs, axis=0)
    bull_conf = bull_stack.max(axis=0)
    bear_conf = bear_stack.max(axis=0)
    n_bull = (bull_stack > 0).sum(axis=0).astype(np.float32)
    n_bear = (bear_stack > 0).sum(axis=0).astype(np.float32)

    return {
        "kl_bull_conf": bull_conf.astype(np.float32) / 100.0,  # 归一到 0~1
        "kl_bear_conf": bear_conf.astype(np.float32) / 100.0,
        "kl_n_bull": n_bull,
        "kl_n_bear": n_bear,
    }


# ════════════════════════════════════════════════════════════════════
#  Channel Reversal 阶段特征（依赖 channel_reversal.py）
# ════════════════════════════════════════════════════════════════════

PHASE_CODE_MAP = {"1": 0, "2": 1, "3A": 2, "3B": 3, "4A": 4, "4B": 5, "0U": 6, "0D": 7, None: -1}


def compute_channel_features(open_, high, low, close, volume):
    """返回 dict: cr_phase_code, cr_phase_days, cr_score, cr_ch_pos"""
    from channel_reversal import compute_channel, detect_phases

    n = len(close)
    df = pd.DataFrame({
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    })
    df = compute_channel(df)
    df = detect_phases(df)

    phase_code = np.array([PHASE_CODE_MAP.get(p, -1) for p in df["phase"].values], dtype=np.float32)
    phase_days = df["phase_days"].values.astype(np.float32)
    cr_score = df["cr_score"].values.astype(np.float32) / 100.0  # 归一

    # ch_pos: -1~+1, 中轨=0
    up = df["ch_upper"].values; mid = df["ch_middle"].values; low_ = df["ch_lower"].values
    ch_width_up = np.maximum(up - mid, 1e-9)
    ch_width_dn = np.maximum(mid - low_, 1e-9)
    cl = df["close"].values
    ch_pos = np.where(cl >= mid,
                      np.clip((cl - mid) / ch_width_up, 0, 1),
                      -np.clip((mid - cl) / ch_width_dn, 0, 1))

    return {
        "cr_phase_code": phase_code,    # -1 (unknown) ~ 7
        "cr_phase_days": phase_days,
        "cr_score": cr_score,
        "cr_ch_pos": ch_pos.astype(np.float32),
    }


def compute_all_extra_features(open_, high, low, close, volume):
    """一次性算出全部 13 个增量特征的时序"""
    out = {}
    out.update(compute_volume_price_features(close, high, low, volume))
    out.update(compute_kline_pattern_features(open_, high, low, close))
    try:
        out.update(compute_channel_features(open_, high, low, close, volume))
    except Exception as e:
        n = len(close)
        out["cr_phase_code"] = np.full(n, -1, dtype=np.float32)
        out["cr_phase_days"] = np.zeros(n, dtype=np.float32)
        out["cr_score"] = np.full(n, 0.5, dtype=np.float32)
        out["cr_ch_pos"] = np.zeros(n, dtype=np.float32)
    return out


EXTRA_FEATURE_NAMES = [
    # volume-price
    "vp_volume_breakout","vp_shrink_pullback","vp_volume_anomaly",
    "vp_climax_volume","vp_obv_divergence",
    # kline pattern
    "kl_bull_conf","kl_bear_conf","kl_n_bull","kl_n_bear",
    # channel reversal
    "cr_phase_code","cr_phase_days","cr_score","cr_ch_pos",
]


if __name__ == "__main__":
    # smoke test
    np.random.seed(7)
    n = 300
    close = 100 + np.cumsum(np.random.randn(n))
    high = close + np.abs(np.random.randn(n)) * 0.5
    low = close - np.abs(np.random.randn(n)) * 0.5
    open_ = close + np.random.randn(n) * 0.2
    vol = 1000 + np.abs(np.random.randn(n)) * 200
    feat = compute_all_extra_features(open_, high, low, close, vol)
    for k, v in feat.items():
        print(f"{k}: shape={v.shape} last={v[-1]:.3f} nan_ratio={np.isnan(v).mean():.3f}")
