#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3: 1h 突破型 持续上涨 — 实时推理模块

突破识别：
  close[t] > max(close[t-20:t])     # close 突破近 20 bar 高点
  AND vol[t] > mean(vol[t-5:t]) × 1.5  # 量能放大

仅当最后 bar 是 breakout bar 时才推理；否则返回 None。
"""
import joblib
import threading
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


FEATURE_COLS = [
    'ma5_slope_5', 'ma20_slope_10',
    'dist_ma20', 'dist_ma60',
    'ret_1b', 'ret_3b', 'ret_5b', 'ret_10b', 'ret_20b',
    'pos_10b', 'pos_20b',
    'rsi14', 'atr_pct',
    'macd_dif', 'macd_dea', 'macd_hist',
    'kdj_k', 'kdj_d', 'kdj_j',
    'vol_ratio_5', 'vol_ratio_20', 'vol_z20',
]

BREAKOUT_LOOKBACK = 20
VOL_LOOKBACK = 5
VOL_RATIO = 1.5


def _is_breakout_at_last(df: pd.DataFrame) -> bool:
    """判定最后 bar 是否突破 bar。"""
    if len(df) < BREAKOUT_LOOKBACK + 2:
        return False
    c_now = df.iloc[-1]['close']
    v_now = df.iloc[-1]['vol']
    # 前 20 bar 的 close 最大（不含当前）
    prev_max = df.iloc[-BREAKOUT_LOOKBACK-1:-1]['close'].max()
    prev_vol_avg = df.iloc[-VOL_LOOKBACK-1:-1]['vol'].mean()
    if pd.isna(prev_max) or pd.isna(prev_vol_avg) or prev_vol_avg <= 0:
        return False
    return (c_now > prev_max) and (v_now > prev_vol_avg * VOL_RATIO)


def _compute_features_at_last_bar(df_1h: pd.DataFrame) -> Optional[dict]:
    """对一只股票的 1h 数据计算最后一根 bar 的特征。
    要求最后 bar 是 breakout bar，否则返回 None。"""
    if df_1h is None or len(df_1h) < 65:
        return None
    df = df_1h.copy().sort_values('trade_time').reset_index(drop=True)

    if not _is_breakout_at_last(df):
        return None

    c = df['close']; h = df['high']; l = df['low']; v = df['vol']

    ma5 = c.rolling(5).mean()
    ma10 = c.rolling(10).mean()
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60).mean()

    feat = {}
    feat['ma5_slope_5'] = (ma5.iloc[-1] - ma5.iloc[-6]) / ma5.iloc[-6] * 100 if not pd.isna(ma5.iloc[-6]) and ma5.iloc[-6] else np.nan
    feat['ma20_slope_10'] = (ma20.iloc[-1] - ma20.iloc[-11]) / ma20.iloc[-11] * 100 if not pd.isna(ma20.iloc[-11]) and ma20.iloc[-11] else np.nan
    feat['dist_ma20'] = (c.iloc[-1] - ma20.iloc[-1]) / ma20.iloc[-1] * 100 if not pd.isna(ma20.iloc[-1]) and ma20.iloc[-1] else np.nan
    feat['dist_ma60'] = (c.iloc[-1] - ma60.iloc[-1]) / ma60.iloc[-1] * 100 if not pd.isna(ma60.iloc[-1]) and ma60.iloc[-1] else np.nan

    for n in (1, 3, 5, 10, 20):
        if len(c) > n and c.iloc[-n-1]:
            feat[f'ret_{n}b'] = (c.iloc[-1] - c.iloc[-n-1]) / c.iloc[-n-1] * 100
        else:
            feat[f'ret_{n}b'] = np.nan

    for n in (10, 20):
        if len(c) >= n:
            window = c.iloc[-n:]
            hi, lo = window.max(), window.min()
            feat[f'pos_{n}b'] = (c.iloc[-1] - lo) / (hi - lo + 1e-9)
        else:
            feat[f'pos_{n}b'] = np.nan

    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean().iloc[-1]
    loss = -delta.where(delta < 0, 0).rolling(14).mean().iloc[-1]
    rs = gain / (loss + 1e-9) if loss else 100.0
    feat['rsi14'] = 100 - 100 / (1 + rs)

    prev_c = c.shift()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean().iloc[-1]
    feat['atr_pct'] = atr14 / c.iloc[-1] * 100 if c.iloc[-1] else np.nan

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    feat['macd_dif'] = dif.iloc[-1]
    feat['macd_dea'] = dea.iloc[-1]
    feat['macd_hist'] = (dif.iloc[-1] - dea.iloc[-1]) * 2

    low9 = l.rolling(9).min()
    high9 = h.rolling(9).max()
    rsv = (c - low9) / (high9 - low9 + 1e-9) * 100
    k = rsv.ewm(alpha=1/3, adjust=False).mean()
    d = k.ewm(alpha=1/3, adjust=False).mean()
    feat['kdj_k'] = k.iloc[-1]
    feat['kdj_d'] = d.iloc[-1]
    feat['kdj_j'] = 3 * k.iloc[-1] - 2 * d.iloc[-1]

    vol_ma20 = v.rolling(20).mean().iloc[-1]
    vol_ma5 = v.rolling(5).mean().iloc[-1]
    feat['vol_ratio_5'] = v.iloc[-1] / (vol_ma5 + 1e-9)
    feat['vol_ratio_20'] = v.iloc[-1] / (vol_ma20 + 1e-9)
    vol_std20 = v.rolling(20).std().iloc[-1]
    feat['vol_z20'] = (v.iloc[-1] - vol_ma20) / (vol_std20 + 1e-9)

    for k_ in FEATURE_COLS:
        if k_ not in feat or pd.isna(feat[k_]) or np.isinf(feat[k_]):
            return None
    return feat


class BreakoutPredictor:
    _cache = {}
    _lock = threading.Lock()

    def __init__(self, model, feature_cols):
        self.model = model
        self.feature_cols = feature_cols

    @classmethod
    def load_default(cls, path: Optional[str] = None) -> "BreakoutPredictor":
        if path is None:
            path = Path(__file__).parent / "output" / "breakout_model_M2.pkl"
        key = str(Path(path).resolve())
        with cls._lock:
            if key not in cls._cache:
                bundle = joblib.load(key)
                cls._cache[key] = cls(bundle['model'], bundle.get('feature_cols', FEATURE_COLS))
            return cls._cache[key]

    def predict_from_df(self, df_1h: pd.DataFrame) -> Optional[float]:
        feat = _compute_features_at_last_bar(df_1h)
        if feat is None:
            return None
        X = pd.DataFrame([[feat[c] for c in self.feature_cols]], columns=self.feature_cols)
        p = self.model.predict_proba(X)[0, 1]
        return float(p)
