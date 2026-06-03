#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M4: 1h MA5 上拐持续上涨形态 — 实时推理模块

提供 UptrendPredictor 类，对单只股票的 1h 数据计算 uptrend 概率。
与 LBCPredictor 接口风格保持一致。

使用方式：
  predictor = UptrendPredictor.load_default()
  prob = predictor.predict_from_df(df_1h)  # 返回 None or float[0,1]
  # df_1h 需包含 trade_time, open, high, low, close, vol 列
"""
import os
import threading
import joblib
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


def _compute_features_at_last_bar(df_1h: pd.DataFrame) -> Optional[dict]:
    """对一只股票的 1h 数据计算最后一根 bar 的特征。返回 None 表示不可推理。"""
    if df_1h is None or len(df_1h) < 65:
        return None
    df = df_1h.copy().sort_values('trade_time').reset_index(drop=True)

    c = df['close']; h = df['high']; l = df['low']; v = df['vol']

    # MA
    ma5 = c.rolling(5).mean()
    ma10 = c.rolling(10).mean()
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60).mean()

    # 必须当前 bar 是 MA5 上拐（即 ma5[t] > ma5[t-1] 且 ma5[t-1] <= ma5[t-2]）
    if len(ma5) < 3 or pd.isna(ma5.iloc[-1]) or pd.isna(ma5.iloc[-3]):
        return None
    if not (ma5.iloc[-1] > ma5.iloc[-2] and ma5.iloc[-2] <= ma5.iloc[-3]):
        return None  # 不是 MA5 上拐 bar，不触发推理

    feat = {}
    feat['ma5_slope_5'] = (ma5.iloc[-1] - ma5.iloc[-6]) / ma5.iloc[-6] * 100 if ma5.iloc[-6] else np.nan
    feat['ma20_slope_10'] = (ma20.iloc[-1] - ma20.iloc[-11]) / ma20.iloc[-11] * 100 if not pd.isna(ma20.iloc[-11]) and ma20.iloc[-11] else np.nan
    feat['dist_ma20'] = (c.iloc[-1] - ma20.iloc[-1]) / ma20.iloc[-1] * 100 if not pd.isna(ma20.iloc[-1]) and ma20.iloc[-1] else np.nan
    feat['dist_ma60'] = (c.iloc[-1] - ma60.iloc[-1]) / ma60.iloc[-1] * 100 if not pd.isna(ma60.iloc[-1]) and ma60.iloc[-1] else np.nan

    for n in (1, 3, 5, 10, 20):
        if len(c) > n:
            feat[f'ret_{n}b'] = (c.iloc[-1] - c.iloc[-n-1]) / c.iloc[-n-1] * 100 if c.iloc[-n-1] else np.nan
        else:
            feat[f'ret_{n}b'] = np.nan

    for n in (10, 20):
        if len(c) >= n:
            window = c.iloc[-n:]
            hi, lo = window.max(), window.min()
            feat[f'pos_{n}b'] = (c.iloc[-1] - lo) / (hi - lo + 1e-9)
        else:
            feat[f'pos_{n}b'] = np.nan

    # RSI(14)
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean().iloc[-1]
    loss = -delta.where(delta < 0, 0).rolling(14).mean().iloc[-1]
    rs = gain / (loss + 1e-9) if loss else 100.0
    feat['rsi14'] = 100 - 100 / (1 + rs)

    # ATR(14)
    prev_c = c.shift()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean().iloc[-1]
    feat['atr_pct'] = atr14 / c.iloc[-1] * 100 if c.iloc[-1] else np.nan

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    feat['macd_dif'] = dif.iloc[-1]
    feat['macd_dea'] = dea.iloc[-1]
    feat['macd_hist'] = (dif.iloc[-1] - dea.iloc[-1]) * 2

    # KDJ
    low9 = l.rolling(9).min()
    high9 = h.rolling(9).max()
    rsv = (c - low9) / (high9 - low9 + 1e-9) * 100
    k = rsv.ewm(alpha=1/3, adjust=False).mean()
    d = k.ewm(alpha=1/3, adjust=False).mean()
    feat['kdj_k'] = k.iloc[-1]
    feat['kdj_d'] = d.iloc[-1]
    feat['kdj_j'] = 3 * k.iloc[-1] - 2 * d.iloc[-1]

    # 量能
    vol_ma20 = v.rolling(20).mean().iloc[-1]
    vol_ma5 = v.rolling(5).mean().iloc[-1]
    feat['vol_ratio_5'] = v.iloc[-1] / (vol_ma5 + 1e-9)
    feat['vol_ratio_20'] = v.iloc[-1] / (vol_ma20 + 1e-9)
    vol_std20 = v.rolling(20).std().iloc[-1]
    feat['vol_z20'] = (v.iloc[-1] - vol_ma20) / (vol_std20 + 1e-9)

    # NaN/inf 检查
    for k in FEATURE_COLS:
        if k not in feat or pd.isna(feat[k]) or np.isinf(feat[k]):
            return None
    return feat


class UptrendPredictor:
    """LightGBM 1h MA5 上拐持续上涨 模型推理"""

    _cache = {}
    _lock = threading.Lock()

    def __init__(self, model, feature_cols):
        self.model = model
        self.feature_cols = feature_cols

    @classmethod
    def load_default(cls, path: Optional[str] = None) -> "UptrendPredictor":
        if path is None:
            path = Path(__file__).parent / "output" / "uptrend_model_M2.pkl"
        key = str(Path(path).resolve())
        with cls._lock:
            if key not in cls._cache:
                bundle = joblib.load(key)
                cls._cache[key] = cls(bundle['model'], bundle.get('feature_cols', FEATURE_COLS))
            return cls._cache[key]

    def predict_from_df(self, df_1h: pd.DataFrame) -> Optional[float]:
        """
        df_1h: 该股票的 1h K线（必须含 trade_time/close/open/high/low/vol，按时序）
        返回 None 表示无法推理（数据不足或非 MA5 上拐 bar）。
        返回 float in [0,1] 为正样本（持续上涨）概率。
        """
        feat = _compute_features_at_last_bar(df_1h)
        if feat is None:
            return None
        X = pd.DataFrame([[feat[c] for c in self.feature_cols]], columns=self.feature_cols)
        p = self.model.predict_proba(X)[0, 1]
        return float(p)
