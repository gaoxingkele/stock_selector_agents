#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LBC 单票推理 — 供 data_engine 的 L1 形态轮调用

用法:
    from lbc_signal import LBCPredictor
    predictor = LBCPredictor.load_default()
    prob = predictor.predict_from_df(std_df)   # 返回 float or None

std_df: DataFrame 含列 open/high/low/close/volume（升序），
        长度 ≥ 16 + 120（需要 120 日 MA 和 15 日历史窗）
"""
import pickle
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from build_feature_matrix import (BASE_FEATURE_NAMES,
                                  compute_feature_timeseries)

BASE_DIR = Path(__file__).parent
WIN_LEFT = 15
WIN_RIGHT = 0
T = WIN_LEFT + WIN_RIGHT + 1


class LBCPredictor:
    _singleton = None
    _lock = threading.Lock()

    def __init__(self, model_path: str):
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)
        self.model = bundle["lgb"]
        self.feature_names = bundle["feature_names"]
        if list(self.feature_names) != list(BASE_FEATURE_NAMES):
            # 不致命，但警告
            print(f"[LBC warn] feature_names 与 BASE_FEATURE_NAMES 不完全一致，"
                  f"按 model.feature_names 为准: {self.feature_names[:5]}...")

    @classmethod
    def load_default(cls, model_path: Optional[str] = None):
        """懒加载单例"""
        with cls._lock:
            if cls._singleton is None:
                mp = model_path or str(BASE_DIR / "output" / "bottom_baseline_model_B.pkl")
                cls._singleton = cls(mp)
            return cls._singleton

    def predict_from_df(self, std_df: pd.DataFrame) -> Optional[float]:
        """给定 OHLCV DataFrame（升序），返回最后一日的 LBC 概率分"""
        if std_df is None or len(std_df) < 120 + T:
            return None

        cmap = {"Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume",
                "open":"open","high":"high","low":"low","close":"close","volume":"volume",
                "开盘":"open","最高":"high","最低":"low","收盘":"close","成交量":"volume"}
        cols = {}
        for c in std_df.columns:
            if c in cmap:
                cols[cmap[c]] = std_df[c].astype(float).values
        if not {"open","high","low","close","volume"}.issubset(cols.keys()):
            return None

        try:
            feat_df = compute_feature_timeseries(
                cols["open"], cols["high"], cols["low"],
                cols["close"], cols["volume"], extended=False)
        except Exception:
            return None

        if len(feat_df) < T:
            return None

        # 取最后 T 根
        window = feat_df.iloc[-T:].values.astype(np.float32)
        if window.shape[0] != T:
            return None
        x_flat = window.flatten()
        x_flat = np.where(np.isnan(x_flat), 0.0, x_flat)
        prob = float(self.model.predict(x_flat.reshape(1, -1))[0])
        return prob


if __name__ == "__main__":
    # smoke test
    import sys
    pred = LBCPredictor.load_default()
    print(f"[LBC] 模型加载 OK, {len(pred.feature_names)} 特征")

    # 造个随机数据测试
    n = 200
    np.random.seed(7)
    close = 100 + np.cumsum(np.random.randn(n))
    df = pd.DataFrame({
        "open": close + np.random.randn(n) * 0.2,
        "high": close + np.abs(np.random.randn(n)) * 0.5,
        "low":  close - np.abs(np.random.randn(n)) * 0.5,
        "close": close,
        "volume": 1000 + np.abs(np.random.randn(n)) * 200,
    })
    p = pred.predict_from_df(df)
    print(f"[LBC] 随机数据 p = {p}")
