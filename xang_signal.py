#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
徐昂古底部启动信号（修订版）

原通达信公式：
    SWMA := EMA(WMA(C,100),60)
    MMM  := EMA(WMA(C,5),3)
    WASLOW := REF(L,18) = LLV(L,40)
    BWL := BARSLAST(WASLOW) + 18
    BH  := REF(HIGH,BWL);  BL := REF(LOW,BWL)
    BL7 := LLVBARS(LOW, 7)
    HIT := MIN(REF(HIGH,BL7),BH) >= MAX(REF(LOW,BL7),BL)
           AND REF(LOW,BL7) <= BL + (BH-BL)/2        ← 恢复下半段
    MMM_UP  := MMM>REF(MMM,1) AND REF(MMM,1)<=REF(MMM,2)
    SWMA_OK := LLVBARS(SWMA,200) >= 70
    VOL_OK  := V / MA(V,20) >= xg_vol_ratio          ← 新增量能
    BWL_OK  := BWL <= xg_bwl_max                     ← 新增锚点时效
    XG := HIT AND MMM_UP AND SWMA_OK AND VOL_OK AND BWL_OK

对外接口：
    compute_xg(close, high, low, vol, vol_ratio=1.2, bwl_max=120)
        → dict(xg, hit, mmm_up, swma_ok, vol_ok, bwl_ok, bwl, bh, bl)
"""
from typing import Dict, Optional

import numpy as np
import pandas as pd


def _wma(arr: np.ndarray, n: int) -> np.ndarray:
    """线性加权移动平均：权重 1..n，末尾权重最大"""
    weights = np.arange(1, n + 1, dtype=float)
    wsum = weights.sum()
    out = np.full_like(arr, np.nan, dtype=float)
    for i in range(n - 1, len(arr)):
        out[i] = np.dot(arr[i - n + 1 : i + 1], weights) / wsum
    return out


def _ema(arr: np.ndarray, n: int) -> np.ndarray:
    """指数移动平均（通达信口径：alpha = 2/(n+1)，首值用 SMA 填充）"""
    out = np.full_like(arr, np.nan, dtype=float)
    if len(arr) < n:
        return out
    # 找到第一个非 NaN 的位置
    first = int(np.argmax(~np.isnan(arr))) if np.any(~np.isnan(arr)) else len(arr)
    if first >= len(arr):
        return out
    alpha = 2.0 / (n + 1.0)
    # 首值用该位置开始的 SMA-n 或第一个非 NaN 值
    start = first
    # 用迭代 EMA
    out[start] = arr[start]
    for i in range(start + 1, len(arr)):
        v = arr[i]
        if np.isnan(v):
            out[i] = out[i - 1]
        else:
            prev = out[i - 1]
            if np.isnan(prev):
                out[i] = v
            else:
                out[i] = alpha * v + (1 - alpha) * prev
    return out


def _llvbars(arr: np.ndarray, n: int) -> np.ndarray:
    """
    通达信 LLVBARS(X, N)：X 在 N 个周期内最低值距当前周期的 bars 数。
    0 = 当前周期就是最低，N-1 = N 周期前是最低。
    窗口内若存在 NaN 返回 NaN。
    """
    out = np.full(len(arr), np.nan, dtype=float)
    for i in range(n - 1, len(arr)):
        window = arr[i - n + 1 : i + 1]
        if np.any(np.isnan(window)):
            continue
        # bars = 当前周期索引 - 窗口内最低值对应的全局索引
        local_min_idx = int(np.argmin(window))
        out[i] = (n - 1) - local_min_idx
    return out


def compute_xg(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    vol: np.ndarray,
    vol_ratio: float = 1.2,
    bwl_max: int = 120,
) -> Dict:
    """
    计算最新一根 bar 上的 XG 信号。

    close/high/low/vol: 一维 numpy 数组（time order，最后一位是当前）
    返回 dict 含 xg 总结果 + 子条件诊断字段。
    数据不足时所有布尔位为 False、数值位为 NaN。
    """
    empty = {
        "xg": False, "hit": False, "mmm_up": False, "swma_ok": False,
        "vol_ok": False, "bwl_ok": False,
        "bwl": np.nan, "bh": np.nan, "bl": np.nan, "vol_ratio_val": np.nan,
        "swma_llv_bars": np.nan,
    }
    close = np.asarray(close, dtype=float)
    high  = np.asarray(high, dtype=float)
    low   = np.asarray(low, dtype=float)
    vol   = np.asarray(vol, dtype=float)
    n = len(close)

    # 需要 ≥ 200 日支撑 SWMA_OK
    if n < 200:
        return empty

    # ── 均线 ──
    wma100 = _wma(close, 100)
    swma = _ema(wma100, 60)
    wma5 = _wma(close, 5)
    mmm = _ema(wma5, 3)

    # ── WASLOW / BWL / BH / BL ──
    # WASLOW[t] := low[t-18] == min(low[t-57..t-18])  （40 日窗口落在 t-18 处）
    # 即对每个 t，观察 18 日前的 low 是否为 t-57..t-18 共 40 根 K 线的最低
    # BARSLAST(WASLOW) = 距最近一次 WASLOW 为 True 的 bars 数
    # BWL = BARSLAST(WASLOW) + 18
    waslow = np.zeros(n, dtype=bool)
    for t in range(57, n):
        # low[t-18] 与窗口 low[t-57..t-18] 比较（包含两端，长度 40）
        window = low[t - 57 : t - 17]   # [t-57, t-17) → 40 根
        if len(window) != 40:
            continue
        target = low[t - 18]
        if not np.isnan(target) and target == np.min(window):
            waslow[t] = True

    # BARSLAST(WASLOW) at index i = i - last_true_idx（last_true_idx ≤ i）
    bwl = np.full(n, np.nan, dtype=float)
    last_idx = -1
    for i in range(n):
        if waslow[i]:
            last_idx = i
        if last_idx >= 0:
            bwl[i] = (i - last_idx) + 18   # BARSLAST + 18

    # BH, BL = high/low at index (i - bwl[i])
    bh = np.full(n, np.nan, dtype=float)
    bl = np.full(n, np.nan, dtype=float)
    for i in range(n):
        if np.isnan(bwl[i]):
            continue
        j = int(i - bwl[i])
        if 0 <= j < n:
            bh[i] = high[j]
            bl[i] = low[j]

    # ── BL7 = LLVBARS(LOW, 7) ──
    bl7 = _llvbars(low, 7)

    # 取最新 bar 的数值
    i = n - 1
    bwl_i = bwl[i]
    bh_i = bh[i]
    bl_i = bl[i]
    bl7_i = bl7[i]

    if np.isnan(bwl_i) or np.isnan(bh_i) or np.isnan(bl_i) or np.isnan(bl7_i):
        return empty

    k = int(i - bl7_i)   # 近 7 日最低那根的全局索引
    if k < 0 or k >= n:
        return empty

    hit_overlap = min(high[k], bh_i) >= max(low[k], bl_i)
    # 恢复的下半段：REF(LOW,BL7) <= BL + (BH-BL)/2
    hit_lower_half = low[k] <= bl_i + (bh_i - bl_i) / 2.0
    hit = bool(hit_overlap and hit_lower_half)

    # ── MMM_UP ──
    if n >= 3 and not np.isnan(mmm[i]) and not np.isnan(mmm[i-1]) and not np.isnan(mmm[i-2]):
        mmm_up = bool((mmm[i] > mmm[i-1]) and (mmm[i-1] <= mmm[i-2]))
    else:
        mmm_up = False

    # ── SWMA_OK: LLVBARS(SWMA, 200) >= 70 ──
    swma_llv = _llvbars(swma, 200)
    swma_llv_i = swma_llv[i] if not np.isnan(swma_llv[i]) else np.nan
    swma_ok = bool(not np.isnan(swma_llv_i) and swma_llv_i >= 70)

    # ── VOL_OK: V / MA(V,20) >= vol_ratio ──
    if n >= 20:
        vma20 = float(np.mean(vol[i - 19 : i + 1]))
        vol_ratio_val = vol[i] / max(vma20, 1e-9)
        vol_ok = bool(vol_ratio_val >= vol_ratio)
    else:
        vol_ratio_val = np.nan
        vol_ok = False

    # ── BWL_OK: BWL <= bwl_max ──
    bwl_ok = bool(bwl_i <= bwl_max)

    xg = bool(hit and mmm_up and swma_ok and vol_ok and bwl_ok)

    return {
        "xg": xg,
        "hit": hit,
        "mmm_up": mmm_up,
        "swma_ok": swma_ok,
        "vol_ok": vol_ok,
        "bwl_ok": bwl_ok,
        "bwl": float(bwl_i),
        "bh": float(bh_i),
        "bl": float(bl_i),
        "vol_ratio_val": float(vol_ratio_val) if not np.isnan(vol_ratio_val) else np.nan,
        "swma_llv_bars": float(swma_llv_i) if not np.isnan(swma_llv_i) else np.nan,
    }


def compute_xg_series(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    vol: np.ndarray,
    vol_ratio: float = 1.2,
    bwl_max: int = 120,
) -> Dict[str, np.ndarray]:
    """
    一次性计算 XG 信号在整段时序上每个位置的值。

    返回 dict[str, np.ndarray]，长度 = len(close)。
    含: xg, hit, mmm_up, swma_ok, vol_ok, bwl_ok, bwl, bh, bl,
        vol_ratio_val, swma_llv_bars
    位置 < 200 的部分均为 False/NaN。

    比 compute_xg() × N 快 ~30-100x（避免重复均线计算）。
    """
    close = np.asarray(close, dtype=float)
    high  = np.asarray(high, dtype=float)
    low   = np.asarray(low, dtype=float)
    vol   = np.asarray(vol, dtype=float)
    n = len(close)

    out = {
        "xg":      np.zeros(n, dtype=bool),
        "hit":     np.zeros(n, dtype=bool),
        "mmm_up":  np.zeros(n, dtype=bool),
        "swma_ok": np.zeros(n, dtype=bool),
        "vol_ok":  np.zeros(n, dtype=bool),
        "bwl_ok":  np.zeros(n, dtype=bool),
        "bwl":     np.full(n, np.nan, dtype=float),
        "bh":      np.full(n, np.nan, dtype=float),
        "bl":      np.full(n, np.nan, dtype=float),
        "vol_ratio_val": np.full(n, np.nan, dtype=float),
        "swma_llv_bars": np.full(n, np.nan, dtype=float),
    }
    if n < 200:
        return out

    # 均线 (一次算完)
    wma100 = _wma(close, 100)
    swma   = _ema(wma100, 60)
    wma5   = _wma(close, 5)
    mmm    = _ema(wma5, 3)

    # WASLOW + BWL + BH + BL
    waslow = np.zeros(n, dtype=bool)
    for t in range(57, n):
        target = low[t - 18]
        if not np.isnan(target) and target == np.min(low[t - 57 : t - 17]):
            waslow[t] = True

    last_idx = -1
    for i in range(n):
        if waslow[i]:
            last_idx = i
        if last_idx >= 0:
            out["bwl"][i] = (i - last_idx) + 18
            j = int(i - out["bwl"][i])
            if 0 <= j < n:
                out["bh"][i] = high[j]
                out["bl"][i] = low[j]

    # BL7 + LLVBARS(SWMA,200)
    bl7      = _llvbars(low, 7)
    swma_llv = _llvbars(swma, 200)
    out["swma_llv_bars"] = swma_llv

    # MA(V,20) — 滚动
    if n >= 20:
        v_cum = np.cumsum(vol, dtype=float)
        ma20v = np.full(n, np.nan, dtype=float)
        ma20v[19:] = (v_cum[19:] - np.concatenate([[0], v_cum[:-20]])) / 20.0
        with np.errstate(divide="ignore", invalid="ignore"):
            out["vol_ratio_val"] = np.where(ma20v > 0, vol / ma20v, np.nan)

    # 逐位置评估 — 内部均是 O(1) 查找
    for i in range(200, n):
        bwl_i = out["bwl"][i]
        bh_i  = out["bh"][i]
        bl_i  = out["bl"][i]
        bl7_i = bl7[i]
        if np.isnan(bwl_i) or np.isnan(bh_i) or np.isnan(bl_i) or np.isnan(bl7_i):
            continue
        k = int(i - bl7_i)
        if k < 0 or k >= n:
            continue
        hit_overlap = min(high[k], bh_i) >= max(low[k], bl_i)
        hit_lower_half = low[k] <= bl_i + (bh_i - bl_i) / 2.0
        out["hit"][i] = bool(hit_overlap and hit_lower_half)

        if i >= 2 and not np.isnan(mmm[i]) and not np.isnan(mmm[i-1]) and not np.isnan(mmm[i-2]):
            out["mmm_up"][i] = (mmm[i] > mmm[i-1]) and (mmm[i-1] <= mmm[i-2])

        if not np.isnan(swma_llv[i]) and swma_llv[i] >= 70:
            out["swma_ok"][i] = True

        vr = out["vol_ratio_val"][i]
        if not np.isnan(vr) and vr >= vol_ratio:
            out["vol_ok"][i] = True

        if bwl_i <= bwl_max:
            out["bwl_ok"][i] = True

        out["xg"][i] = (out["hit"][i] and out["mmm_up"][i] and out["swma_ok"][i]
                       and out["vol_ok"][i] and out["bwl_ok"][i])

    return out


def compute_xg_from_df(
    df: pd.DataFrame,
    vol_ratio: float = 1.2,
    bwl_max: int = 120,
) -> Dict:
    """DataFrame 便捷入口，自动识别列名（中英文 + 首字母大写）"""
    def _pick(*names):
        for n in names:
            if n in df.columns:
                return n
        return None
    c_col = _pick("close", "Close", "收盘")
    h_col = _pick("high", "High", "最高")
    l_col = _pick("low", "Low", "最低")
    v_col = _pick("volume", "Volume", "vol", "Vol", "成交量")
    if not all([c_col, h_col, l_col, v_col]):
        return {"xg": False, "hit": False, "mmm_up": False, "swma_ok": False,
                "vol_ok": False, "bwl_ok": False, "bwl": np.nan, "bh": np.nan,
                "bl": np.nan, "vol_ratio_val": np.nan, "swma_llv_bars": np.nan}
    return compute_xg(
        df[c_col].astype(float).values,
        df[h_col].astype(float).values,
        df[l_col].astype(float).values,
        df[v_col].astype(float).values,
        vol_ratio=vol_ratio,
        bwl_max=bwl_max,
    )


if __name__ == "__main__":
    # smoke test：构造一个人工序列，或从 TDX 拉一只股票
    import sys
    if len(sys.argv) >= 2:
        code = sys.argv[1]
        date_str = sys.argv[2] if len(sys.argv) >= 3 else None
        from data_engine import DataEngine
        from config import load_config
        cfg = load_config()
        de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)
        df = de._tdx.daily(symbol=code) if de._tdx is not None else None
        if df is None or len(df) < 200:
            print(f"[{code}] 数据不足或 TDX 未连接")
        else:
            if date_str:
                if "date" in df.columns:
                    date_s = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d")
                    df = df[date_s.values <= date_str]
            df = df.tail(500).reset_index(drop=True)
            if len(df) < 200:
                print(f"[{code}@{date_str}] 截断后数据不足 {len(df)}")
            else:
                res = compute_xg_from_df(df)
                print(f"[{code}@{date_str or 'latest'}] n={len(df)} → {res}")
    else:
        # 合成数据
        np.random.seed(0)
        n = 300
        price = 10 + np.cumsum(np.random.randn(n) * 0.1)
        df = pd.DataFrame({
            "close": price,
            "high":  price + np.abs(np.random.randn(n) * 0.05),
            "low":   price - np.abs(np.random.randn(n) * 0.05),
            "volume": np.random.randint(1e5, 5e5, n),
        })
        res = compute_xg_from_df(df)
        print("synthetic:", res)
