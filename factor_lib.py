#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
量化因子库 — Qlib Alpha158 精选复现（12 核心因子）

因子来源：
  - KBAR 族（日内结构，6 个）
  - 量价协同 CORR / WVMA（2 个，窗口 20）
  - 趋势回归 RSQR / Slope（2 个，窗口 20）
  - 时序位置 RANK（1 个，窗口 60）
  （ADX 门控 + MFI 放在 talib_factors.py）

输入：std_df（DataFrame，index 为日期，列 Open/High/Low/Close/Volume，升序）
输出：dict[str, float]，单票当日因子值（最后一根 K 线）

性能：单票单次调用 <10ms（纯 pandas/numpy，无外部依赖）
"""

from typing import Dict

import numpy as np
import pandas as pd

EPS = 1e-12

# ── 默认窗口参数 ─────────────────────────────────────────────────────────
CORR_WIN = 20
WVMA_WIN = 20
RSQR_WIN = 20
SLOPE_WIN = 20
RANK_WIN = 60


# ══════════════════════════════════════════════════════════════════════
#  KBAR 族（6 个，日内结构，零窗口）
# ══════════════════════════════════════════════════════════════════════

def _kbar_today(o: float, h: float, l_: float, c: float) -> Dict[str, float]:
    """单日 KBAR 6 因子，来自 Qlib Alpha158"""
    o = max(o, EPS)
    rng = max(h - l_, EPS)
    return {
        "kmid":  (c - o) / o,
        "klen":  (h - l_) / o,
        "kmid2": (c - o) / rng,
        "kup":   (h - max(o, c)) / o,
        "klow":  (min(o, c) - l_) / o,
        "ksft":  (2 * c - h - l_) / o,
    }


# ══════════════════════════════════════════════════════════════════════
#  量价协同
# ══════════════════════════════════════════════════════════════════════

def _corr_price_volume(close: np.ndarray, volume: np.ndarray, win: int) -> float:
    """Corr(close, log(volume+1), N) — Qlib CORR 因子"""
    if len(close) < win:
        return 0.0
    c = close[-win:]
    v = np.log(volume[-win:] + 1.0)
    if np.std(c) < EPS or np.std(v) < EPS:
        return 0.0
    return float(np.corrcoef(c, v)[0, 1])


def _wvma(close: np.ndarray, volume: np.ndarray, win: int) -> float:
    """Std(|ret|×V, N) / Mean(|ret|×V, N) — Qlib WVMA 因子（放量波动异常度）"""
    if len(close) < win + 1:
        return 0.0
    ret = np.abs(close[-win:] / (close[-win - 1:-1] + EPS) - 1)
    rv = ret * volume[-win:]
    mean_rv = rv.mean()
    if mean_rv < EPS:
        return 0.0
    return float(rv.std() / mean_rv)


# ══════════════════════════════════════════════════════════════════════
#  趋势回归（Slope / R²）
# ══════════════════════════════════════════════════════════════════════

def _trend_reg(close: np.ndarray, win: int):
    """
    过去 N 日 close 对时间 t 的线性回归
    返回 (slope/close, r_squared)
    """
    if len(close) < win:
        return 0.0, 0.0
    y = close[-win:]
    x = np.arange(win, dtype=float)
    x_mean = x.mean()
    y_mean = y.mean()
    xd = x - x_mean
    yd = y - y_mean
    denom = (xd * xd).sum()
    if denom < EPS or y_mean < EPS:
        return 0.0, 0.0
    slope = float((xd * yd).sum() / denom)
    y_pred = slope * xd + y_mean
    ss_res = ((y - y_pred) ** 2).sum()
    ss_tot = (yd * yd).sum()
    if ss_tot < EPS:
        return 0.0, 0.0
    r2 = float(1.0 - ss_res / ss_tot)
    return slope / (close[-1] + EPS), max(0.0, r2)


# ══════════════════════════════════════════════════════════════════════
#  时序位置
# ══════════════════════════════════════════════════════════════════════

def _rank_pct(close: np.ndarray, win: int) -> float:
    """当前价在过去 N 日的百分位（0~1）— Qlib RANK 因子"""
    if len(close) < win:
        return 0.5
    window = close[-win:]
    cur = close[-1]
    return float((window <= cur).sum() / win)


# ══════════════════════════════════════════════════════════════════════
#  主入口
# ══════════════════════════════════════════════════════════════════════

def calc_qlib_factors(df: pd.DataFrame) -> Dict[str, float]:
    """
    计算 12 个核心 Qlib 因子（不含 TA-Lib 的 ADX/MFI）。

    df: 升序 OHLCV DataFrame，列 Open/High/Low/Close/Volume
        需要至少 RANK_WIN+1=61 根
    """
    result = {
        "kmid": 0.0, "klen": 0.0, "kmid2": 0.0,
        "kup": 0.0, "klow": 0.0, "ksft": 0.0,
        "corr": 0.0, "wvma": 0.0,
        "rsqr": 0.0, "slope": 0.0,
        "rank": 0.5,
    }
    if df is None or len(df) < RANK_WIN + 1:
        return result

    o = float(df["Open"].iloc[-1])
    h = float(df["High"].iloc[-1])
    l_ = float(df["Low"].iloc[-1])
    c = float(df["Close"].iloc[-1])

    kbar = _kbar_today(o, h, l_, c)
    result.update(kbar)

    close = df["Close"].values.astype(float)
    volume = df["Volume"].values.astype(float)

    result["corr"] = _corr_price_volume(close, volume, CORR_WIN)
    result["wvma"] = _wvma(close, volume, WVMA_WIN)

    slope, r2 = _trend_reg(close, SLOPE_WIN)
    result["slope"] = slope
    result["rsqr"] = r2

    result["rank"] = _rank_pct(close, RANK_WIN)

    return result


# ══════════════════════════════════════════════════════════════════════
#  评分合成（B / C 两种版本）
# ══════════════════════════════════════════════════════════════════════

def _sigmoid(x: float, k: float = 1.0) -> float:
    """稳定 sigmoid，用于把任意数值压到 0~1"""
    if x > 50 * k:
        return 1.0
    if x < -50 * k:
        return 0.0
    return 1.0 / (1.0 + np.exp(-x / k))


def compose_kbar_score(f: Dict[str, float]) -> float:
    """
    KBAR 6 因子合成分（0~100）
    偏好：阳线实体大、收盘靠上、下影长（下档支撑）、上影不过长
    """
    # 实体方向 + 实体占比 + 收盘位置（都正向）
    bull_direction = _sigmoid(f["kmid"] * 20)                   # 实体方向
    bull_body_pct = _sigmoid((f["kmid2"]) * 3)                  # 实体占振幅比
    bull_ksft = _sigmoid(f["ksft"] * 20)                        # 收盘靠上
    # 下影比上影长（正值加分，上影过长 klen 中的 kup 较大时扣）
    wick_balance = _sigmoid((f["klow"] - f["kup"]) * 30)

    score = (bull_direction + bull_body_pct + bull_ksft + wick_balance) / 4 * 100
    return float(np.clip(score, 0, 100))


def compose_volume_price_score(f: Dict[str, float]) -> float:
    """
    量价协同分（0~100）
    CORR > 0：量跟价走（健康）；CORR < 0：量价背离（警惕）
    WVMA 偏低：放量波动稳定；过高：异常剧烈（可能派发）
    """
    corr_score = _sigmoid(f["corr"] * 3) * 100                  # [-1,1] -> [0,100]
    # WVMA 偏好在 0.5~1.5 之间（中等波动），极端都扣
    wvma_val = f["wvma"]
    wvma_score = 100.0 * max(0.0, 1.0 - abs(wvma_val - 1.0) / 2.0)
    return float((corr_score * 0.6 + wvma_score * 0.4))


def compose_trend_score(f: Dict[str, float]) -> float:
    """
    趋势回归分（0~100）
    Slope > 0 + RSQR 高 = 平滑上涨，加分满；
    Slope < 0 = 下跌，扣分；RSQR 低 = 震荡，中性
    """
    slope_score = _sigmoid(f["slope"] * 5000) * 100             # slope 数量级 ~1e-3
    r2_weight = f["rsqr"]  # 0~1
    return float(slope_score * r2_weight + 50 * (1 - r2_weight))


def compose_rank_score(f: Dict[str, float]) -> float:
    """
    时序位置分（0~100）
    60 日高位（rank>0.8）和低位（rank<0.2）都有价值；
    这里偏好"中高位蓄势"（0.5~0.8 最优）
    """
    r = f["rank"]
    if r <= 0.5:
        # 低位 / 腰部：线性 0→50
        return float(r * 100)
    elif r <= 0.8:
        # 中高位蓄势：最优
        return float(100 - (0.8 - r) * 50 / 0.3)
    else:
        # 高位过热：扣分
        return float(100 - (r - 0.8) * 150)


def compose_quant_score_v7B(f: Dict[str, float], quant_score_v6: float) -> float:
    """
    B 组综合分 = 0.4 × v6原有 + 0.3 × KBAR + 0.3 × 量价
    """
    kbar_s = compose_kbar_score(f)
    vp_s = compose_volume_price_score(f)
    return float(0.4 * quant_score_v6 + 0.3 * kbar_s + 0.3 * vp_s)


_ML_BUNDLE_CACHE = None

def _load_ml_bundle(path: str = "output/quant_score_ml_t5.pkl"):
    """加载 ML 融合分模型（全局 cache 避免重复读盘）"""
    global _ML_BUNDLE_CACHE
    if _ML_BUNDLE_CACHE is None:
        import pickle
        from pathlib import Path
        p = Path(path)
        if not p.is_absolute():
            p = Path(__file__).parent / p
        with open(p, "rb") as f:
            _ML_BUNDLE_CACHE = pickle.load(f)
    return _ML_BUNDLE_CACHE


def compose_quant_score_v9_ml(features: Dict[str, float],
                                model_path: str = "output/quant_score_ml_t5.pkl") -> float:
    """v9 ML 融合分 — LightGBM 学 T+5 排序 (训练 RankICIR=+0.417 vs 单 wvma +0.229)。

    features 应含 22 维原始因子 (训练时使用):
      pattern_score, trendline_score, long_term_score,
      weekly_kdj_k/d, weekly_rsi, monthly_kdj_k/d, monthly_rsi,
      adx, mfi,
      qlib_kmid, qlib_klen, qlib_kmid2, qlib_kup, qlib_klow,
      qlib_ksft, qlib_corr, qlib_wvma, qlib_rsqr, qlib_slope, qlib_rank
    缺失的字段填 0。返回 0~100 分数 (二分类正概率 × 100)。
    """
    bundle = _load_ml_bundle(model_path)
    model = bundle["lgb"]
    feat_names = bundle["feature_names"]
    X = np.array([[float(features.get(n, 0.0)) for n in feat_names]], dtype=np.float32)
    p = float(model.predict(X)[0])
    return float(np.clip(p * 100.0, 0.0, 100.0))


def compose_wvma_score_v8(wvma: float) -> float:
    """v8: WVMA 越高越好（诊断 RankIC +0.063, ICIR +0.569，线性映射）。
    实测分布主要落在 0~5，5+ 极少。
    """
    return float(np.clip(wvma * 20.0, 0.0, 100.0))


def compose_reversal_score_v8(f: Dict[str, float], adx: float) -> float:
    """v8 反向因子合成分（slope / klen / kup / kmid / adx 取负后正向）。
    依据 docs/features/factor-health/factor_health_report_20260504.md (T+5):
      qlib_slope RankICIR -0.752  → 取负
      qlib_klen  RankICIR -0.520  → 取负
      qlib_kup   RankICIR -0.482  → 取负
      adx        RankICIR -0.403  → 取负
      qlib_kmid  RankICIR -0.324  → 取负
    每个分量用 sigmoid 归一化到 0~100，等权平均。
    """
    slope_n = _sigmoid(-f.get("slope", 0.0) * 5000) * 100.0   # 数量级 ~1e-3
    klen_n  = _sigmoid(-f.get("klen", 0.0) * 50) * 100.0       # 数量级 ~0.04
    kup_n   = _sigmoid(-f.get("kup", 0.0) * 100) * 100.0       # 数量级 ~0.006
    kmid_n  = _sigmoid(-f.get("kmid", 0.0) * 50) * 100.0       # 数量级 ~0.03
    adx_n   = float(np.clip(100.0 - adx, 0.0, 100.0))         # adx 0~100 直接取负
    return float((slope_n + klen_n + kup_n + kmid_n + adx_n) / 5.0)


def compose_quant_score_v8(f: Dict[str, float], quant_score_v6: float,
                            adx: float = 22.0, mfi: float = 50.0) -> float:
    """
    v8 数据驱动综合分 — 基于 60 天因子诊断的 RankICIR 权重。

    权重表（受 selection bias caveat 限制：该数据是 quant_score top 5% 池内）：
      0.35 × WVMA            (RankICIR +0.569，最强单因子)
      0.30 × 反向因子合成分   (slope/klen/kup/kmid/adx 取负)
      0.15 × MFI 反向         (低 MFI 超卖加分)
      0.10 × quant_score_v6   (大幅降权，原池内反向但全市场可能正向，留兜底)
      0.10 × 中性 50          (兜底防抖)

    与 v7B/v7C 区别:
      - 不再用 compose_volume_price_score（它假设 wvma~1 最优，但诊断显示 wvma 越高越好）
      - 不再用 KBAR 综合分（kbar 各分量大多负向）
      - 不再 ADX 门控（ADX 本身在池内反向）
      - quant_score_v6 权重从 0.35-0.40 降到 0.10
    """
    wvma_s = compose_wvma_score_v8(f.get("wvma", 0.0))
    rev_s = compose_reversal_score_v8(f, adx)

    # MFI 反向（< 30 超卖加分；> 70 超买扣分）
    if mfi < 30:
        mfi_s = 80.0 + (30 - mfi) * 0.5
    elif mfi < 70:
        mfi_s = 80.0 - (mfi - 30) * 1.0
    else:
        mfi_s = 40.0 - (mfi - 70) * 1.0

    composed = (
        0.35 * wvma_s
        + 0.30 * rev_s
        + 0.15 * mfi_s
        + 0.10 * quant_score_v6
        + 0.10 * 50.0
    )
    return float(np.clip(composed, 0.0, 100.0))


def compose_quant_score_v7C(f: Dict[str, float], quant_score_v6: float,
                             adx: float = 22.0, mfi: float = 50.0) -> float:
    """
    C 组综合分 = (0.35×v6 + 0.25×KBAR + 0.15×量价 + 0.10×趋势+位置 + 0.15×MFI) × ADX门控
    ADX < 20 → 0.7；ADX > 25 → 1.0；20~25 线性插值
    """
    kbar_s = compose_kbar_score(f)
    vp_s = compose_volume_price_score(f)
    trend_s = compose_trend_score(f)
    rank_s = compose_rank_score(f)
    trend_rank_s = (trend_s + rank_s) / 2

    # MFI（0~100），低 MFI 代表超卖（加分），高 MFI 警惕
    if mfi < 20:
        mfi_s = 80.0   # 超卖反弹机会
    elif mfi < 50:
        mfi_s = 60.0 + (50 - mfi) * 0.4
    elif mfi < 80:
        mfi_s = 60.0 - (mfi - 50) * 1.0
    else:
        mfi_s = 20.0   # 超买警惕

    raw = (
        0.35 * quant_score_v6
        + 0.25 * kbar_s
        + 0.15 * vp_s
        + 0.10 * trend_rank_s
        + 0.15 * mfi_s
    )

    # ADX 门控
    if adx < 20:
        gate = 0.7
    elif adx > 25:
        gate = 1.0
    else:
        gate = 0.7 + (adx - 20) * 0.06   # 20→0.7, 25→1.0

    return float(raw * gate)


# ══════════════════════════════════════════════════════════════════════
#  L2 Tail Risk 因子（v10 起用，2026-05-07 因子健康度发现）
#
#  factor_health_report_20260507.md (T+5):
#    tail_left_5pct_60d  RankICIR +0.691  ← 全系统最强
#    max_dd_60d          RankICIR +0.494
#    downside_vol_20d    RankICIR -0.567  → 反向取负
# ══════════════════════════════════════════════════════════════════════

def calc_l2_factors(close: np.ndarray) -> Dict[str, float]:
    """
    L2 Tail Risk 三因子（基于过去 60 日收盘价）。
    输入 close 长度建议 ≥ 65。返回 None 时表示数据不足。
    """
    out = {"tail_left_5pct_60d": None, "max_dd_60d": None, "downside_vol_20d": None}
    if close is None or len(close) < 30:
        return out

    # downside_vol_20d: 过去 20 日仅负收益的标准差（年化）
    if len(close) >= 21:
        r20 = np.diff(close[-21:]) / close[-21:-1]
        r20 = r20[np.isfinite(r20)]
        neg = r20[r20 < 0]
        if len(neg) >= 3:
            out["downside_vol_20d"] = float(np.std(neg) * np.sqrt(252))
        elif len(r20) >= 10:
            out["downside_vol_20d"] = 0.0

    # max_dd_60d: 过去 60 日最大回撤（负数）
    seq = close[-60:]
    peak = np.maximum.accumulate(seq)
    if peak[0] > EPS:
        dd = (seq - peak) / peak
        out["max_dd_60d"] = float(np.min(dd))

    # tail_left_5pct_60d: 过去 60 日日收益 5% 分位数
    if len(close) >= 61:
        r60 = np.diff(close[-61:]) / close[-61:-1]
        r60 = r60[np.isfinite(r60)]
        if len(r60) >= 30:
            out["tail_left_5pct_60d"] = float(np.percentile(r60, 5))
    return out


def _norm_l2(tail_left: float, max_dd: float, downside_vol: float):
    """L2 三因子归一化到 0~100。
    - tail_left 范围 [-0.20, 0]：-0.20 → 0 分（很惨）, 0 → 100 分（完美无大跌）
    - max_dd 范围 [-0.50, 0]：-0.50 → 0, 0 → 100
    - downside_vol 范围 [0, 2.0]：0 → 100, 2.0 → 0（反向）
    """
    if tail_left is None: tail_n = 50.0
    else: tail_n = float(np.clip((tail_left + 0.20) * 500, 0.0, 100.0))

    if max_dd is None: dd_n = 50.0
    else: dd_n = float(np.clip((max_dd + 0.50) * 200, 0.0, 100.0))

    if downside_vol is None: dv_n = 50.0
    else: dv_n = float(np.clip(100.0 - downside_vol * 50.0, 0.0, 100.0))

    return tail_n, dd_n, dv_n


# P1b 动态因子调权 (AlphaForge 思路, 全市场面板验证 OOS ΔIC +0.011)
# qsv6 兜底权重固定 0.10；其余 4 分量的 0.90 按滚动 RankICIR 动态分配(v10_dynamic_weights.json)
_FIXED_V10_W = {"tail_n": 0.45, "wvma_s": 0.25, "dv_n": 0.15, "qsv6": 0.10, "dd_n": 0.05}
_v10_w_cache = None


def get_v10_weights() -> Dict[str, float]:
    """返回 v10 5 分量权重。config.v10_dynamic_weight 开启且权重文件存在则用动态，否则固定。缓存。"""
    global _v10_w_cache
    if _v10_w_cache is not None:
        return _v10_w_cache
    try:
        from config import load_config
        if getattr(load_config(), "v10_dynamic_weight", False):
            import json
            from pathlib import Path
            fp = Path(__file__).parent / "output" / "v10_dynamic_weights.json"
            if fp.exists():
                d = json.loads(fp.read_text(encoding="utf-8")).get("weights", {})
                _v10_w_cache = {**_FIXED_V10_W, **{k: float(v) for k, v in d.items()}}
                return _v10_w_cache
    except Exception:
        pass
    _v10_w_cache = dict(_FIXED_V10_W)
    return _v10_w_cache


def compose_quant_score_v10(f: Dict[str, float], quant_score_v6: float,
                             tail_left: float, max_dd: float,
                             downside_vol: float) -> float:
    """
    v10 综合分 — L2 Tail Risk 主导，wvma 互补。

    权重设计（基于 factor_health_report_20260507 RankICIR + 相关性矩阵）:
      0.45 × tail_left_5pct_60d_norm  (主导, RankICIR +0.691)
      0.25 × wvma_norm                (RankICIR +0.569, 与 L2 相关 0.27 互补)
      0.15 × downside_vol_neg_norm    (反向, RankICIR -0.567)
      0.10 × quant_score_v6           (兜底, 防小样本因子失效)
      0.05 × max_dd_norm              (与 tail_left 相关 0.77 重复, 仅小权重补充)
    """
    tail_n, dd_n, dv_n = _norm_l2(tail_left, max_dd, downside_vol)
    wvma_s = compose_wvma_score_v8(f.get("wvma", 0.0))

    w = get_v10_weights()   # P1b: 固定 or 动态(滚动 RankICIR)，由 config.v10_dynamic_weight 决定
    composed = (
        w["tail_n"] * tail_n
        + w["wvma_s"] * wvma_s
        + w["dv_n"] * dv_n
        + w["qsv6"] * quant_score_v6
        + w["dd_n"] * dd_n
    )
    return float(np.clip(composed, 0.0, 100.0))


# ══════════════════════════════════════════════════════════════════════
#  自测
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import time

    # 合成一个 200 日 OHLCV
    np.random.seed(42)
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
    factors = calc_qlib_factors(df)
    dt = (time.time() - t0) * 1000

    print(f"单票耗时：{dt:.2f} ms")
    print(f"因子输出：")
    for k, v in factors.items():
        print(f"  {k:8s} = {v:+.4f}")

    # 合成分测试
    print()
    print(f"KBAR score:         {compose_kbar_score(factors):.1f}")
    print(f"VolumePrice score:  {compose_volume_price_score(factors):.1f}")
    print(f"Trend score:        {compose_trend_score(factors):.1f}")
    print(f"Rank score:         {compose_rank_score(factors):.1f}")
    print()
    print(f"v7B total:          {compose_quant_score_v7B(factors, 50):.1f}")
    print(f"v7C total:          {compose_quant_score_v7C(factors, 50, adx=22, mfi=45):.1f}")
