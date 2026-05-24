#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
历史回测框架 — 管线 B 量化层（L1 + L2）

目标：
  评估过去1年内每周一、三、五的选股在 T+3/T+5/T+8/T+20/T+60 的实际表现，
  给出管线 A / B 的改进建议。

Point-in-time 保证：
  · 价格/量能：TDX 本地数据，按 cutoff_date 截断，严格不引入未来数据
  · 基本面（PE/市值）：历史快照缺失，本回测跳过该过滤（作为局限性说明）
  · 新闻/公告：L1/L2 为纯量价逻辑，不涉及新闻
  · 管线 A（LLM）：无法历史回测（LLM 知识截止时间 ≠ 历史时点信息），已排除

运行方式：
  python historical_backtest.py                  # 默认回测12个月
  python historical_backtest.py --months 6       # 回测6个月
  python historical_backtest.py --report-only    # 仅输出已有结果的报告
  python historical_backtest.py --suggest        # 额外调用LLM生成改进建议
"""

import argparse
import json
import os
import sys
import time
import concurrent.futures
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

from perf_tracker import EVAL_PERIODS

# ── 路径 ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
BT_DIR = OUTPUT_DIR / "backtest_history"
BT_DIR.mkdir(parents=True, exist_ok=True)

BT_RESULTS_PATH = BT_DIR / "results.json"
BT_REPORT_PATH  = BT_DIR / "report.md"

# v7/v8/v9 因子回测：按 factor_set 分别保存
FACTOR_SET_CHOICES = ("v6", "v7B", "v7C", "v8", "v9_ml", "v10")

def results_path_for(factor_set: str, mv_mode: str = "", l2_hard: bool = False) -> Path:
    """按 factor_set + 可选 mv_mode + 可选 l2_hard 返回 results 文件路径。
    mv_mode 留空: 沿用旧路径 (results.json / results_<set>.json)。
    mv_mode 显式 'soft'/'hard': results_<set>_mv_<mode>.json (用于 A/B 对照)。
    """
    suffix = "_l2hard" if l2_hard else ""
    if mv_mode:
        return BT_DIR / f"results_{factor_set}_mv_{mv_mode}{suffix}.json"
    if factor_set == "v6":
        return BT_RESULTS_PATH if not l2_hard else BT_DIR / f"results_v6{suffix}.json"
    return BT_DIR / f"results_{factor_set}{suffix}.json"

def checkpoint_path_for(factor_set: str, mv_mode: str = "", l2_hard: bool = False) -> Path:
    """按 factor_set + 可选 mv_mode + 可选 l2_hard 返回 checkpoint 文件路径"""
    suffix = "_l2hard" if l2_hard else ""
    if mv_mode:
        return BT_DIR / f"checkpoint_{factor_set}_mv_{mv_mode}{suffix}.json"
    if factor_set == "v6":
        return BT_DIR / f"checkpoint{suffix}.json"
    return BT_DIR / f"checkpoint_{factor_set}{suffix}.json"


# ═══════════════════════════════════════════════════════════════════════════
#  交易日历
# ═══════════════════════════════════════════════════════════════════════════

def get_trading_calendar(months: int = 12, sample: int = 0) -> List[str]:
    """
    获取过去 N 个月内的交易日（YYYYMMDD）。
    sample=0: 只保留周一/三/五；sample>0: 从全部交易日中随机抽样 N 个。
    数据来源: akshare tool_trade_date_hist_sina（缓存到本地）
    """
    cache_path = BT_DIR / "trading_calendar.json"

    # 尝试读缓存（当天内有效）
    today_str = datetime.now().strftime("%Y%m%d")
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("date") == today_str:
                all_dates = cached["dates"]
                print(f"  [日历] 使用缓存（{len(all_dates)} 个交易日）")
                return _filter_weekdays(all_dates, months, sample=sample)
        except Exception:
            pass

    # 从 akshare 获取
    try:
        import akshare as ak
        df = ak.tool_trade_date_hist_sina()
        # 返回 DataFrame，列名 'trade_date'，值为 datetime.date 或 str
        dates = df.iloc[:, 0].astype(str).str.replace("-", "").tolist()
        cache_path.write_text(
            json.dumps({"date": today_str, "dates": dates}, ensure_ascii=False),
            encoding="utf-8"
        )
        print(f"  [日历] 从 akshare 获取 {len(dates)} 个交易日")
        return _filter_weekdays(dates, months, sample=sample)
    except Exception as e:
        print(f"  [日历] akshare 获取失败: {e}，使用粗略估算")
        return _fallback_calendar(months)


def _filter_weekdays(all_dates: List[str], months: int,
                     sample: int = 0) -> List[str]:
    """保留过去 months 个月的交易日。
    sample=0（默认）: 只取周一/三/五；sample>0: 从全部交易日中随机抽样 N 个。
    """
    cutoff = (datetime.now() - timedelta(days=months * 31)).strftime("%Y%m%d")
    today_str = datetime.now().strftime("%Y%m%d")
    pool = []
    for d in all_dates:
        if d < cutoff or d >= today_str:
            continue
        pool.append(d)

    if sample > 0:
        import random
        # 末尾留 60 个交易日给 T+60 评估
        if len(pool) > 60:
            eligible = pool[:-60]
        else:
            eligible = pool
        if sample >= len(eligible):
            result = eligible
        else:
            result = sorted(random.sample(eligible, sample))
        return result

    # 默认：只保留周一/三/五
    result = []
    for d in pool:
        try:
            dt = datetime.strptime(d, "%Y%m%d")
            if dt.weekday() in (0, 2, 4):
                result.append(d)
        except ValueError:
            continue
    result.sort()
    return result


def _fallback_calendar(months: int) -> List[str]:
    """akshare 不可用时的后备：按自然日生成（含少量非交易日，回测时会得到空结果）"""
    result = []
    today = datetime.now()
    start = today - timedelta(days=months * 31)
    cur = start
    while cur < today:
        if cur.weekday() in (0, 2, 4):
            result.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return result


# ═══════════════════════════════════════════════════════════════════════════
#  TDX 数据预加载缓存
# ═══════════════════════════════════════════════════════════════════════════

class TdxCache:
    """
    一次性将所有股票的 TDX 日线数据加载到内存，避免逐日回测时重复磁盘读取。
    每只股票只读一次磁盘（约5000次），后续按日期过滤均在内存中完成。
    """

    def __init__(self, de):
        self._de = de
        self._data: Dict[str, pd.DataFrame] = {}  # code -> full df
        self._loaded = False

    def preload(self, codes: List[str], verbose: bool = True):
        """预加载所有代码的完整历史日线"""
        if self._loaded:
            return
        t0 = time.time()
        total = len(codes)
        print(f"  [缓存] 预加载 {total} 只股票的 TDX 日线数据…")

        # 顺序加载：TDX 本地读取约 5ms/只，5000只约30秒，不用多线程
        last_code = ""
        for i, code in enumerate(codes):
            last_code = code
            try:
                if self._de._tdx is not None:
                    df = self._de._tdx.daily(symbol=code)
                    if df is not None and len(df) > 0:
                        self._data[code] = df
            except Exception:
                pass
            if verbose and (i + 1) % 500 == 0:
                print(f"  [缓存] {i+1}/{total}… last={last_code}", flush=True)
        print(f"  [缓存] for循环已完成，last={last_code}", flush=True)
        print(f"  [缓存] self._data 大小: {len(self._data)}", flush=True)
        elapsed = time.time() - t0
        print(f"  [缓存] 完成：{len(self._data)}/{total} 只已加载，耗时 {elapsed:.1f}s", flush=True)
        self._loaded = True
        print(f"  [缓存] loaded=True 已设置", flush=True)

    def get_bars(self, code: str, cutoff_date: str, days: int = 35) -> Optional[pd.DataFrame]:
        """返回 cutoff_date 当天及之前的最后 days 根 K 线"""
        df = self._data.get(code)
        if df is None or len(df) == 0:
            return None
        try:
            if 'date' in df.columns:
                date_str = pd.to_datetime(df['date']).dt.strftime('%Y%m%d')
            else:
                date_str = pd.Series(df.index).apply(
                    lambda x: pd.to_datetime(x).strftime('%Y%m%d')
                )
            mask = date_str.values <= cutoff_date
            filtered = df[mask]
            if len(filtered) < 20:
                return None
            return filtered.tail(days + 10)
        except Exception:
            return None


# ═══════════════════════════════════════════════════════════════════════════
#  L1 历史过滤（point-in-time，直接在内存数据上运行）
# ═══════════════════════════════════════════════════════════════════════════

def _calc_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def _compute_rps(cache: TdxCache, codes: List[str],
                 cutoff_date: str, lookback: int = 20) -> Dict[str, float]:
    """
    计算全市场 RPS（相对强度百分位）。
    返回 {code: 20日涨幅百分比}，供 L1 过滤和 L2 打分使用。
    """
    returns = {}
    for code in codes:
        df = cache.get_bars(code, cutoff_date, days=lookback + 5)
        if df is None or len(df) < lookback:
            continue
        c_col = "close" if "close" in df.columns else ("收盘" if "收盘" in df.columns else None)
        if c_col is None:
            continue
        closes = df[c_col].astype(float).values
        if len(closes) >= lookback and closes[-lookback] > 0:
            ret = (closes[-1] - closes[-lookback]) / closes[-lookback]
            returns[code] = ret
    return returns


def l1_filter_at_date(cache: TdxCache, codes: List[str],
                      cutoff_date: str, top_pct: float = 0.05,
                      factor_set: str = "v6",
                      mv_mode_override: str = "",
                      l2_hard_filter: bool = False,
                      l2_max_dd_threshold: float = -0.25) -> List[Dict]:
    """
    L1 v6 双轮并行架构（与 data_engine.L1_quant_filter 对齐）。

    Phase 1: 全市场预筛（流动性+连续大阴），读500日数据
    Phase 2A: 量化强势轮（RPS+技术指标 + 可选 v7 Qlib/TA-Lib 因子）
    Phase 2B: 形态潜力轮（日线+周线形态识别）
    Phase 3: 合并去重 + 综合排序（根据 factor_set 选择 quant_score 源）

    factor_set:
      "v6"  - 仅用原 quant_score 排序（baseline）
      "v7B" - 用 quant_score_v7B 排序（+KBAR6 +CORR/WVMA）
      "v7C" - 用 quant_score_v7C 排序（v7B +RSQR/Slope/RANK +ADX门控 +MFI）
    """
    from concurrent.futures import ThreadPoolExecutor
    from scipy.stats import percentileofscore
    from pattern_detector import PatternDetector, _standardize_df, daily_to_weekly
    from trendline_scorer import calc_trendline_score
    from long_term_scorer import calc_long_term_score
    from factor_lib import (
        calc_qlib_factors,
        calc_l2_factors,
        compose_quant_score_v7B,
        compose_quant_score_v7C,
        compose_quant_score_v8,
        compose_quant_score_v10,
    )
    from talib_factors import calc_talib_factors

    # ══════════════════════════════════════════════════════════════════
    #  回测 config 加载（Step 0 + XG 软加分参数）
    # ══════════════════════════════════════════════════════════════════
    from config import load_config as _load_cfg_bt
    _bt_cfg = _load_cfg_bt()
    # 允许 CLI --mv-mode 覆盖 config（用于 hard vs soft 对照回测）
    _effective_mv_mode = mv_mode_override or getattr(_bt_cfg, "mv_mode", "hard")

    # ══════════════════════════════════════════════════════════════════
    #  Step 0: 基本面过滤（point-in-time via tushare daily_basic）
    #    soft 模式: 仅 mv_low+PE 硬过滤；mv 上限改 Phase 3 分桶权重
    #    hard 模式: mv 上下限+PE 均硬过滤（回测对比用）
    # ══════════════════════════════════════════════════════════════════
    _mv_map_bt: Dict[str, float] = {}
    if _bt_cfg.step0_enabled:
        try:
            from fundamentals_cache import filter_universe as _step0_filter
            _step0_date = cutoff_date.replace("-", "")
            _is_soft_bt = _effective_mv_mode == "soft"
            _step0_high_bt = None if _is_soft_bt else _bt_cfg.mv_high
            _res = _step0_filter(
                codes, _step0_date,
                mv_low=_bt_cfg.mv_low, mv_high=_step0_high_bt,
                pe_max=_bt_cfg.pe_max, pe_field=_bt_cfg.pe_field,
            )
            _before = len(codes)
            codes = _res["kept"]
            _mv_map_bt = _res.get("mv_map", {}) or {}
            # 静默（回测里循环多日），仅在发现降级时警告
            if _res["source"] == "missing":
                pass  # tushare 无数据，不打印以免刷屏
        except Exception:
            pass

    # ══════════════════════════════════════════════════════════════════
    #  Phase 1: 预筛（流动性+大阴），收集特征
    # ══════════════════════════════════════════════════════════════════
    prefiltered = []
    _breadth_above_ma20 = 0
    _breadth_total = 0
    _breadth_ret20_sum = 0.0

    for code in codes:
        df = cache.get_bars(code, cutoff_date, days=500)
        if df is None or len(df) < 60:
            continue
        df_raw = df.tail(500).copy()
        df = df_raw.reset_index(drop=True)

        c_col = "close" if "close" in df.columns else ("收盘" if "收盘" in df.columns else None)
        o_col = "open"  if "open"  in df.columns else ("开盘" if "开盘" in df.columns else None)
        h_col = "high"  if "high"  in df.columns else ("最高" if "最高" in df.columns else None)
        l_col = "low"   if "low"   in df.columns else ("最低" if "最低" in df.columns else None)
        v_col = "volume" if "volume" in df.columns else (
                "vol" if "vol" in df.columns else (
                "成交量" if "成交量" in df.columns else None))

        if not all([c_col, o_col, v_col, h_col, l_col]):
            continue

        close_arr = df[c_col].astype(float).values
        open_arr  = df[o_col].astype(float).values
        high_arr  = df[h_col].astype(float).values
        low_arr   = df[l_col].astype(float).values
        vol_arr   = df[v_col].astype(float).values

        n = len(close_arr)
        if n < 20:
            continue

        # 市场广度统计
        _breadth_total += 1
        _ma20_brd = float(np.mean(close_arr[-20:]))
        if close_arr[-1] > _ma20_brd:
            _breadth_above_ma20 += 1
        _r20 = (close_arr[-1] - close_arr[-20]) / close_arr[-20] if close_arr[-20] > 0 else 0
        _breadth_ret20_sum += _r20

        if n < 4:
            continue

        # ① 连续2日大阴（跌幅>3%）→ 排除
        if close_arr[-3] > 0 and close_arr[-2] > 0:
            decline_d1 = (close_arr[-2] - close_arr[-3]) / close_arr[-3]
            decline_d2 = (close_arr[-3] - close_arr[-4]) / close_arr[-4] if close_arr[-4] > 0 else 0
            if decline_d1 < -0.03 and decline_d2 < -0.03:
                continue

        # ② 流动性
        avg_amount_20 = float(np.mean(vol_arr[-20:] * close_arr[-20:] * 100) / 1e8)
        if avg_amount_20 < 2.5:
            continue

        # ── 收集特征 ──
        ma5_s  = _calc_sma(pd.Series(close_arr), 5)
        ma20_s = _calc_sma(pd.Series(close_arr), 20)
        ma60_s = _calc_sma(pd.Series(close_arr), 60) if n >= 60 else None
        if ma5_s.iloc[-1] != ma5_s.iloc[-1]:
            continue
        ma5 = ma5_s.iloc[-1]
        ma20 = ma20_s.iloc[-1]
        ma60 = ma60_s.iloc[-1] if ma60_s is not None else 0

        ret_20d = _r20
        ret_60d = (close_arr[-1] - close_arr[-60]) / close_arr[-60] if n >= 60 and close_arr[-60] > 0 else ret_20d

        ma20_prev = ma20_s.iloc[-6] if len(ma20_s) >= 6 else ma20_s.iloc[0]
        ma20_slope = (ma20 - ma20_prev) / max(abs(ma20_prev), 0.01) if ma20_prev == ma20_prev else 0

        hl = high_arr[1:] - low_arr[1:]
        hc = np.abs(high_arr[1:] - close_arr[:-1])
        lc = np.abs(low_arr[1:] - close_arr[:-1])
        tr_tail = np.maximum(hl, np.maximum(hc, lc))
        tr_arr = np.concatenate([[high_arr[0] - low_arr[0]], tr_tail])
        atr5 = float(np.mean(tr_arr[-5:])) if len(tr_arr) >= 5 else 0
        atr20 = float(np.mean(tr_arr[-20:])) if len(tr_arr) >= 20 else 0

        high_20 = float(np.max(high_arr[-20:]))
        near_high = close_arr[-1] / max(high_20, 0.01)

        is_yang_fang = (close_arr[-1] > open_arr[-1]) and (vol_arr[-1] > vol_arr[-2])
        vol_ma20 = float(np.mean(vol_arr[-20:]))
        amount_ratio = vol_arr[-1] / max(vol_ma20, 1)

        ret5  = (close_arr[-1] / close_arr[-6]  - 1) * 100 if n >= 6  else 0
        ret10 = (close_arr[-1] / close_arr[-11] - 1) * 100 if n >= 11 else 0

        # 筹码集中度因子（v6，与 data_engine.L1_quant_filter 对齐）
        vol_5_60_ratio = 0.0
        if n >= 60:
            vol_5 = float(np.mean(vol_arr[-5:]))
            vol_60 = float(np.mean(vol_arr[-60:]))
            if vol_60 > 0:
                vol_5_60_ratio = vol_5 / vol_60
        vol_cv_20 = 0.0
        if n >= 20:
            vol_std_20 = float(np.std(vol_arr[-20:]))
            vol_cv_20 = vol_std_20 / max(vol_ma20, 1)
        price_cv_20 = 0.0
        if n >= 20:
            price_std_20 = float(np.std(close_arr[-20:]))
            price_cv_20 = price_std_20 / max(float(np.mean(close_arr[-20:])), 0.01)
        chip_concentration = 0.0
        if 0.6 <= vol_5_60_ratio <= 0.9:
            chip_concentration += 40
        elif 0.5 <= vol_5_60_ratio < 0.6 or 0.9 < vol_5_60_ratio <= 1.0:
            chip_concentration += 20
        if vol_cv_20 < 0.5:
            chip_concentration += 30
        elif vol_cv_20 < 0.7:
            chip_concentration += 15
        if price_cv_20 < 0.05:
            chip_concentration += 30
        elif price_cv_20 < 0.08:
            chip_concentration += 15

        prefiltered.append({
            "code": code,
            "close": float(round(close_arr[-1], 2)),
            "MA5":   float(round(ma5, 2)),
            "MA20":  float(round(ma20, 2)),
            "MA60":  float(round(ma60, 2)),
            "ret_20d": ret_20d,
            "ret_60d": ret_60d,
            "ma20_slope": ma20_slope,
            "atr5": atr5,
            "atr20": atr20,
            "near_high": round(near_high, 4),
            "is_yang_fang": is_yang_fang,
            "amount_ratio": round(amount_ratio, 3),
            "avg_amount_20": round(avg_amount_20, 2),
            "vol_ratio": round(amount_ratio, 3),
            "ret5":  float(round(ret5, 2)),
            "ret10": float(round(ret10, 2)),
            "rps_20d": float(round(_r20 * 100, 2)),
            "vol_5_60_ratio": round(vol_5_60_ratio, 3),
            "vol_cv_20": round(vol_cv_20, 3),
            "price_cv_20": round(price_cv_20, 4),
            "chip_concentration": round(chip_concentration, 1),
            # 龙虎榜（历史回测无法拿历史时点的数据，全部置 0）
            "lhb_count": 0, "lhb_inst_days": 0, "lhb_net_buy": 0, "lhb_reason": "",
            "_df_raw": df_raw,  # 用于形态检测
        })

    if not prefiltered:
        return []

    # ── 牛熊判断 ──
    breadth_ratio = _breadth_above_ma20 / max(_breadth_total, 1)
    avg_ret20 = _breadth_ret20_sum / max(_breadth_total, 1)
    if breadth_ratio > 0.55 and avg_ret20 > 0.01:
        market_regime = "bull"
    elif breadth_ratio < 0.40 or avg_ret20 < -0.02:
        market_regime = "bear"
    else:
        market_regime = "neutral"
    is_bull = market_regime in ("bull", "neutral")

    # ══════════════════════════════════════════════════════════════════
    #  Phase 2A: 量化强势轮
    # ══════════════════════════════════════════════════════════════════
    def _run_quant_track(candidates, is_bull_mode):
        ret_values = np.array([c["ret_20d"] for c in candidates])
        rps_pcts = np.array([percentileofscore(ret_values, r, kind='rank') for r in ret_values])
        ret60_values = np.array([c["ret_60d"] for c in candidates])
        rps60_pcts = np.array([percentileofscore(ret60_values, r, kind='rank') for r in ret60_values])

        for i, c in enumerate(candidates):
            rps_pct = rps_pcts[i]
            rps60_pct = rps60_pcts[i]
            score = 0.0
            atr_r = c["atr5"] / max(c["atr20"], 0.001)
            chip_bonus = c.get("chip_concentration", 0) / 100 * 10  # v6 筹码集中度
            # 历史回测无龙虎榜数据，lhb_bonus=0
            lhb_cnt = c.get("lhb_count", 0)
            lhb_net = c.get("lhb_net_buy", 0)
            lhb_bonus = 0
            if lhb_cnt > 0:
                lhb_bonus += min(5, lhb_cnt * 2)
                if lhb_net >= 5:
                    lhb_bonus += 15
                elif lhb_net >= 1:
                    lhb_bonus += 10
                elif lhb_net > 0:
                    lhb_bonus += 5
                elif lhb_net < -1:
                    lhb_bonus -= 5

            if is_bull_mode:
                score += rps_pct * 0.20
                score += rps60_pct * 0.10
                if c["ma20_slope"] > 0:
                    score += 10 + min(5, c["ma20_slope"] * 200)
                if atr_r < 1.0:
                    score += 5 + min(5, (1.0 - atr_r) * 15)
                score += max(0, min(20, (c["near_high"] - 0.6) / 0.4 * 20))
                if c["is_yang_fang"]:
                    score += 10
                ar = c["amount_ratio"]
                if 1.0 <= ar <= 2.0:
                    score += 10
                elif 0.7 <= ar < 1.0:
                    score += (ar - 0.7) / 0.3 * 10
                elif 2.0 < ar <= 3.0:
                    score += (3.0 - ar) / 1.0 * 10
                if atr_r < 0.7:
                    score += 5
                score += chip_bonus  # v6: 0~10
                score += lhb_bonus   # v6: 0~20（历史回测=0）
            else:
                if c["ma20_slope"] > 0:
                    score += 15 + min(10, c["ma20_slope"] * 300)
                if atr_r < 1.0:
                    score += 15 + min(10, (1.0 - atr_r) * 30)
                score += rps_pct * 0.10
                score += rps60_pct * 0.05
                if c["near_high"] > 0.75:
                    score += 10 + min(5, (c["near_high"] - 0.75) / 0.25 * 5)
                elif c["near_high"] > 0.6:
                    score += (c["near_high"] - 0.6) / 0.15 * 10
                if 0.5 <= c["amount_ratio"] <= 1.2:
                    score += 15
                if c["close"] > c["MA20"] > 0:
                    score += 5
                score += chip_bonus * 1.5  # v6: 熊市筹码更重要 0~15
                score += lhb_bonus * 0.8   # v6: 0~16（历史回测=0）

            c["rps20"] = round(rps_pct, 1)
            c["rps60"] = round(rps60_pct, 1)
            c["quant_score"] = round(score, 1)

        sorted_cands = sorted(candidates, key=lambda x: x["quant_score"], reverse=True)
        pct = 0.10 if is_bull_mode else top_pct
        # 稍微放宽 Top N（1.5x），v7 重排序后可能提拔新候选
        n = max(20, min(300, int(len(sorted_cands) * pct * 1.5)))
        top_cands = sorted_cands[:n]

        # ── v7 因子计算（对 Top N 候选）────────────────────────────────
        # 不论 factor_set，都算 v7 字段，便于后续分析相关性
        for c in top_cands:
            try:
                raw = c.get("_df_raw")
                if raw is None or len(raw) < 65:
                    c["quant_score_v7B"] = c["quant_score"]
                    c["quant_score_v7C"] = c["quant_score"]
                    c["quant_score_v8"]  = c["quant_score"]
                    continue
                std_df = _standardize_df(raw.copy())
                if not isinstance(std_df.index, pd.DatetimeIndex):
                    if "date" in std_df.columns:
                        std_df.index = pd.to_datetime(std_df["date"])
                    elif "日期" in std_df.columns:
                        std_df.index = pd.to_datetime(std_df["日期"])
                    else:
                        std_df.index = pd.to_datetime(std_df.index)

                qf = calc_qlib_factors(std_df)
                tf = calc_talib_factors(std_df)
                c["qlib_factors"] = {k: round(float(v), 4) for k, v in qf.items()}
                c["adx"] = float(tf["adx"]) if not np.isnan(tf["adx"]) else None
                c["mfi"] = float(tf["mfi"]) if not np.isnan(tf["mfi"]) else None
                adx_val = c["adx"] if c["adx"] is not None else 22.0
                mfi_val = c["mfi"] if c["mfi"] is not None else 50.0
                c["quant_score_v7B"] = round(
                    compose_quant_score_v7B(qf, c["quant_score"]), 1)
                c["quant_score_v7C"] = round(
                    compose_quant_score_v7C(qf, c["quant_score"],
                                            adx=adx_val, mfi=mfi_val), 1)
                c["quant_score_v8"] = round(
                    compose_quant_score_v8(qf, c["quant_score"],
                                           adx=adx_val, mfi=mfi_val), 1)
                # v10: L2 Tail Risk 因子
                close_arr = std_df["Close"].values.astype(float) \
                    if "Close" in std_df.columns else std_df["close"].values.astype(float)
                l2 = calc_l2_factors(close_arr)
                c["tail_left_5pct_60d"] = (round(l2["tail_left_5pct_60d"], 6)
                                            if l2["tail_left_5pct_60d"] is not None else None)
                c["max_dd_60d"]         = (round(l2["max_dd_60d"], 6)
                                            if l2["max_dd_60d"] is not None else None)
                c["downside_vol_20d"]   = (round(l2["downside_vol_20d"], 6)
                                            if l2["downside_vol_20d"] is not None else None)
                c["quant_score_v10"] = round(
                    compose_quant_score_v10(qf, c["quant_score"],
                                            tail_left=l2["tail_left_5pct_60d"],
                                            max_dd=l2["max_dd_60d"],
                                            downside_vol=l2["downside_vol_20d"]), 1)
            except Exception:
                c["quant_score_v7B"] = c["quant_score"]
                c["quant_score_v7C"] = c["quant_score"]
                c["quant_score_v8"]  = c["quant_score"]
                c["quant_score_v10"] = c["quant_score"]

        # L2 硬过滤（与 data_engine.L1_quant_filter 对齐）— 60 日最大回撤 < 阈值直接排除
        if l2_hard_filter:
            top_cands = [c for c in top_cands
                         if c.get("max_dd_60d") is None
                         or c["max_dd_60d"] >= l2_max_dd_threshold]

        # 根据 factor_set 重排序 Top N
        q_key = {
            "v6": "quant_score",
            "v7B": "quant_score_v7B",
            "v7C": "quant_score_v7C",
            "v8":  "quant_score_v8",
            "v10": "quant_score_v10",
        }.get(factor_set, "quant_score")
        top_cands = sorted(top_cands, key=lambda x: x.get(q_key, 0), reverse=True)
        # 收窄回正常 Top N
        final_n = max(20, min(200, int(len(sorted_cands) * pct)))
        return top_cands[:final_n]

    # ══════════════════════════════════════════════════════════════════
    #  Phase 2B: 形态潜力轮
    # ══════════════════════════════════════════════════════════════════
    def _run_pattern_track(candidates):
        results = []
        excluded = 0
        for c in candidates:
            try:
                raw_df = c.get("_df_raw")
                if raw_df is None or len(raw_df) < 60:
                    continue

                std_df = _standardize_df(raw_df.copy())
                if not isinstance(std_df.index, pd.DatetimeIndex):
                    if "date" in std_df.columns:
                        std_df.index = pd.to_datetime(std_df["date"])
                    elif "日期" in std_df.columns:
                        std_df.index = pd.to_datetime(std_df["日期"])
                    else:
                        std_df.index = pd.to_datetime(std_df.index)

                weekly_df = daily_to_weekly(std_df) if len(std_df) >= 100 else None

                detector = PatternDetector(
                    std_df, df_weekly=weekly_df,
                    pivot_bars_left=5, pivot_bars_right=5,
                    weekly_pivot_bars_left=2, weekly_pivot_bars_right=2,
                    weekly_only=True,  # 与 data_engine 对齐：只看周线 K 评分
                )
                det_result = detector.detect_all()

                c["pattern_score"] = det_result["bullish_score"]
                c["pattern_exclude"] = det_result["bearish_exclude"]
                c["pattern_tags"] = det_result.get("bearish_tags", [])
                c["pattern_list"] = [p["pattern"] for p in det_result.get("patterns", [])]

                # 趋势线突破评分（叠加到 pattern_score）
                try:
                    tl = calc_trendline_score(std_df, df_weekly=weekly_df)
                    tl_score = tl["trendline_score"]
                    c["trendline_score"] = tl_score
                    c["trendline_status"] = tl["trendline_status"]
                    c["trendline_detail"] = tl["trendline_detail"]
                    if tl_score > 0:
                        c["pattern_score"] += tl_score
                except Exception:
                    c["trendline_score"] = 0

                # 长线评分（周线+月线 KDJ/RSI）— 阶段1：仅输出字段，不影响入选
                try:
                    lt = calc_long_term_score(std_df)
                    c["long_term_score"]  = lt["long_term_score"]
                    c["long_term_status"] = lt["long_term_status"]
                    c["long_term_detail"] = lt["long_term_detail"]
                    c["weekly_kdj_k"]  = lt["weekly_kdj_k"]
                    c["weekly_kdj_d"]  = lt["weekly_kdj_d"]
                    c["weekly_rsi"]    = lt["weekly_rsi"]
                    c["monthly_kdj_k"] = lt["monthly_kdj_k"]
                    c["monthly_kdj_d"] = lt["monthly_kdj_d"]
                    c["monthly_rsi"]   = lt["monthly_rsi"]
                except Exception:
                    c["long_term_score"] = 0

                # 徐昂古 XG 信号（软加分）
                c["xg_hit"] = False
                if _bt_cfg.xg_enabled:
                    try:
                        from xang_signal import compute_xg_from_df
                        xg_res = compute_xg_from_df(
                            std_df,
                            vol_ratio=_bt_cfg.xg_vol_ratio,
                            bwl_max=_bt_cfg.xg_bwl_max,
                        )
                        c["xg_hit"] = bool(xg_res.get("xg", False))
                        c["xg_detail"] = xg_res
                        if c["xg_hit"]:
                            c["pattern_score"] = float(c.get("pattern_score", 0)) + _bt_cfg.xg_bonus
                    except Exception:
                        pass

                # Uptrend/Breakout 1h 模型 (与 data_engine 对齐)，默认 enabled=False
                c["uptrend_prob"] = None
                c["uptrend_hit"] = False
                c["breakout_prob"] = None
                c["breakout_hit"] = False
                _need_1h = (getattr(_bt_cfg, "uptrend_enabled", False) or
                            getattr(_bt_cfg, "breakout_enabled", False))
                if _need_1h:
                    try:
                        from pathlib import Path as _Path
                        # BJ 优先于 SH
                        _code = c['code']
                        if _code.startswith(('43','83','87','88','82','920')):
                            ts_code_full = _code + '.BJ'
                        elif _code.startswith(('6','9')):
                            ts_code_full = _code + '.SH'
                        else:
                            ts_code_full = _code + '.SZ'
                        hr_fp = _Path(__file__).parent / 'output' / 'uptrend_samples' / 'hourly' / f"{ts_code_full.replace('.', '_')}.parquet"
                        if hr_fp.exists():
                            import pandas as _pd
                            hr_df = _pd.read_parquet(hr_fp)
                            # 回测必须切到 cutoff_date 之前避免未来数据泄漏
                            hr_df = hr_df[hr_df['trade_time'] <= f"{cutoff_date[:4]}-{cutoff_date[4:6]}-{cutoff_date[6:8]} 23:59:59"]

                            if getattr(_bt_cfg, "uptrend_enabled", False):
                                from uptrend_signal import UptrendPredictor
                                _up = UptrendPredictor.load_default(
                                    str(_Path(__file__).parent / _bt_cfg.uptrend_model_path))
                                p = _up.predict_from_df(hr_df)
                                if p is not None:
                                    c["uptrend_prob"] = round(float(p), 4)
                                    c["uptrend_hit"] = bool(p >= _bt_cfg.uptrend_threshold)
                                    if c["uptrend_hit"] and _bt_cfg.uptrend_bonus > 0:
                                        c["pattern_score"] = float(c.get("pattern_score", 0)) + _bt_cfg.uptrend_bonus

                            if getattr(_bt_cfg, "breakout_enabled", False):
                                from breakout_signal import BreakoutPredictor
                                _bo = BreakoutPredictor.load_default(
                                    str(_Path(__file__).parent / _bt_cfg.breakout_model_path))
                                p = _bo.predict_from_df(hr_df)
                                if p is not None:
                                    c["breakout_prob"] = round(float(p), 4)
                                    c["breakout_hit"] = bool(p >= _bt_cfg.breakout_threshold)
                                    if c["breakout_hit"] and _bt_cfg.breakout_bonus > 0:
                                        c["pattern_score"] = float(c.get("pattern_score", 0)) + _bt_cfg.breakout_bonus
                    except Exception:
                        pass

                if det_result["bearish_exclude"]:
                    excluded += 1
                    continue

                # 有看多形态 或 趋势线突破 或 XG 底部共振 或 Uptrend 命中 或 Breakout 命中 → 进入结果
                if (det_result["bullish_score"] > 0
                    or c.get("trendline_score", 0) > 0
                    or c.get("xg_hit", False)
                    or c.get("uptrend_hit", False)
                    or c.get("breakout_hit", False)):
                    results.append(c)
            except Exception:
                pass
        return results, excluded

    # ── 并行执行 ──
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_quant = executor.submit(_run_quant_track, prefiltered, is_bull)
        future_pattern = executor.submit(_run_pattern_track, prefiltered)
        quant_results = future_quant.result()
        pattern_results, _ = future_pattern.result()

    # ══════════════════════════════════════════════════════════════════
    #  Phase 3: 合并去重 + 综合排序
    # ══════════════════════════════════════════════════════════════════
    merged = {}
    for c in quant_results:
        c["source"] = "quant"
        if "pattern_score" not in c:
            c["pattern_score"] = 0
            c["pattern_exclude"] = False
            c["pattern_tags"] = []
            c["pattern_list"] = []
        merged[c["code"]] = c

    for c in pattern_results:
        code = c["code"]
        if code in merged:
            merged[code]["source"] = "dual"
            merged[code]["pattern_score"] = c.get("pattern_score", 0)
            merged[code]["pattern_exclude"] = c.get("pattern_exclude", False)
            merged[code]["pattern_tags"] = c.get("pattern_tags", [])
            merged[code]["pattern_list"] = c.get("pattern_list", [])
            merged[code]["xg_hit"] = c.get("xg_hit", False)
            if "xg_detail" in c:
                merged[code]["xg_detail"] = c["xg_detail"]
            if "trendline_score" in c:
                merged[code]["trendline_score"] = c["trendline_score"]
        else:
            if "quant_score" not in c:
                c["quant_score"] = 0
                c["rps20"] = 0
                c["rps60"] = 0
            c["source"] = "pattern"
            merged[code] = c

    # 排除被形态轮标记为看空的
    for code in list(merged.keys()):
        if merged[code].get("pattern_exclude", False):
            del merged[code]

    top_results = list(merged.values())
    if top_results:
        # v9_ml: 在合并后再算（需要 pattern_score / kdj 等形态轮字段）
        if factor_set == "v9_ml":
            from factor_lib import compose_quant_score_v9_ml
            for c in top_results:
                feats = {}
                qf = c.get("qlib_factors", {}) or {}
                for k, v in qf.items():
                    feats[f"qlib_{k}"] = v
                for k in ("pattern_score", "trendline_score", "long_term_score",
                          "weekly_kdj_k", "weekly_kdj_d", "weekly_rsi",
                          "monthly_kdj_k", "monthly_kdj_d", "monthly_rsi",
                          "adx", "mfi"):
                    feats[k] = c.get(k, 0) or 0
                try:
                    c["quant_score_v9_ml"] = round(compose_quant_score_v9_ml(feats), 2)
                except Exception:
                    c["quant_score_v9_ml"] = c.get("quant_score", 0)

        # 根据 factor_set 选择 quant_score 源
        q_key = {
            "v6": "quant_score",
            "v7B": "quant_score_v7B",
            "v7C": "quant_score_v7C",
            "v8":  "quant_score_v8",
            "v9_ml": "quant_score_v9_ml",
            "v10": "quant_score_v10",
        }.get(factor_set, "quant_score")
        max_quant = max(c.get(q_key, 0) for c in top_results) or 1
        for c in top_results:
            qs = c.get(q_key, 0) / max_quant * 100
            ps = c.get("pattern_score", 0)
            ps_norm = min(100, ps * 100 / 70) if ps > 0 else 0
            c["score"] = round(qs * 0.6 + ps_norm * 0.4, 1)
            if c.get("source") == "dual":
                c["score"] = round(c["score"] + 10, 1)
            c["market_regime"] = market_regime
            c["factor_set"] = factor_set

        # 市值分桶权重 (mv_mode='soft' 时按 V3_60m 5y 命中率分桶加权)
        if _effective_mv_mode == "soft" and _mv_map_bt:
            for c in top_results:
                mv = _mv_map_bt.get(c["code"], 0)
                if mv > 0:
                    for lo, hi, w in _bt_cfg.mv_bin_weights:
                        if lo <= mv < hi:
                            c["score"] = round(c["score"] * w, 1)
                            c["mv_bin_weight"] = w
                            c["total_mv"] = mv
                            break

        top_results.sort(key=lambda x: x["score"], reverse=True)
        final_n = max(20, min(200, int(len(prefiltered) * (0.10 if is_bull else top_pct))))

        # B 方案：XG 预留席位 — 排序前先记录 XG=True 候选，截断后补回
        all_candidates = top_results
        truncated = top_results[:final_n]
        in_top_codes = {c["code"] for c in truncated}
        xg_supplement = [c for c in all_candidates
                         if c.get("xg_hit", False) and c["code"] not in in_top_codes]
        top_results = truncated + xg_supplement

    # 清理内部字段
    for c in top_results:
        c.pop("_df_raw", None)

    return top_results


# ═══════════════════════════════════════════════════════════════════════════
#  L2 缠论结构确认 + 综合评分 Top30（融合版 v3）
# ═══════════════════════════════════════════════════════════════════════════

# 缠论库初始化（模块级，只加载一次）
_chan_available = False
try:
    import sys as _sys
    _chan_dir = str(BASE_DIR / "chan")
    if _chan_dir not in _sys.path:
        _sys.path.insert(0, _chan_dir)
    from chan.Chan import CChan
    from chan.ChanConfig import CChanConfig
    from chan.Common.CEnum import AUTYPE, BSP_TYPE, DATA_SRC, KL_TYPE, DATA_FIELD
    from chan.Common.CTime import CTime
    from chan.KLine.KLine_Unit import CKLine_Unit
    from chan.Common.func_util import str2float
    _chan_available = True
except Exception as _e:
    print(f"  [警告] 缠论库加载失败: {_e}，L2缠论将不可用")

# 通道反转指标初始化
_cr_available = False
try:
    _cr_dir = str(Path("D:/BaiduSyncdisk/aicoding/stockagent-analysis/src"))
    if _cr_dir not in sys.path:
        sys.path.insert(0, _cr_dir)
    from stockagent_analysis.channel_reversal import compute_channel, detect_phases
    _cr_available = True
except Exception as _e:
    print(f"  [警告] 通道反转指标加载失败: {_e}，L2将不含channel_reversal")


def _run_chan_analysis(df300: pd.DataFrame, code: str) -> Dict:
    """
    对单只股票运行缠论分析，返回买卖点信息。
    返回: {"has_buy": bool, "has_sell": bool, "buy_types": list, "detail": str}
    """
    result = {"has_buy": False, "has_sell": False, "buy_types": [], "detail": ""}

    if not _chan_available or df300 is None or len(df300) < 60:
        return result

    try:
        # 构造K线数据
        c_col = "close" if "close" in df300.columns else ("收盘" if "收盘" in df300.columns else None)
        o_col = "open"  if "open"  in df300.columns else ("开盘" if "开盘" in df300.columns else None)
        h_col = "high"  if "high"  in df300.columns else ("最高" if "最高" in df300.columns else None)
        l_col = "low"   if "low"   in df300.columns else ("最低" if "最低" in df300.columns else None)
        v_col = "volume" if "volume" in df300.columns else (
                "vol" if "vol" in df300.columns else (
                "成交量" if "成交量" in df300.columns else None))

        if not all([c_col, o_col, h_col, l_col]):
            return result

        df_kline = df300.tail(250)
        klu_list = []

        for idx in range(len(df_kline)):
            row = df_kline.iloc[idx]
            # 获取日期
            date_idx = df_kline.index[idx]
            if hasattr(date_idx, 'strftime'):
                date_val = date_idx.strftime("%Y-%m-%d")
            else:
                date_val = str(date_idx)[:10]
            if len(date_val) != 10:
                continue
            year, month, day = int(date_val[:4]), int(date_val[5:7]), int(date_val[8:10])

            o = str2float(row.get(o_col, 0))
            h = str2float(row.get(h_col, 0))
            l = str2float(row.get(l_col, 0))
            c = str2float(row.get(c_col, 0))
            h = max(o, c, h)
            l = min(o, c, l)

            item = {
                DATA_FIELD.FIELD_TIME: CTime(year, month, day, 0, 0, auto=False),
                DATA_FIELD.FIELD_OPEN: o,
                DATA_FIELD.FIELD_HIGH: h,
                DATA_FIELD.FIELD_LOW: l,
                DATA_FIELD.FIELD_CLOSE: c,
            }
            if v_col:
                vol_val = row.get(v_col, None)
                if vol_val is not None:
                    item[DATA_FIELD.FIELD_VOLUME] = str2float(vol_val)
            klu = CKLine_Unit(item)
            klu_list.append(klu)

        if len(klu_list) < 30:
            return result

        # 创建缠论实例
        config = CChanConfig()
        config.trigger_step = True
        config.print_warning = False
        config.print_err_time = False
        ch = CChan(
            code=code,
            begin_time=None,
            end_time=None,
            data_src=DATA_SRC.BAO_STOCK,
            lv_list=[KL_TYPE.K_DAY],
            config=config,
            autype=AUTYPE.QFQ,
        )
        ch.trigger_load({KL_TYPE.K_DAY: klu_list})

        # 获取买卖点（最近5个）
        bsp_list = ch.get_latest_bsp(number=5)
        details = []
        for bsp in bsp_list:
            for bt in bsp.type:
                if bsp.is_buy:
                    result["has_buy"] = True
                    result["buy_types"].append(bt)
                    details.append(f"买({bt.value})")
                else:
                    result["has_sell"] = True
                    details.append(f"卖({bt.value})")
        result["detail"] = ";".join(details)

    except Exception:
        pass

    return result


def _run_channel_reversal(df300: pd.DataFrame) -> Dict:
    """
    对单只股票运行通道反转分析。
    返回: {"cr_score": float, "phase": str, "phase_days": int, "is_bearish": bool}
    """
    result = {"cr_score": 0, "phase": "", "phase_days": 0, "is_bearish": False}
    if not _cr_available or df300 is None or len(df300) < 160:
        return result
    try:
        # 标准化列名
        col_map = {
            "收盘": "close", "开盘": "open", "最高": "high",
            "最低": "low", "成交量": "volume",
        }
        df = df300.rename(columns={k: v for k, v in col_map.items() if k in df300.columns}).copy()
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = compute_channel(df)
        df = detect_phases(df)

        last = df.iloc[-1]
        phase = str(last.get("phase", ""))
        cr_score = float(last.get("cr_score", 0))
        phase_days = int(last.get("phase_days", 0))

        result["cr_score"] = cr_score
        result["phase"] = phase
        result["phase_days"] = phase_days

        # 看空阶段标记（用于风控过滤器）
        # Phase 0D=空头区间, 3A=弱反弹(大概率破新低)
        if phase in ("0D", "3A"):
            result["is_bearish"] = True

    except Exception:
        pass
    return result


def _risk_filter(chan_result: Dict, cr_result: Dict,
                 close_arr: np.ndarray, vol_arr: np.ndarray) -> Optional[str]:
    """
    看空风控过滤器（仅极端条件）：返回拒绝原因字符串，None表示通过。

    规则（仅保留最极端的否决）：
      1. 缠论卖点（无买点时）一票否决
      2. 连续5日下跌 → 否决
      3. 当日跌幅>7% → 否决

    注：通道空头阶段(0D/3A)不否决 — 对蓄势策略来说，
        通道下半区恰是低位蓄势区，否决会排除好股票。
    """
    # 1. 缠论卖点否决
    if chan_result["has_sell"] and not chan_result["has_buy"]:
        return "缠论卖点"

    # 2. 连续5日下跌
    n = len(close_arr)
    if n >= 6:
        drops = sum(1 for i in range(-5, 0) if close_arr[i] < close_arr[i - 1])
        if drops >= 5:
            return "连续5日下跌"

    # 3. 当日暴跌>7%
    if n >= 2 and close_arr[-2] > 0:
        day_ret = (close_arr[-1] - close_arr[-2]) / close_arr[-2]
        if day_ret < -0.07:
            return "当日暴跌"

    return None  # 通过


def l2_score_and_rank(cache: TdxCache, l1_candidates: List[Dict],
                      cutoff_date: str, top_pct: float = 0.05) -> List[Dict]:
    """
    L2 v5 综合评分：继承 L1 的 quant_score + pattern_score，
    叠加 L2 独有的长期指标（MACD/EMA60/300日上下文）+ 风控。

      L2 总分 =
        L1 quant_score 归一化 × 0.40
      + L1 pattern_score 归一化 × 0.30
      + L2 健康分 × 0.20
      + L2 量能确认分 × 0.10
      + 双轮共识(source=dual) +5
    """
    market_regime = l1_candidates[0].get("market_regime", "bull") if l1_candidates else "bull"
    is_bull = market_regime in ("bull", "neutral")
    scored = []

    # 归一化基准
    max_quant = max((c.get("quant_score", 0) for c in l1_candidates), default=1) or 1
    max_pattern = max((c.get("pattern_score", 0) for c in l1_candidates), default=1) or 1

    for item in l1_candidates:
        code = item["code"]

        # ── 获取300根K线 ──
        df300 = cache.get_bars(code, cutoff_date, days=300)
        if df300 is None or len(df300) < 60:
            continue
        c_col = "close" if "close" in df300.columns else ("收盘" if "收盘" in df300.columns else None)
        o_col = "open"  if "open"  in df300.columns else ("开盘" if "开盘" in df300.columns else None)
        v_col = "volume" if "volume" in df300.columns else (
                "vol" if "vol" in df300.columns else (
                "成交量" if "成交量" in df300.columns else None))
        if not all([c_col, o_col]):
            continue

        close300 = df300[c_col].astype(float)
        close_v  = close300.values
        n300 = len(close300)

        # ── 轻量风控 ──
        if n300 >= 6:
            drops = sum(1 for i in range(-5, 0) if close_v[i] < close_v[i - 1])
            if drops >= 5:
                continue
        if n300 >= 2 and close_v[-2] > 0:
            if (close_v[-1] - close_v[-2]) / close_v[-2] < -0.07:
                continue

        # ═══════ L2 健康分（0~100）═══════
        health_score = 0

        # MACD
        ema12 = close300.ewm(span=12, adjust=False).mean()
        ema26 = close300.ewm(span=26, adjust=False).mean()
        dif = ema12 - ema26
        dea = dif.ewm(span=9, adjust=False).mean()
        if dif.iloc[-1] > dea.iloc[-1]:
            health_score += 20
            if dif.iloc[-1] > 0:
                health_score += 10

        # EMA60 趋势
        if n300 >= 60:
            ema60_s = close300.ewm(span=60, adjust=False).mean()
            ema60 = ema60_s.iloc[-1]
            if close_v[-1] > ema60:
                health_score += 15
            if n300 >= 71:
                if ema60 > ema60_s.iloc[-11]:
                    health_score += 15

        # MA60 支撑
        if n300 >= 60:
            ma60_val = float(np.mean(close_v[-60:]))
            if close_v[-1] > ma60_val * 0.95:
                health_score += 15

        # 接近百日新高
        if n300 >= 100:
            high_100 = float(np.max(close_v[-100:]))
            if close_v[-1] >= high_100 * 0.95:
                health_score += 25

        health_score = min(health_score, 100)

        # ═══════ L2 量能确认分（0~100）═══════
        vol300 = df300[v_col].astype(float).values if v_col else None
        vol_score = 0
        if vol300 is not None and n300 >= 20:
            vol_ma5  = np.mean(vol300[-5:])
            vol_ma20 = np.mean(vol300[-20:])
            if vol_ma5 < vol_ma20 * 0.8:
                vol_score += 40
            elif vol_ma5 < vol_ma20:
                vol_score += 20

            if len(vol300) >= 5:
                vol_std = np.std(vol300[-5:])
                vol_mean = np.mean(vol300[-5:])
                vol_cv = vol_std / max(vol_mean, 1)
                vol_score += max(0, min(30, (1.0 - vol_cv) * 40))

            open300 = df300[o_col].astype(float).values
            if close_v[-1] > open300[-1] and vol300[-1] < vol_ma20 * 1.5:
                vol_score += 30
        vol_score = min(vol_score, 100)

        # ═══════ 综合评分 ═══════
        quant_norm = item.get("quant_score", 0) / max_quant * 100
        pattern_norm = (item.get("pattern_score", 0) / max_pattern * 100) if max_pattern > 0 else 0

        total = (quant_norm * 0.40
                 + pattern_norm * 0.30
                 + health_score * 0.20
                 + vol_score * 0.10)

        if item.get("source") == "dual":
            total += 5

        scored.append({
            "code":       code,
            "close":      item["close"],
            "total_score": round(total, 1),
            "l2_quant_norm": round(quant_norm, 1),
            "l2_pattern_norm": round(pattern_norm, 1),
            "l2_health": round(health_score, 1),
            "l2_vol": round(vol_score, 1),
            "pattern_score": item.get("pattern_score", 0),
            "pattern_list": item.get("pattern_list", []),
            "source": item.get("source", "?"),
            "rps_20d":    item.get("rps_20d", 0),
            "vol_ratio":  item.get("vol_ratio", 0),
            "market_regime": market_regime,
        })

    scored.sort(key=lambda x: -x["total_score"])
    pct = 0.15 if is_bull else top_pct
    top_n = max(5, min(30, int(len(scored) * pct)))
    return scored[:top_n]


# ═══════════════════════════════════════════════════════════════════════════
#  业绩评估
# ═══════════════════════════════════════════════════════════════════════════

def _trading_day_offset(base_date: str, n_trading_days: int) -> str:
    """粗略估算 T+N 交易日对应的自然日（1交易日≈1.4自然日）"""
    dt = datetime.strptime(base_date, "%Y%m%d")
    natural = int(n_trading_days * 1.4) + 2
    return (dt + timedelta(days=natural)).strftime("%Y%m%d")


def measure_performance_tdx(cache: 'TdxCache', codes: List[str], rec_date: str,
                            rec_prices: Dict[str, float]) -> Dict:
    """
    用 TDX 缓存数据测量 T+3/T+5/T+8/T+20/T+60 收益率（纯内存查表，秒级完成）。
    """
    today_str = datetime.now().strftime("%Y%m%d")
    perf = {"rec_date": rec_date, "stocks": []}

    for code in codes:
        rec_close = rec_prices.get(code)
        if not rec_close or rec_close <= 0:
            continue

        # 获取该股票完整数据（从缓存，不过滤日期）
        full_df = cache._data.get(code)
        if full_df is None or len(full_df) == 0:
            continue

        # 标准化日期列
        c_col = "close" if "close" in full_df.columns else ("收盘" if "收盘" in full_df.columns else None)
        if c_col is None:
            continue
        if 'date' in full_df.columns:
            dates = pd.to_datetime(full_df['date']).dt.strftime('%Y%m%d').values
        else:
            dates = pd.Series(full_df.index).apply(
                lambda x: pd.to_datetime(x).strftime('%Y%m%d')).values
        closes = full_df[c_col].astype(float).values

        entry = {"code": code, "rec_close": rec_close}
        for period in EVAL_PERIODS:
            tgt = _trading_day_offset(rec_date, period)
            if tgt > today_str:
                entry[f"return_t{period}"] = None
                continue
            # 找 >= tgt 的第一个交易日
            idx = np.searchsorted(dates, tgt, side='left')
            if idx < len(dates):
                p = float(closes[idx])
                if p > 0:
                    entry[f"return_t{period}"] = round((p - rec_close) / rec_close * 100, 2)
                else:
                    entry[f"return_t{period}"] = None
            else:
                entry[f"return_t{period}"] = None
        perf["stocks"].append(entry)

    # 汇总
    for period in EVAL_PERIODS:
        rets = [s[f"return_t{period}"] for s in perf["stocks"]
                if s.get(f"return_t{period}") is not None]
        if rets:
            wins = [r for r in rets if r > 0]
            perf[f"summary_t{period}"] = {
                "n":          len(rets),
                "win_rate":   round(len(wins) / len(rets) * 100, 1),
                "avg_return": round(sum(rets) / len(rets), 2),
                "max_gain":   round(max(rets), 2),
                "max_loss":   round(min(rets), 2),
            }

    return perf


# ═══════════════════════════════════════════════════════════════════════════
#  主回测引擎
# ═══════════════════════════════════════════════════════════════════════════

class HistoricalBacktest:
    """
    历史回测引擎：在过去 N 个月的每周一/三/五运行 L1+L2，
    评估后续 T+3/T+5/T+8/T+20/T+60 表现，生成管线改进建议。
    """

    def __init__(self, months: int = 12, verbose: bool = True, sample: int = 0,
                 factor_set: str = "v6", dates_from: str = "", mv_mode: str = "",
                 l2_hard_filter: bool = False, l2_max_dd_threshold: float = -0.25):
        self.months  = months
        self.verbose = verbose
        self.sample  = sample
        self.factor_set = factor_set
        self.dates_from = dates_from
        self.mv_mode = mv_mode  # ""=用 config 默认；"soft"/"hard"=覆盖 (用于 A/B)
        self.l2_hard_filter = l2_hard_filter
        self.l2_max_dd_threshold = l2_max_dd_threshold
        self.results_path = results_path_for(factor_set, mv_mode, l2_hard_filter)
        self.checkpoint_path = checkpoint_path_for(factor_set, mv_mode, l2_hard_filter)
        self._de     = None
        self._cache  = None
        self._codes  = []

    # ── 初始化 ──────────────────────────────────────────────────────────

    def _init_engine(self):
        """初始化 DataEngine 和 TDX 缓存"""
        from dotenv import load_dotenv
        load_dotenv(BASE_DIR / ".env")

        from data_engine import DataEngine
        tdx_dir = os.getenv("TDX_DIR", "d:/tdx")
        self._de = DataEngine(
            tushare_token=os.getenv("TUSHARE_TOKEN", ""),
            tdx_dir=tdx_dir,
        )
        if self._de._tdx is None:
            raise RuntimeError("TDX 未连接，请检查 TDX_DIR 配置")

        # 加载股票代码列表
        sl_path = BASE_DIR / "output" / "stock_list.json"
        if sl_path.exists():
            sl = json.loads(sl_path.read_text(encoding="utf-8"))
            self._codes = list(sl.get("data", {}).keys())
        else:
            # 回退：生成代码范围
            codes = []
            for c in range(600000, 602000): codes.append(f"{c:06d}")
            for c in range(688000, 688300): codes.append(f"{c:06d}")
            for c in range(1, 2000):        codes.append(f"{c:06d}")
            for c in range(300001, 302000): codes.append(f"{c:06d}")
            self._codes = codes

        # 限制最多5000只，末尾部分通常是问题代码
        self._codes = self._codes[:5000]
        print(f"  [引擎] 股票代码: {len(self._codes)} 只（上限5000）")

        # 预加载 TDX 数据
        self._cache = TdxCache(self._de)
        self._cache.preload(self._codes, verbose=self.verbose)

    # ── 单日运行 ────────────────────────────────────────────────────────

    def run_date(self, cutoff_date: str) -> Dict:
        """
        在 cutoff_date 运行 L1 + L2，返回选股结果（不含未来数据）。
        cutoff_date 是该交易日的收盘时间点。
        """
        t0 = time.time()

        # 阶段1: 市场择时元信息（基于上证指数）
        try:
            from market_regime import classify_market_regime
            regime = classify_market_regime(self._cache._de._tdx, cutoff_date)
            index_regime      = regime.regime
            index_regime_reason = regime.reason
            index_indicators  = regime.indicators
        except Exception as e:
            index_regime = "震荡"
            index_regime_reason = f"error: {e}"
            index_indicators = {}

        # L1
        l1 = l1_filter_at_date(self._cache, self._codes, cutoff_date,
                               factor_set=self.factor_set,
                               mv_mode_override=self.mv_mode,
                               l2_hard_filter=self.l2_hard_filter,
                               l2_max_dd_threshold=self.l2_max_dd_threshold)

        # L2（P1改进：综合评分 + Top30 排名）
        l2 = l2_score_and_rank(self._cache, l1, cutoff_date)

        elapsed = time.time() - t0

        # 记录推荐日收盘价（作为后续绩效评估的买入价）
        rec_prices_l1 = {item["code"]: item["close"] for item in l1}
        rec_prices_l2 = {item["code"]: item["close"] for item in l2}

        # 保存候选股关键评分字段（用于阶段2相关性分析）
        detail_fields = [
            "quant_score", "quant_score_v7B", "quant_score_v7C", "quant_score_v8",
            "quant_score_v9_ml",
            "pattern_score", "trendline_score",
            "long_term_score", "long_term_status",
            "weekly_kdj_k", "weekly_kdj_d", "weekly_rsi",
            "monthly_kdj_k", "monthly_kdj_d", "monthly_rsi",
            "qlib_factors", "adx", "mfi",
            "source",
            "xg_hit",            # 徐昂古信号命中标记
        ]
        l1_details = {
            item["code"]: {k: item.get(k) for k in detail_fields if k in item}
            for item in l1
        }
        # 记录 XG 加分值（用于 P3 敏感性离线反推 pattern_score_raw）
        try:
            from config import load_config as _lc
            _xg_bonus_used = _lc().xg_bonus
        except Exception:
            _xg_bonus_used = 0.0

        # L1 数量风险标记（阶段1：仅标记不干预）
        over_selection = len(l1) > 150

        result = {
            "cutoff_date": cutoff_date,
            "weekday":     datetime.strptime(cutoff_date, "%Y%m%d").strftime("%A"),
            "l1_count":    len(l1),
            "l2_count":    len(l2),
            "l1_codes":    [i["code"] for i in l1],
            "l2_codes":    [i["code"] for i in l2],
            "l1_details":  l1_details,
            "xg_bonus_used": _xg_bonus_used,
            "rec_prices_l1": rec_prices_l1,
            "rec_prices_l2": rec_prices_l2,
            "scan_seconds": round(elapsed, 1),
            "perf_l1":  None,  # 填充于 evaluate() 阶段
            "perf_l2":  None,
            # 阶段1 市场择时元信息
            "index_regime":        index_regime,
            "index_regime_reason": index_regime_reason,
            "index_indicators":    index_indicators,
            "over_selection":      over_selection,
        }

        if self.verbose:
            flag = f" [⚠{index_regime}|数量{len(l1)}{'!' if over_selection else ''}]"
            print(f"  [{cutoff_date}] L1={len(l1)} L2={len(l2)}  ({elapsed:.1f}s){flag}")

        return result

    # ── 绩效评估阶段 ────────────────────────────────────────────────────

    def evaluate(self, result: Dict) -> Dict:
        """对已保存的选股结果补充 T+3/T+5/T+8/T+20/T+60 绩效（用 TDX 缓存，秒级完成）"""
        today_str = datetime.now().strftime("%Y%m%d")
        tgt_t3 = _trading_day_offset(result["cutoff_date"], 3)
        if tgt_t3 > today_str:
            return result  # T+3 尚未到期，跳过

        if result["l1_codes"]:
            result["perf_l1"] = measure_performance_tdx(
                self._cache, result["l1_codes"], result["cutoff_date"],
                result["rec_prices_l1"]
            )
        if result["l2_codes"]:
            result["perf_l2"] = measure_performance_tdx(
                self._cache, result["l2_codes"], result["cutoff_date"],
                result["rec_prices_l2"]
            )
        return result

    # ── 完整回测流程 ────────────────────────────────────────────────────

    def run(self) -> List[Dict]:
        """
        全量历史回测：
        1. 生成交易日历
        2. 预加载 TDX 数据
        3. 逐日运行 L1+L2 扫描
        4. 评估可评估日期的绩效
        5. 保存结果
        """
        print(f"\n{'='*65}")
        print(f"  历史回测 — 过去 {self.months} 个月")
        print(f"  Factor Set: {self.factor_set}  Results: {self.results_path.name}")
        print(f"  数据层：TDX 本地（point-in-time，无未来泄露）")
        print(f"  L1=蓄势预过滤(RPS中位+ATR收窄+MA多头)  L2=缠论买点确认+Top30")
        print(f"{'='*65}\n")

        # 初始化
        print("[步骤1] 初始化引擎…")
        self._init_engine()

        # 交易日历
        print("\n[步骤2] 生成交易日历…")
        if self.dates_from:
            src = results_path_for(self.dates_from)
            if not src.exists():
                raise RuntimeError(f"dates_from={self.dates_from} 不存在: {src}")
            raw = json.loads(src.read_text(encoding="utf-8"))
            dates = sorted({r["cutoff_date"] for r in raw})
            mode = f"复用 {self.dates_from} 日期集"
            print(f"  共 {len(dates)} 个回测日期（{mode}）")
        else:
            dates = get_trading_calendar(self.months, sample=self.sample)
            mode = f"随机抽样 {self.sample} 个" if self.sample > 0 else "周一/三/五"
            print(f"  共 {len(dates)} 个回测日期（{mode}）")

        # 加载已有结果（增量模式：跳过已经扫描过的日期）
        existing = {}
        if self.results_path.exists():
            try:
                raw = json.loads(self.results_path.read_text(encoding="utf-8"))
                existing = {r["cutoff_date"]: r for r in raw}
                print(f"  已有 {len(existing)} 条缓存，跳过重复扫描")
            except Exception:
                pass

        # 加载 checkpoint（记录已完成日期，用于断点续传）
        completed_dates = set()
        if self.checkpoint_path.exists():
            try:
                ck = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                completed_dates = set(ck.get("completed_dates", []))
                print(f"  [checkpoint] 已完成 {len(completed_dates)} 日")
            except Exception:
                pass

        # 逐日扫描
        print(f"\n[步骤3] 逐日 L1+L2 扫描…")
        results = []
        new_count = 0
        for d in dates:
            if d in existing:
                results.append(existing[d])
                continue
            r = self.run_date(d)
            results.append(r)
            existing[d] = r
            new_count += 1
            # 每10个日期保存一次中间结果
            if new_count % 10 == 0:
                self._save(list(existing.values()))

        print(f"  扫描完成：新增 {new_count} 个日期")

        # 绩效评估
        _period_str = "/".join(f"T+{p}" for p in EVAL_PERIODS)
        print(f"\n[步骤4] 获取 {_period_str} 收盘价…")
        evaluated = 0
        for r in results:
            # 需要重新评估：从未评估，或旧结果缺少新增周期（如 T+20/T+60）
            needs_eval = False
            if r.get("perf_l1") is None:
                needs_eval = True
            elif r.get("perf_l1", {}).get("stocks"):
                sample = r["perf_l1"]["stocks"][0]
                if any(f"return_t{p}" not in sample for p in EVAL_PERIODS):
                    needs_eval = True
            if needs_eval and r.get("l1_codes"):
                r = self.evaluate(r)
                existing[r["cutoff_date"]] = r
                evaluated += 1
                if evaluated % 5 == 0:
                    print(f"  已评估 {evaluated} 个日期…")
                    self._save(list(existing.values()))
        print(f"  绩效评估完成：{evaluated} 个日期")

        # 保存
        self._save(list(existing.values()))
        print(f"\n  结果已保存: {self.results_path}")

        return list(existing.values())

    def _save(self, results: List[Dict]):
        """保存回测结果（剔除 df 字段，写临时文件再重命名避免锁冲突）"""
        safe = []
        for r in results:
            safe.append({k: v for k, v in r.items() if k not in ("df",)})
        tmp = self.results_path.with_suffix(".tmp")
        try:
            tmp.write_text(
                json.dumps(safe, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8"
            )
            # 重命名（原子操作），如果目标被锁则重试
            for _ in range(3):
                try:
                    if self.results_path.exists():
                        self.results_path.unlink()
                    tmp.rename(self.results_path)
                    break
                except PermissionError:
                    import time as _t; _t.sleep(1)
        except Exception as e:
            print(f"  [保存] 写入失败: {e}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════
#  统计与报告生成
# ═══════════════════════════════════════════════════════════════════════════

def _collect_returns(results: List[Dict], layer: str,
                     period: int) -> List[float]:
    """收集指定层（l1/l2）指定周期（3/5/8）的所有收益率样本"""
    rets = []
    for r in results:
        perf = r.get(f"perf_{layer}")
        if not perf:
            continue
        s = perf.get(f"summary_t{period}")
        if not s:
            continue
        # 展开到个股维度（防止样本量被日期数压缩）
        for stk in perf.get("stocks", []):
            v = stk.get(f"return_t{period}")
            if v is not None:
                rets.append(v)
    return rets


def _win_rate(rets: List[float]) -> float:
    if not rets:
        return 0.0
    return round(len([r for r in rets if r > 0]) / len(rets) * 100, 1)


def _avg(rets: List[float]) -> float:
    return round(sum(rets) / len(rets), 2) if rets else 0.0


def compute_stats(results: List[Dict]) -> Dict:
    """计算回测统计摘要"""
    evaluated = [r for r in results
                 if r.get("perf_l1") and r["perf_l1"].get("summary_t5")]
    total_dates = len(results)

    stats = {
        "total_dates":     total_dates,
        "evaluated_dates": len(evaluated),
        "date_range":      (min(r["cutoff_date"] for r in results),
                            max(r["cutoff_date"] for r in results)) if results else ("", ""),
    }

    for layer in ("l1", "l2"):
        layer_stats = {}
        for period in EVAL_PERIODS:
            rets = _collect_returns(evaluated, layer, period)
            layer_stats[f"t{period}"] = {
                "n":          len(rets),
                "win_rate":   _win_rate(rets),
                "avg_return": _avg(rets),
                "max_gain":   round(max(rets), 2) if rets else 0,
                "max_loss":   round(min(rets), 2) if rets else 0,
            }

        # 每日平均入选数
        counts = [r[f"{layer}_count"] for r in results if r.get(f"{layer}_count") is not None]
        layer_stats["avg_selection_count"] = round(sum(counts) / len(counts), 1) if counts else 0

        # 按星期分析
        by_wd: Dict[str, List[float]] = defaultdict(list)
        for r in evaluated:
            wd = r.get("weekday", "")
            perf = r.get(f"perf_{layer}")
            if perf:
                for stk in perf.get("stocks", []):
                    v = stk.get("return_t5")
                    if v is not None:
                        by_wd[wd].append(v)
        layer_stats["by_weekday_t5"] = {
            wd: {"win_rate": _win_rate(v), "avg": _avg(v), "n": len(v)}
            for wd, v in by_wd.items()
        }

        stats[layer] = layer_stats

    # L2 是否在 L1 基础上提升了质量
    if stats.get("l1") and stats.get("l2"):
        l1_wr = stats["l1"]["t5"]["win_rate"]
        l2_wr = stats["l2"]["t5"]["win_rate"]
        stats["l2_vs_l1_t5_winrate_delta"] = round(l2_wr - l1_wr, 1)
        l1_avg = stats["l1"]["t5"]["avg_return"]
        l2_avg = stats["l2"]["t5"]["avg_return"]
        stats["l2_vs_l1_t5_return_delta"] = round(l2_avg - l1_avg, 2)

    return stats


def generate_report(results: List[Dict]) -> str:
    """生成 Markdown 报告 + 改进建议"""
    stats = compute_stats(results)

    lines = [
        "# 历史回测报告",
        f"\n> 回测区间：{stats['date_range'][0]} ~ {stats['date_range'][1]}",
        f"> 回测日期数：{stats['total_dates']}（已完成评估：{stats['evaluated_dates']}）",
        f"> 数据层：TDX 本地日线，point-in-time；PE/市值过滤已跳过（无历史快照）",
        f"> 管线A（LLM辩论）：未纳入历史回测（LLM 无法复现历史时点信息认知）\n",
    ]

    for layer_key, layer_name in [("l1", "管线B — L1 量化过滤"), ("l2", "管线B — L2 形态过滤")]:
        ls = stats.get(layer_key, {})
        lines.append(f"## {layer_name}")
        lines.append(f"\n**平均每日入选数**：{ls.get('avg_selection_count', 0)} 只\n")
        lines.append("| 评估周期 | 样本数 | 胜率 | 平均收益 | 最大盈 | 最大亏 |")
        lines.append("|---------|--------|------|---------|--------|--------|")
        for p in EVAL_PERIODS:
            s = ls.get(f"t{p}", {})
            lines.append(
                f"| T+{p} | {s.get('n',0)} | {s.get('win_rate',0)}% "
                f"| {s.get('avg_return',0):+.2f}% "
                f"| {s.get('max_gain',0):+.2f}% "
                f"| {s.get('max_loss',0):+.2f}% |"
            )
        # 星期分析
        by_wd = ls.get("by_weekday_t5", {})
        if by_wd:
            lines.append("\n**T+5 按星期分解**\n")
            lines.append("| 星期 | 样本数 | 胜率 | 均收益 |")
            lines.append("|------|--------|------|--------|")
            for wd in ("Monday", "Wednesday", "Friday"):
                d = by_wd.get(wd, {})
                cn = {"Monday": "周一", "Wednesday": "周三", "Friday": "周五"}.get(wd, wd)
                lines.append(
                    f"| {cn} | {d.get('n',0)} | {d.get('win_rate',0)}% | {d.get('avg',0):+.2f}% |"
                )
        lines.append("")

    # L2 vs L1
    d_wr  = stats.get("l2_vs_l1_t5_winrate_delta", 0)
    d_ret = stats.get("l2_vs_l1_t5_return_delta", 0)
    lines.append("## L2 过滤层有效性")
    lines.append(f"\nT+5 胜率变化：L1 → L2 = **{d_wr:+.1f}pp**")
    lines.append(f"T+5 均收益变化：L1 → L2 = **{d_ret:+.2f}%**")
    if d_wr > 5:
        lines.append("\n→ L2 过滤有效：胜率显著提升，建议保留并强化")
    elif d_wr > 0:
        lines.append("\n→ L2 过滤轻微正效果，可尝试放宽或改进条件")
    elif d_wr < -5:
        lines.append("\n→ L2 过滤产生负效果：筛掉了更多好股，建议检查代理信号是否匹配真实缠论买点")
    else:
        lines.append("\n→ L2 过滤效果中性，可考虑改用完整缠论（300根K线）替代代理信号")

    lines.append("\n---\n")

    # ── 改进建议 ──────────────────────────────────────────────────────
    lines.append("## 改进建议\n")

    l1_t5 = stats.get("l1", {}).get("t5", {})
    l1_wr = l1_t5.get("win_rate", 0)
    l1_avg = l1_t5.get("avg_return", 0)
    l2_t5 = stats.get("l2", {}).get("t5", {})
    l2_wr = l2_t5.get("win_rate", 0)
    avg_l1_count = stats.get("l1", {}).get("avg_selection_count", 0)

    suggestions_b = []

    # L1 建议
    if l1_wr < 45:
        suggestions_b.append(
            "**L1 胜率偏低（<45%）**：当前看空预筛条件不够严格，建议：\n"
            "  - 加入「连续2日阴线」淘汰条件（当前只有连续3日）\n"
            "  - 提高放量要求：vol_ratio > 80%（当前50%）\n"
            "  - 增加 RSP 相对强度 > 市场中位数的过滤"
        )
    elif l1_wr > 60:
        suggestions_b.append(
            "**L1 胜率良好（>60%）**：条件已相对严格，可考虑：\n"
            "  - 适当放宽放量阈值至 30%，扩大候选池"
        )

    if avg_l1_count > 200:
        suggestions_b.append(
            f"**L1 每日入选数过多（均值 {avg_l1_count:.0f} 只）**：需要更严格的前置过滤：\n"
            "  - 增加「收盘价站上20日均线」硬性要求\n"
            "  - 加入板块动量排名：只保留动量排名前30%的板块内个股"
        )
    elif avg_l1_count < 20:
        suggestions_b.append(
            f"**L1 每日入选数偏少（均值 {avg_l1_count:.0f} 只）**：条件可能过严：\n"
            "  - 将条件 A/B/C 改为「满足任一即通过」（当前OR逻辑已有此设计）\n"
            "  - 检查涨停淘汰是否过于激进"
        )

    if l2_wr < l1_wr - 3:
        suggestions_b.append(
            "**L2 代理信号（MA多头 + MACD + 突破）质量不佳**：\n"
            "  - 当前 L2 使用 35 根 K 线的代理指标，建议引入完整缠论（300根）\n"
            "  - 或改为并行打分模式：L1得分 + L2得分 = 综合评分，避免单一条件误杀"
        )

    # 星期分析建议
    by_wd_l1 = stats.get("l1", {}).get("by_weekday_t5", {})
    best_wd = max(by_wd_l1.items(), key=lambda x: x[1].get("win_rate", 0))[0] if by_wd_l1 else ""
    worst_wd = min(by_wd_l1.items(), key=lambda x: x[1].get("win_rate", 0))[0] if by_wd_l1 else ""
    if best_wd and worst_wd and best_wd != worst_wd:
        cn = {"Monday": "周一", "Wednesday": "周三", "Friday": "周五"}
        best_cn  = cn.get(best_wd, best_wd)
        worst_cn = cn.get(worst_wd, worst_wd)
        best_d  = by_wd_l1[best_wd]
        worst_d = by_wd_l1.get(worst_wd, {})
        if abs(best_d.get("win_rate", 0) - worst_d.get("win_rate", 0)) > 5:
            suggestions_b.append(
                f"**星期效应**：{best_cn} 胜率（{best_d.get('win_rate',0):.1f}%）"
                f" > {worst_cn}（{worst_d.get('win_rate',0):.1f}%），差值>5pp。\n"
                "  建议：管线B在不同星期使用差异化阈值，或减少在胜率低的交易日的推荐数量"
            )

    lines.append("### 管线B（量化层）建议\n")
    if suggestions_b:
        for i, s in enumerate(suggestions_b, 1):
            lines.append(f"{i}. {s}\n")
    else:
        lines.append("- 量化层整体表现良好，暂无强烈改进建议\n")

    lines.append("### 管线A（LLM辩论层）建议\n")
    lines.append(
        "以下建议基于量化回测结论推导，需结合 LLM 辩论的定性评估综合判断：\n"
    )
    suggestions_a = [
        f"**LLM幻觉校验（路线图 #6）**：量化回测中 L1 胜率为 {l1_wr:.1f}%，"
        "而 LLM 在没有实时数据的情况下可能编造更高的胜率信心。"
        "建议实现 PE/涨幅偏差校验（偏差>30% 标记存疑）",

        "**A/B管线交叉验证（路线图 #5）**："
        + ("L2 在 L1 基础上有正效果" if d_wr > 0 else "L2 代理信号有待改善")
        + "，建议在链路A中将链路B的L1通过股票作为硬约束（未通过L1的LLM推荐降权）",

        "**市场择时硬约束（路线图 #8）**：回测中"
        + (f"T+5 平均收益 {l1_avg:+.2f}%，" if l1_avg != 0 else "")
        + "建议在大盘处于下行阶段时（MR情绪温度<40）自动减少推荐数量",
    ]
    for i, s in enumerate(suggestions_a, 1):
        lines.append(f"{i}. {s}\n")

    lines.append("\n---")
    lines.append(f"\n*报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}*")

    report_text = "\n".join(lines)
    BT_REPORT_PATH.write_text(report_text, encoding="utf-8")
    return report_text


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

    parser = argparse.ArgumentParser(description="A股选股系统 — 历史回测（管线B量化层）")
    parser.add_argument("--months",      type=int, default=12,
                        help="回测月数（默认12）")
    parser.add_argument("--sample",      type=int, default=0,
                        help="随机抽样 N 个交易日（默认0=周一/三/五全量）")
    parser.add_argument("--report-only", action="store_true",
                        help="仅根据已有结果生成报告，不重新扫描")
    parser.add_argument("--quiet",       action="store_true",
                        help="减少输出")
    parser.add_argument("--factor-set",  type=str, default="v6",
                        choices=list(FACTOR_SET_CHOICES),
                        help="因子组（v6 基线 / v7B 日内+量价 / v7C 全因子+ADX门控）")
    parser.add_argument("--dates-from",  type=str, default="",
                        help="复用日期集，可填 'v6'/'v7B' 或完整标签 'v6_mv_hard'/'v6_mv_soft'")
    parser.add_argument("--mv-mode",     type=str, default="",
                        choices=["", "soft", "hard"],
                        help="覆盖 config.mv_mode（对照回测用，留空=用 config）")
    parser.add_argument("--l2-hard-filter", action="store_true",
                        help="启用 L2 硬过滤 (max_dd_60d<阈值剔除)；结果文件加 _l2hard 后缀")
    parser.add_argument("--l2-max-dd",   type=float, default=-0.25,
                        help="L2 硬过滤阈值（默认 -0.25 即 60 日跌过 25%% 排除）")
    args = parser.parse_args()

    results_path = results_path_for(args.factor_set, args.mv_mode, args.l2_hard_filter)

    if args.report_only:
        if not results_path.exists():
            print(f"  [错误] 未找到回测结果文件 {results_path}，请先运行回测")
            sys.exit(1)
        results = json.loads(results_path.read_text(encoding="utf-8"))
        print(generate_report(results))
        print(f"\n  报告已保存: {BT_REPORT_PATH}")
    else:
        bt = HistoricalBacktest(months=args.months, verbose=not args.quiet,
                                sample=args.sample,
                                factor_set=args.factor_set,
                                dates_from=args.dates_from,
                                mv_mode=args.mv_mode,
                                l2_hard_filter=args.l2_hard_filter,
                                l2_max_dd_threshold=args.l2_max_dd)
        results = bt.run()
        print("\n" + "=" * 65)
        report = generate_report(results)
        print(report)
        print(f"\n  报告已保存: {BT_REPORT_PATH}")
