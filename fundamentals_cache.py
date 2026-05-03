#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tushare daily_basic 历史快照本地缓存

按 trade_date 分片，每日一个 parquet 文件：
  D:/tdx/fundamentals_cache/daily_basic_<YYYYMMDD>.parquet

字段：ts_code, trade_date, pe, pe_ttm, pb, total_mv, circ_mv

调用方式：
    from fundamentals_cache import get_basic_at_date
    df = get_basic_at_date("20250514")   # 返回当日全市场 daily_basic
    # df 为 None 时表示该日无数据（停牌日/早期历史/接口失败）
"""
import os
import time
from pathlib import Path
from typing import Optional

import pandas as pd

# 依赖 data_engine 的代理/DNS 补丁
try:
    import data_engine  # noqa: F401
except Exception:
    pass

import tushare as ts

_CACHE_DIR = Path("D:/tdx/fundamentals_cache")
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_FIELDS = "ts_code,trade_date,pe,pe_ttm,pb,total_mv,circ_mv"

# 全局 pro 单例
_pro = None


def _get_pro():
    global _pro
    if _pro is not None:
        return _pro
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if not token:
        return None
    _pro = ts.pro_api(token)
    return _pro


def _cache_path(date_str: str) -> Path:
    return _CACHE_DIR / f"daily_basic_{date_str}.parquet"


def get_basic_at_date(date_str: str, max_retries: int = 2) -> Optional[pd.DataFrame]:
    """
    拉取指定交易日的 daily_basic 全市场快照。
    date_str: 'YYYYMMDD' 格式
    命中本地 parquet 直接读；否则从 tushare 拉取并写入缓存。
    返回 None 表示该日无数据（可能停牌日/限流失败）。
    """
    date_str = date_str.replace("-", "").strip()
    cache = _cache_path(date_str)
    if cache.exists():
        try:
            return pd.read_parquet(cache)
        except Exception:
            cache.unlink(missing_ok=True)

    pro = _get_pro()
    if pro is None:
        return None

    for attempt in range(max_retries + 1):
        try:
            df = pro.daily_basic(trade_date=date_str, fields=_FIELDS)
            if df is None or df.empty:
                return None
            df.to_parquet(cache, index=False)
            return df
        except Exception as e:
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            print(f"[fundamentals_cache] {date_str} 拉取失败: {e}")
            return None
    return None


def filter_universe(
    codes: list,
    date_str: str,
    mv_low: float,
    mv_high: Optional[float] = None,
    pe_max: float = 60.0,
    pe_field: str = "pe_ttm",
) -> dict:
    """
    对候选 codes 做 Step 0 基本面过滤。

    codes: 6 位股票代码列表（如 ['600000', '000001']）
    date_str: 'YYYYMMDD'
    mv_low: 市值下限（元，即 20e8=20亿）
    mv_high: 市值上限（元）；传 None 表示不设上限（soft 模式）
    pe_max: PE 上限
    pe_field: 'pe' 或 'pe_ttm'

    返回 dict:
      {
        "kept": List[str],               # 通过过滤的 codes
        "excluded": List[str],           # 明确被剔除的 codes
        "missing": List[str],            # 缓存里找不到的 codes（降级保留，归入 kept）
        "total_universe": int,           # 当日 daily_basic 总股票数
        "source": "cache" | "tushare" | "missing",
        "mv_map": Dict[str, float],      # code → 总市值（元），用于下游分桶权重
      }
    """
    df = get_basic_at_date(date_str)
    if df is None or df.empty:
        # 降级：拿不到快照时全部保留
        return {
            "kept": list(codes),
            "excluded": [],
            "missing": list(codes),
            "total_universe": 0,
            "source": "missing",
            "mv_map": {},
        }

    # tushare ts_code 格式：600000.SH / 000001.SZ；我们的 codes 是 6 位
    def ts_to_code(ts_code: str) -> str:
        return ts_code.split(".")[0] if "." in ts_code else ts_code

    df = df.copy()
    df["code"] = df["ts_code"].map(ts_to_code)

    # 单位换算：tushare total_mv 是万元；配置传进来是元
    mv_col = df["total_mv"].astype(float) * 1e4   # 万元 → 元
    pe_col = df[pe_field].astype(float) if pe_field in df.columns else df["pe"].astype(float)

    # 过滤条件：市值下限 (+可选上限) + 0 < pe ≤ pe_max
    cond = (mv_col >= mv_low) & (pe_col > 0) & (pe_col <= pe_max)
    if mv_high is not None:
        cond = cond & (mv_col <= mv_high)
    ok_mask = cond
    ok_codes = set(df.loc[ok_mask, "code"].tolist())
    present_codes = set(df["code"].tolist())

    # 全市场 mv_map（用于 Phase 3 软分桶权重）
    mv_map = dict(zip(df["code"].tolist(), mv_col.tolist()))

    kept = []
    excluded = []
    missing = []
    for c in codes:
        if c in ok_codes:
            kept.append(c)
        elif c in present_codes:
            excluded.append(c)
        else:
            # 当日 daily_basic 无记录（停牌/新股/退市）→ 降级保留
            missing.append(c)
            kept.append(c)

    return {
        "kept": kept,
        "excluded": excluded,
        "missing": missing,
        "total_universe": len(df),
        "source": "tushare",
        "mv_map": mv_map,
    }


if __name__ == "__main__":
    # smoke test
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else "20250514"
    df = get_basic_at_date(d)
    if df is None:
        print(f"[{d}] 无数据")
    else:
        print(f"[{d}] 总数 {len(df)}, 字段 {list(df.columns)}")
        print(df.head())
