#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TDX 日线 gap 补丁：用 tushare 把本地 TDX 缺失的近端日线透明补上。

背景：项目 label/feature 链路读 mootdx 本地 TDX (d:/tdx)，但 TDX 客户端未及时
盘后下载时会卡在旧日期（如 2026-04-22）。本模块按交易日批量拉 tushare 全市场
raw 日线缓存，并 monkeypatch DataEngine._tdx.daily，在原始数据末端之后透明追加，
使下游 label/feature 生成脚本无感扩展到最新交易日。

幂等安全：
  - 只追加严格 > 原始末日 的 bar；TDX 客户端补齐后本补丁自动变为 no-op。
  - 带 adjust=（qfq/hfq）的调用不混拼（gap 是 raw），原样返回，避免污染生产复权路径。

单位对齐 mootdx：volume=tushare vol(手)；amount=tushare amount(千元)×1000(元)。
基准对齐：tushare daily 与 TDX 本地均为 raw 未复权，近端无除权时收盘连续。

用法（生成脚本内，创建 de 之后加一行）：
    import gap_fill_tushare; gap_fill_tushare.patch_engine(de)
首次调用自动构建缓存 output/tushare_gap_daily.parquet。
"""
import os
for _k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY']:
    os.environ.pop(_k, None)
os.environ['NO_PROXY'] = '*'

import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import tushare as ts
from config import load_config

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

GAP_START = "20260423"   # TDX 卡在 2026-04-22，从其后一天补起
CACHE_FP = Path(__file__).parent / "output" / "tushare_gap_daily.parquet"
_COLS = ["open", "high", "low", "close", "amount", "volume"]

_gap_by_code = None      # dict: 6位code -> DataFrame(index=date[datetime], _COLS)
_patched = set()         # 已 patch 的 reader id


def _ts_to_6(ts_code):
    return str(ts_code).split(".")[0]


def build_gap_cache(force=False, verbose=True):
    """按交易日批量拉 tushare 全市场 raw 日线，缓存 parquet。返回长表。"""
    if CACHE_FP.exists() and not force:
        return pd.read_parquet(CACHE_FP)
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()
    today = datetime.now().strftime("%Y%m%d")
    cal = pro.trade_cal(exchange="", start_date=GAP_START, end_date=today)
    days = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    frames = []
    for d in days:
        df = None
        for attempt in range(3):
            try:
                df = pro.daily(trade_date=d)
                break
            except Exception:
                time.sleep(1.0 + attempt)
        if df is None or len(df) == 0:
            if verbose:
                print(f"  [gap] {d}: 空（未到/休市）")
            continue
        frames.append(df)
        if verbose:
            print(f"  [gap] {d}: {len(df)} 行")
    if not frames:
        raise RuntimeError("tushare gap 拉取为空，检查 token/网络/日期")
    alld = pd.concat(frames, ignore_index=True)
    alld["code"] = alld["ts_code"].map(_ts_to_6)
    alld["date"] = pd.to_datetime(alld["trade_date"])
    alld["amount"] = alld["amount"].astype(float) * 1000.0   # 千元 → 元
    alld = alld.rename(columns={"vol": "volume"})
    out = alld[["code", "date"] + _COLS].copy()
    CACHE_FP.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(CACHE_FP, index=False)
    if verbose:
        print(f"[gap] 缓存 {len(out)} 行 / {out['code'].nunique()} 股 "
              f"({out.date.min().date()}..{out.date.max().date()}) → {CACHE_FP}")
    return out


def _load_gap_by_code():
    global _gap_by_code
    if _gap_by_code is None:
        df = build_gap_cache().sort_values(["code", "date"])
        _gap_by_code = {
            c: g.set_index("date")[_COLS]
            for c, g in df.groupby("code")
        }
    return _gap_by_code


def patch_engine(de, verbose=True):
    """monkeypatch de._tdx.daily：原始末日之后透明追加 gap bar（幂等、复权调用不混拼）。"""
    reader = getattr(de, "_tdx", None)
    if reader is None:
        if verbose:
            print("[gap] de._tdx 为空（mootdx 未装/目录缺失），跳过 patch")
        return
    if id(reader) in _patched:
        return
    gap = _load_gap_by_code()
    orig = reader.daily

    def patched_daily(symbol=None, **kw):
        df = orig(symbol=symbol, **kw)
        if kw.get("adjust"):          # 复权路径不混拼 raw gap
            return df
        g = gap.get(str(symbol))
        if g is None or df is None or len(df) == 0:
            return df
        add = g[g.index > df.index.max()]
        if len(add) == 0:
            return df
        return pd.concat([df, add.reindex(columns=df.columns)])

    reader.daily = patched_daily
    _patched.add(id(reader))
    if verbose:
        gap_end = max((g.index.max() for g in gap.values()), default=None)
        print(f"[gap] 已 patch de._tdx.daily：{len(gap)} 股可延展至 "
              f"{gap_end.date() if gap_end is not None else '?'}")


if __name__ == "__main__":
    # 独立运行：构建并校验缓存
    df = build_gap_cache(force="--force" in sys.argv)
    print(f"\n=== gap 缓存校验 ===")
    print(f"行数 {len(df)} | 股票 {df['code'].nunique()} | "
          f"日期 {df.date.min().date()} ~ {df.date.max().date()} | "
          f"交易日 {df.date.nunique()}")
    # 连续性抽查：与 TDX 末日收盘比对
    from data_engine import DataEngine
    de = DataEngine(load_config())
    for code in ["600000", "000001", "300750"]:
        tdx = de._tdx.daily(symbol=code)
        tdx_last_date = tdx.index.max()
        tdx_last_close = float(tdx.loc[tdx_last_date, "close"])
        g = df[df.code == code].sort_values("date")
        if len(g) == 0:
            print(f"  {code}: gap 无数据"); continue
        first = g.iloc[0]
        jump = (first["open"] - tdx_last_close) / tdx_last_close * 100
        print(f"  {code}: TDX末 {tdx_last_date.date()} close={tdx_last_close:.2f} → "
              f"gap首 {first['date'].date()} open={first['open']:.2f} "
              f"(跳空 {jump:+.2f}%) | gap末 {g.iloc[-1]['date'].date()} {len(g)} bar")
