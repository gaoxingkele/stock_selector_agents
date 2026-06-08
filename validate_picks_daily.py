#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双池日线级别持有对比校验

与 validate_picks_0522.py 的区别：
  - 那个脚本用 1h bar 粒度（T+5 = 5 根 1h bar ≈ 1 交易日），horizon 短、受单 bar 噪声影响大
  - 本脚本用日线 K 粒度，持有 N 个【交易日】，看双池在日线尺度上的真实对比

口径（已与用户确认）：
  - 入场价 = 信号日日线收盘 = picks 的 `close` 字段（last_time 15:00 bar = 当日收盘）
  - horizon = 交易日：T+1 / T+3 / T+5 / T+10 / T+20
  - 收益 = (close_{T+N} - entry_close) / entry_close
  - 覆盖三批：5/22、5/29、6/03
  - 尚未到的 horizon（forward 交易日不够）记 None，可随日推进重跑

用法:
  python validate_picks_daily.py
  python validate_picks_daily.py --as-of 20260605
"""
import os, sys, time, argparse
for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import pandas as pd
import numpy as np
from pathlib import Path
import tushare as ts
from config import load_config

HORIZONS = [1, 3, 5, 10, 20]
OUT_DIR = Path("output/dual_picks")

# 三批：每批两池的 picks 文件。entry_day 从各文件 last_time 自动推导。
BATCHES = [
    {
        "name": "5/22",
        "uptrend": "output/uptrend_samples/predict_today_20260522.parquet",
        "breakout": "output/breakout_samples/predict_today_20260525.parquet",
    },
    {
        "name": "5/29",
        "uptrend": "output/dual_picks/dual_picks_20260529_uptrend.parquet",
        "breakout": "output/dual_picks/dual_picks_20260529_breakout.parquet",
    },
    {
        "name": "6/03",
        "uptrend": "output/dual_picks/dual_picks_20260603_uptrend.parquet",
        "breakout": "output/dual_picks/dual_picks_20260603_breakout.parquet",
    },
]

cfg = load_config()
ts.set_token(cfg.tushare_token)
pro = ts.pro_api()

# 进程内日线缓存：key=(ts_code, entry_day) → 日线 DataFrame
_daily_cache = {}


def fetch_daily(ts_code: str, entry_day: str, as_of: str, max_retries: int = 3):
    """拉 entry_day 起至 as_of 的【前复权】日线，date 升序。

    必须用复权价：不复权(pro.daily)在持有窗口内遇到除权除息会让入场价与
    后续价处于不同基准，产生假涨跌（如 301369 不复权 T+1 -27%，复权实为 +6.5%）。
    返回 DataFrame[trade_date, close, high, low] 或 None。
    """
    key = (ts_code, entry_day)
    if key in _daily_cache:
        return _daily_cache[key]
    out = None
    for attempt in range(max_retries):
        try:
            df = ts.pro_bar(ts_code=ts_code, adj="qfq", freq="D",
                            start_date=entry_day, end_date=as_of)
            if df is not None and len(df) > 0:
                df = df.sort_values("trade_date").reset_index(drop=True)
                out = df[["trade_date", "close", "high", "low"]].copy()
            else:
                out = pd.DataFrame(columns=["trade_date", "close", "high", "low"])
            break
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.0 + attempt)
    _daily_cache[key] = out
    return out


def compute_daily_returns(ts_code, entry_day, picks_close, as_of):
    """日线 forward 持有收益。入场价取复权序列在 entry_day 的收盘（与后续同基准），
    picks_close 仅作 entry_day 当日停牌时的兜底。
    返回 dict: T+N 收益% + max_gain% + max_dd% + n_fwd + entry_adj。"""
    daily = fetch_daily(ts_code, entry_day, as_of)
    if daily is None or daily.empty:
        return None
    ed_row = daily[daily["trade_date"] == entry_day]
    entry_close = float(ed_row["close"].iloc[0]) if len(ed_row) else float(picks_close)
    # forward bars = entry_day 之后的交易日（严格 > entry_day）
    fwd = daily[daily["trade_date"] > entry_day].reset_index(drop=True)
    res = {"n_fwd": len(fwd), "entry_adj": round(entry_close, 3)}
    for n in HORIZONS:
        if n <= len(fwd):
            c = float(fwd.iloc[n - 1]["close"])
            res[f"T+{n}"] = round((c - entry_close) / entry_close * 100, 2)
        else:
            res[f"T+{n}"] = None
    if len(fwd) > 0:
        res["max_gain"] = round((float(fwd["high"].max()) - entry_close) / entry_close * 100, 2)
        res["max_dd"] = round((float(fwd["low"].min()) - entry_close) / entry_close * 100, 2)
    else:
        res["max_gain"] = res["max_dd"] = None
    return res


def load_pool(fp):
    """读 picks，返回 [ts_code, name, close, prob, entry_day]。entry_day 从 last_time 推导。"""
    p = Path(fp)
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df = df.copy()
    df["entry_day"] = pd.to_datetime(df["last_time"]).dt.strftime("%Y%m%d")
    return df[["ts_code", "name", "close", "prob", "entry_day"]]


def enrich(df, as_of):
    """逐票算日线 forward 收益，合并回 df。"""
    recs = []
    for _, r in df.iterrows():
        res = compute_daily_returns(r["ts_code"], r["entry_day"], float(r["close"]), as_of)
        recs.append(res or {})
    for col in [f"T+{n}" for n in HORIZONS] + ["max_gain", "max_dd", "n_fwd", "entry_adj"]:
        df[col] = [rec.get(col) for rec in recs]
    return df


def summarize(df, label, lines):
    """一池的 horizon 统计表（追加到 lines，并打印）。"""
    print(f"\n=== {label} ({len(df)} 只) ===")
    lines.append(f"\n### {label}（{len(df)} 只）\n")
    lines.append("| Horizon | n | 胜率 | 中位 | 均值 | 最大盈 | 最大亏 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for n in HORIZONS:
        s = df[f"T+{n}"].dropna()
        if len(s) == 0:
            print(f"  T+{n}: 未到（forward 交易日不足）")
            lines.append(f"| T+{n} | 0 | — | — | — | — | — |")
            continue
        win = (s > 0).mean() * 100
        print(f"  T+{n}: n={len(s)}  win%={win:.1f}%  median={s.median():+.2f}%  "
              f"mean={s.mean():+.2f}%  best={s.max():+.1f}%  worst={s.min():+.1f}%")
        lines.append(f"| T+{n} | {len(s)} | {win:.1f}% | {s.median():+.2f}% | "
                     f"{s.mean():+.2f}% | {s.max():+.1f}% | {s.min():+.1f}% |")
    # 持有期 max_gain / max_dd（截至 as_of 全程）
    mg = df["max_gain"].dropna()
    md = df["max_dd"].dropna()
    if len(mg) > 0:
        print(f"  持有期峰值均值={mg.mean():+.2f}%  回撤均值={md.mean():+.2f}%")
        lines.append(f"\n持有期(截至 as_of)：峰值均值 {mg.mean():+.2f}% | 回撤均值 {md.mean():+.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default="20260605", help="校验截止交易日 YYYYMMDD")
    args = ap.parse_args()
    as_of = args.as_of

    lines = [
        "# 双池日线级别持有对比",
        "",
        f"- 口径：入场=信号日日线收盘，horizon=交易日，收益=close 到 close",
        f"- 校验截止 as_of：{as_of}",
        f"- 覆盖三批：5/22 + 5/29 + 6/03",
        "",
    ]

    pooled = {"uptrend": [], "breakout": []}

    for b in BATCHES:
        ut = load_pool(b["uptrend"])
        bo = load_pool(b["breakout"])
        if ut is None and bo is None:
            print(f"[skip] {b['name']} 两池文件都缺失")
            continue
        entry_day = None
        for d in (ut, bo):
            if d is not None and len(d) > 0:
                entry_day = d["entry_day"].iloc[0]
                break
        print(f"\n{'='*60}\n批次 {b['name']}  入场日 {entry_day} → as_of {as_of}\n{'='*60}")
        lines.append(f"\n## 批次 {b['name']}（入场日 {entry_day}）")

        if ut is not None and len(ut) > 0:
            ut = enrich(ut, as_of)
            summarize(ut, f"Uptrend 池", lines)
            pooled["uptrend"].append(ut)
        if bo is not None and len(bo) > 0:
            bo = enrich(bo, as_of)
            summarize(bo, f"Breakout 池", lines)
            pooled["breakout"].append(bo)

        # 本批两池交集
        if ut is not None and bo is not None and len(ut) and len(bo):
            both = set(ut["ts_code"]) & set(bo["ts_code"])
            lines.append(f"\n本批双共识交集：{len(both)} 只 → {sorted(both)}")
            print(f"  本批双共识交集: {len(both)} 只")

    # 三批合并对比（核心：两池日线持有对比）
    lines.append(f"\n## 三批合并 — 两池日线持有对比\n")
    print(f"\n{'#'*60}\n三批合并\n{'#'*60}")
    for pool_name, label in [("uptrend", "Uptrend 主池"), ("breakout", "Breakout 卫星池")]:
        if pooled[pool_name]:
            allp = pd.concat(pooled[pool_name], ignore_index=True)
            summarize(allp, f"{label}（三批合并）", lines)
            allp.to_parquet(OUT_DIR / f"daily_validation_{pool_name}_{as_of}.parquet", index=False)

    report_fp = OUT_DIR / f"daily_validation_{as_of}.md"
    report_fp.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告 → {report_fp}")


if __name__ == "__main__":
    main()
