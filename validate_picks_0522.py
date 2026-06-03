#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
校验 2026-05-22 模型推荐的真实表现：
  - uptrend Pool A: 150 只命中
  - breakout Pool B: 27 只命中
  - 交集 + 各自独有

T+N (N 个 1h bar) 真实收益：
  T+5 ≈ 1 个交易日 (5/25 Mon close)
  T+15 ≈ 3 个交易日 (5/27 Wed close)
  T+20 ≈ 4 个交易日 (5/28 Thu close)

当前校验窗口补 1h 数据到 5/28 15:00。
"""
import os, sys, time, argparse
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import tushare as ts
from config import load_config

OUT_BO = Path("output/breakout_samples")
OUT_UT = Path("output/uptrend_samples")
HOURLY = OUT_UT / "hourly"
TARGET_END = "2026-05-28"  # 周四收盘（5/29 周五未到 15:00，故 stop 在 T+20）

cfg = load_config()
ts.set_token(cfg.tushare_token)
pro = ts.pro_api()


def incremental_fetch(ts_code: str, target_end: str, max_retries: int = 3):
    fp = HOURLY / f"{ts_code.replace('.', '_')}.parquet"
    if not fp.exists():
        return None
    try:
        df = pd.read_parquet(fp)
    except Exception:
        return None
    if df.empty:
        return None
    last_dt = pd.to_datetime(df['trade_time'].max())
    target_dt = pd.to_datetime(target_end + ' 15:00:00')
    if last_dt >= target_dt:
        return 0
    start = (last_dt + timedelta(hours=1)).strftime('%Y-%m-%d %H:%M:%S')
    end = target_end + ' 15:00:00'
    for attempt in range(max_retries):
        try:
            new_df = pro.stk_mins(ts_code=ts_code, freq='60min',
                                  start_date=start, end_date=end)
            if new_df is not None and len(new_df) > 0:
                combined = pd.concat([df, new_df], ignore_index=True)
                combined = combined.sort_values('trade_time').drop_duplicates(subset=['trade_time']).reset_index(drop=True)
                combined.to_parquet(fp, index=False)
                return len(new_df)
            return 0
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.0 + attempt)
    return None


def compute_returns(ts_code: str, entry_time: str, entry_close: float):
    fp = HOURLY / f"{ts_code.replace('.', '_')}.parquet"
    if not fp.exists():
        return None
    df = pd.read_parquet(fp).sort_values('trade_time').reset_index(drop=True)
    mask = df['trade_time'] == entry_time
    idx = df.index[mask]
    if len(idx) == 0:
        return None
    e_idx = idx[0]
    res = {}
    for n_bars, label in [(5, 'T+5_1d'), (15, 'T+15_3d'), (20, 'T+20_4d')]:
        j = e_idx + n_bars
        if j < len(df):
            ret = (df.iloc[j]['close'] - entry_close) / entry_close * 100
            res[label] = round(ret, 2)
        else:
            res[label] = None
    return res


def main():
    print(f"target end: {TARGET_END} (4 trading days after 5/22; stop at T+20_4d)")

    # Load 5/22 picks (both pools)
    # NB: file written 5/25 但内部数据是 5/22 prediction
    bo_picks_fp = OUT_BO / "predict_today_20260525.parquet"
    ut_picks_fp = OUT_UT / "predict_today_20260522.parquet"

    if not bo_picks_fp.exists():
        print(f"[error] {bo_picks_fp} missing"); return
    if not ut_picks_fp.exists():
        print(f"[error] {ut_picks_fp} missing"); return

    bo = pd.read_parquet(bo_picks_fp)
    ut = pd.read_parquet(ut_picks_fp)
    print(f"breakout picks: {len(bo)}")
    print(f"uptrend picks: {len(ut)}")

    # 用 entry_time = 5/22 15:00:00 (从 picks 文件读取)
    ENTRY_TIME = "2026-05-22 15:00:00"

    # 合并所有待校验代码
    all_codes = set(bo['ts_code']) | set(ut['ts_code'])
    print(f"\n[1] 增量补 1h 数据 ({len(all_codes)} 只 → {TARGET_END})...")
    t0 = time.time()
    n_updated = n_skipped = n_failed = 0
    for i, code in enumerate(sorted(all_codes), 1):
        r = incremental_fetch(code, TARGET_END)
        if r is None:
            n_failed += 1
        elif r == 0:
            n_skipped += 1
        else:
            n_updated += 1
        if i % 50 == 0:
            print(f"  [{i}/{len(all_codes)}] updated={n_updated} skip={n_skipped} fail={n_failed} {(time.time()-t0)/60:.1f}min")
        time.sleep(0.08)
    print(f"[1] done updated={n_updated} skipped={n_skipped} failed={n_failed}")

    # 计算每只股票的 T+N 收益
    print(f"\n[2] 计算真实收益...")
    def add_returns(df):
        rets = []
        for _, r in df.iterrows():
            res = compute_returns(r['ts_code'], ENTRY_TIME, r['close'])
            rets.append(res or {'T+5_1d': None, 'T+15_3d': None, 'T+20_4d': None})
        for k in ['T+5_1d', 'T+15_3d', 'T+20_4d']:
            df[k] = [r.get(k) for r in rets]
        return df

    bo = add_returns(bo)
    ut = add_returns(ut)

    # 池子统计
    def summarize(df, label):
        print(f"\n=== {label} ({len(df)} 只) ===")
        for horizon in ['T+5_1d', 'T+15_3d', 'T+20_4d']:
            s = df[horizon].dropna()
            if len(s) == 0:
                print(f"  {horizon}: no data")
                continue
            win = (s > 0).mean() * 100
            median = s.median()
            mean = s.mean()
            print(f"  {horizon}: n={len(s)}  win%={win:.1f}%  median={median:+.2f}%  mean={mean:+.2f}%  best={s.max():+.1f}%  worst={s.min():+.1f}%")

    summarize(ut, "Pool A — Uptrend (MA5 上拐型)")
    summarize(bo, "Pool B — Breakout (突破型)")

    # 交集
    both = set(bo['ts_code']) & set(ut['ts_code'])
    bo_only = set(bo['ts_code']) - set(ut['ts_code'])
    ut_only = set(ut['ts_code']) - set(bo['ts_code'])
    print(f"\n=== 交集分析 ===")
    print(f"两池交集 (双共识): {len(both)} 只 → {sorted(both)}")
    print(f"breakout 独有: {len(bo_only)} 只")
    print(f"uptrend  独有: {len(ut_only)} 只")
    if both:
        both_df = ut[ut['ts_code'].isin(both)]
        summarize(both_df, "交集 (Both)")

    # Top 10 winners / losers in breakout pool (用户最关心)
    bo_sorted = bo.copy().dropna(subset=['T+20_4d']).sort_values('T+20_4d', ascending=False)
    print(f"\n=== Breakout Pool — T+20(4d) Top Winners ===")
    print(bo_sorted.head(10)[['ts_code', 'name', 'industry', 'close', 'prob', 'T+5_1d', 'T+15_3d', 'T+20_4d']].to_string(index=False))
    print(f"\n=== Breakout Pool — T+20(4d) Top Losers ===")
    print(bo_sorted.tail(10)[['ts_code', 'name', 'industry', 'close', 'prob', 'T+5_1d', 'T+15_3d', 'T+20_4d']].to_string(index=False))

    # Save
    bo.to_parquet(OUT_BO / "validation_0522_to_0529.parquet", index=False)
    ut.to_parquet(OUT_UT / "validation_0522_to_0529.parquet", index=False)

    # 报告
    report_lines = [
        f"# 5/22 推荐校验报告 (T+N 真实收益)",
        f"",
        f"- 入场时间: 2026-05-22 15:00 (周五收盘)",
        f"- 校验截止: {TARGET_END} 15:00 (周四，4 个交易日后)",
        f"- T+5_1d  = +1 交易日",
        f"- T+15_3d = +3 交易日",
        f"- T+20_4d = +4 交易日",
        f"",
    ]
    for df, label in [(ut, "Pool A — Uptrend (150)"), (bo, "Pool B — Breakout (27)")]:
        report_lines.append(f"\n## {label}\n")
        report_lines.append(f"| Horizon | n | 胜率 | 中位收益 | 平均收益 | 最大盈 | 最大亏 |")
        report_lines.append(f"|---|---|---|---|---|---|---|")
        for h in ['T+5_1d', 'T+15_3d', 'T+20_4d']:
            s = df[h].dropna()
            if len(s) > 0:
                report_lines.append(f"| {h} | {len(s)} | {(s>0).mean()*100:.1f}% | {s.median():+.2f}% | {s.mean():+.2f}% | {s.max():+.1f}% | {s.min():+.1f}% |")

    if both:
        report_lines.append(f"\n## 双共识交集 ({len(both)} 只)")
        for code in sorted(both):
            r = bo[bo['ts_code']==code].iloc[0] if code in bo['ts_code'].values else None
            r2 = ut[ut['ts_code']==code].iloc[0] if code in ut['ts_code'].values else None
            name = r['name'] if r is not None else r2['name']
            report_lines.append(f"- **{code} {name}**: bo_prob {r['prob']:.3f} / ut_prob {r2['prob']:.3f}  T+5 {r['T+5_1d']}% / T+20 {r['T+20_4d']}%")

    report_lines.append(f"\n## Breakout Top 5 Winners (T+20)\n")
    for _, r in bo_sorted.head(5).iterrows():
        report_lines.append(f"- {r['ts_code']} {r['name']} ({r['industry']}) prob {r['prob']:.3f} → T+5 {r['T+5_1d']}%, T+15 {r['T+15_3d']}%, T+20 {r['T+20_4d']}%")
    report_lines.append(f"\n## Breakout Bottom 5 Losers (T+20)\n")
    for _, r in bo_sorted.tail(5).iterrows():
        report_lines.append(f"- {r['ts_code']} {r['name']} ({r['industry']}) prob {r['prob']:.3f} → T+5 {r['T+5_1d']}%, T+15 {r['T+15_3d']}%, T+20 {r['T+20_4d']}%")

    report_path = OUT_BO / "validation_0522_to_0529.md"
    report_path.write_text('\n'.join(report_lines), encoding='utf-8')
    print(f"\n报告 → {report_path}")


if __name__ == '__main__':
    main()
