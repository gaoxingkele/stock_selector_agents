#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实盘验证：1h 突破型持续上涨模型 — 全市场推理

复用 predict_uptrend_today.py 的增量数据 + 推理 pipeline，
替换为 BreakoutPredictor。
"""
import os, sys, argparse, time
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
from breakout_signal import BreakoutPredictor

UPTREND_OUT = Path("output/uptrend_samples")  # 复用 1h 缓存
HOURLY_DIR = UPTREND_OUT / "hourly"
OUT = Path("output/breakout_samples")
OUT.mkdir(parents=True, exist_ok=True)

cfg = load_config()
ts.set_token(cfg.tushare_token)
pro = ts.pro_api()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target-date', type=str, default='')
    ap.add_argument('--threshold', type=float, default=0.31)
    ap.add_argument('--skip-fetch', action='store_true', default=True,
                    help='默认 skip-fetch（uptrend 已增量补过到最新）')
    ap.add_argument('--top-n', type=int, default=50)
    return ap.parse_args()


def latest_trading_day():
    try:
        cal = pro.trade_cal(exchange='SSE', is_open='1',
                            start_date=(datetime.now() - timedelta(days=14)).strftime('%Y%m%d'),
                            end_date=datetime.now().strftime('%Y%m%d'))
        cal = cal.sort_values('cal_date', ascending=False)
        today = datetime.now().strftime('%Y%m%d')
        for _, r in cal.iterrows():
            if r['cal_date'] <= today:
                return r['cal_date']
    except Exception:
        pass
    return datetime.now().strftime('%Y%m%d')


def main():
    args = parse_args()
    target = args.target_date or latest_trading_day()
    target_fmt = f"{target[:4]}-{target[4:6]}-{target[6:8]}"
    print(f"target trading date: {target} ({target_fmt})")
    print(f"threshold: {args.threshold}")

    universe = pd.read_parquet(UPTREND_OUT / "universe.parquet")
    codes = universe['ts_code'].tolist()
    print(f"universe: {len(codes)}")

    predictor = BreakoutPredictor.load_default()
    print(f"model loaded: {len(predictor.feature_cols)} features\n")

    hits = []
    n_scanned = n_with_prob = n_hit = 0
    t0 = time.time()
    for i, code in enumerate(codes, 1):
        fp = HOURLY_DIR / f"{code.replace('.', '_')}.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
        except Exception:
            continue
        if len(df) < 65:
            continue
        n_scanned += 1
        prob = predictor.predict_from_df(df)
        if prob is None:
            continue
        n_with_prob += 1
        last_close = df.iloc[-1]['close']
        last_time = df.iloc[-1]['trade_time']
        if prob >= args.threshold:
            n_hit += 1
            hits.append({'ts_code': code, 'last_time': last_time,
                         'close': last_close, 'prob': prob})
        if i % 1000 == 0:
            print(f"  [{i}/{len(codes)}] scanned={n_scanned} breakout_bar={n_with_prob} hit={n_hit}")

    print(f"\n[done] scanned={n_scanned}  breakout_bar={n_with_prob}  hit={n_hit}")
    if not hits:
        print("无命中"); return

    hits_df = pd.DataFrame(hits).sort_values('prob', ascending=False).reset_index(drop=True)
    hits_df = hits_df.merge(
        universe[['ts_code', 'name', 'industry', 'market']],
        on='ts_code', how='left')

    from fundamentals_cache import get_basic_at_date
    basic = get_basic_at_date(target)
    if basic is not None and not basic.empty:
        basic = basic[['ts_code', 'pe_ttm', 'total_mv']].rename(columns={'total_mv': 'total_mv_wan'})
        hits_df = hits_df.merge(basic, on='ts_code', how='left')
        hits_df['mv_yi'] = (hits_df['total_mv_wan'] / 10000).round(1)

    # 与 uptrend 命中对比
    uptrend_hits_fp = UPTREND_OUT / f"predict_today_{target}.parquet"
    overlap_codes = set()
    overlap_pct = 0.0
    if uptrend_hits_fp.exists():
        ut_hits = pd.read_parquet(uptrend_hits_fp)
        ut_codes = set(ut_hits['ts_code'])
        bo_codes = set(hits_df['ts_code'])
        overlap_codes = ut_codes & bo_codes
        union_codes = ut_codes | bo_codes
        overlap_pct = len(overlap_codes) / len(union_codes) * 100 if union_codes else 0
        print(f"\n[overlap] uptrend {len(ut_codes)} | breakout {len(bo_codes)} | "
              f"both {len(overlap_codes)} | union {len(union_codes)} | "
              f"overlap_ratio {overlap_pct:.1f}%")

    print(f"\n=== Breakout 命中 {len(hits_df)} 只 (阈值 {args.threshold}, Top {args.top_n}) ===\n")
    show_cols = ['ts_code', 'name', 'industry', 'market', 'last_time', 'close', 'prob']
    if 'pe_ttm' in hits_df.columns:
        show_cols += ['pe_ttm', 'mv_yi']
    print(hits_df[show_cols].head(args.top_n).to_string(index=False))

    # 报告
    report_path = OUT / f"predict_today_{target}.md"
    lines = [
        f"# Breakout 1h 模型 实盘推理 — {target_fmt}",
        "",
        f"- 模型: `output/breakout_model_M2.pkl` (M2, 25 trees, ROC-AUC 0.6780)",
        f"- 阈值: prob ≥ {args.threshold} (≈ 测试集 top 5%, top 1% prec 16.5%)",
        f"- 扫描股票: {n_scanned}",
        f"- 当日最后 bar 是 breakout (close>20-bar 高 + 量比 1.5x): {n_with_prob} 只 ({n_with_prob/n_scanned*100:.1f}%)",
        f"- **命中: {n_hit} 只 ({n_hit/n_scanned*100:.2f}%)**",
    ]
    if overlap_codes is not None:
        lines += [
            "",
            f"## 与 Uptrend M2 命中对比",
            f"- Uptrend 命中: {len(set(ut_codes)) if uptrend_hits_fp.exists() else 'N/A'} 只",
            f"- Breakout 命中: {n_hit} 只",
            f"- 两者交集: **{len(overlap_codes)}** 只",
            f"- Jaccard 重叠率: **{overlap_pct:.1f}%**",
            f"- → 重叠 ≤ 30% 视为信号独立（proposal 目标）",
        ]
    lines += ["", f"## 命中清单 Top {args.top_n}", "",
              "| ts_code | name | 行业 | 板块 | last_time | close | prob | pe_ttm | mv 亿 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in hits_df.head(args.top_n).iterrows():
        row = [str(r['ts_code']), str(r.get('name', '')), str(r.get('industry', '')),
               str(r.get('market', '')), str(r['last_time']),
               f"{r['close']:.2f}", f"{r['prob']:.4f}",
               f"{r['pe_ttm']:.1f}" if pd.notna(r.get('pe_ttm')) else '-',
               f"{r['mv_yi']:.1f}" if pd.notna(r.get('mv_yi')) else '-']
        lines.append("| " + " | ".join(row) + " |")

    if len(hits_df) > 5:
        lines += ["", "## 行业分布"]
        for ind, c in hits_df['industry'].value_counts().head(10).items():
            lines.append(f"- {ind}: {c}")

    report_path.write_text('\n'.join(lines), encoding='utf-8')
    hits_df.to_parquet(OUT / f"predict_today_{target}.parquet", index=False)
    print(f"\n报告 → {report_path}")


if __name__ == '__main__':
    main()
