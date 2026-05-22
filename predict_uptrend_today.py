#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实盘验证：1h MA5 上拐持续上涨模型 — 全市场推理

逻辑：
  1. 增量补 1h 数据缓存（如最后 bar 早于目标日，从 last+1h 拉到目标日 15:00）
  2. 对每只非 ST 股票，在最新 bar 跑 UptrendPredictor
  3. 输出 uptrend_hit 命中列表（prob ≥ 阈值，按 prob 降序）

用法：
  python predict_uptrend_today.py [--target-date YYYYMMDD] [--threshold 0.18]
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
from uptrend_signal import UptrendPredictor

OUT = Path("output/uptrend_samples")
HOURLY_DIR = OUT / "hourly"
HOURLY_DIR.mkdir(parents=True, exist_ok=True)

cfg = load_config()
ts.set_token(cfg.tushare_token)
pro = ts.pro_api()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target-date', type=str, default='',
                    help='目标日 YYYYMMDD，默认昨天（或最近交易日）')
    ap.add_argument('--threshold', type=float, default=0.18,
                    help='uptrend_hit 概率阈值')
    ap.add_argument('--skip-fetch', action='store_true',
                    help='跳过增量数据更新，直接用现有缓存推理')
    ap.add_argument('--top-n', type=int, default=50,
                    help='输出命中列表前 N')
    return ap.parse_args()


def _hourly_path(ts_code: str) -> Path:
    return HOURLY_DIR / f"{ts_code.replace('.', '_')}.parquet"


def incremental_fetch(ts_code: str, target_end: str, max_retries: int = 3):
    """补该股票 1h 数据到 target_end (YYYY-MM-DD 15:00:00)。
    返回 (rows_added, total_rows) 或 (None, None) 失败。"""
    fp = _hourly_path(ts_code)
    if not fp.exists():
        return None, None  # 跳过未缓存的股票（避免拉全量）
    try:
        df = pd.read_parquet(fp)
    except Exception:
        return None, None
    if df.empty:
        return None, None

    last_time = df['trade_time'].max()
    last_dt = pd.to_datetime(last_time)
    target_dt = pd.to_datetime(target_end + ' 15:00:00')
    if last_dt >= target_dt:
        return 0, len(df)

    # 从 last+1h 起补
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
                return len(new_df), len(combined)
            return 0, len(df)
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.0 + attempt)
            else:
                return None, None


def latest_trading_day_yyyymmdd() -> str:
    """从 tushare trade_cal 找上一个交易日"""
    try:
        cal = pro.trade_cal(exchange='SSE', is_open='1',
                            start_date=(datetime.now() - timedelta(days=14)).strftime('%Y%m%d'),
                            end_date=datetime.now().strftime('%Y%m%d'))
        cal = cal.sort_values('cal_date', ascending=False)
        # 取今天或之前最近的交易日
        today = datetime.now().strftime('%Y%m%d')
        for _, r in cal.iterrows():
            if r['cal_date'] <= today:
                return r['cal_date']
    except Exception as e:
        print(f"[trade_cal] 失败: {e}，回退到今天")
    return datetime.now().strftime('%Y%m%d')


def main():
    args = parse_args()
    target = args.target_date or latest_trading_day_yyyymmdd()
    target_fmt = f"{target[:4]}-{target[4:6]}-{target[6:8]}"
    print(f"target trading date: {target} ({target_fmt})")
    print(f"threshold: {args.threshold}")

    universe = pd.read_parquet(OUT / "universe.parquet")
    codes = universe['ts_code'].tolist()
    print(f"universe (non-ST): {len(codes)}")

    # 1. 增量补数据
    if not args.skip_fetch:
        print(f"\n[1] 增量拉 1h 数据至 {target_fmt} 15:00...")
        t0 = time.time()
        n_updated = n_skipped = n_failed = 0
        for i, code in enumerate(codes, 1):
            added, total = incremental_fetch(code, target_fmt)
            if added is None:
                n_failed += 1
            elif added == 0:
                n_skipped += 1
            else:
                n_updated += 1
            if i % 500 == 0 or i == len(codes):
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (len(codes) - i) / rate if rate > 0 else 0
                print(f"  [{i}/{len(codes)}] updated={n_updated} skip={n_skipped} fail={n_failed} {rate:.1f}/s ETA {eta/60:.1f}min")
            time.sleep(0.08)  # 防限速
        print(f"[1] done: updated={n_updated} skipped={n_skipped} failed={n_failed} ({(time.time()-t0)/60:.1f}min)")

    # 2. 推理
    print(f"\n[2] 加载模型 + 全市场推理...")
    predictor = UptrendPredictor.load_default()
    print(f"  features: {len(predictor.feature_cols)}")

    hits = []
    n_scanned = n_with_prob = n_hit = 0
    t0 = time.time()
    for i, code in enumerate(codes, 1):
        fp = _hourly_path(code)
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
        except Exception:
            continue
        if len(df) < 65:
            continue
        n_scanned += 1
        # 只看最后 bar 是否 MA5 上拐 + 推理
        prob = predictor.predict_from_df(df)
        if prob is None:
            continue
        n_with_prob += 1
        last_close = df.iloc[-1]['close']
        last_time = df.iloc[-1]['trade_time']
        if prob >= args.threshold:
            n_hit += 1
            hits.append({
                'ts_code': code,
                'last_time': last_time,
                'close': last_close,
                'prob': prob,
            })
        if i % 1000 == 0:
            print(f"  [{i}/{len(codes)}] scanned={n_scanned} ma5上拐bar={n_with_prob} hit={n_hit}")

    # 3. 整合 + 输出
    print(f"\n[3] 整合结果...")
    if not hits:
        print("无命中。可能：阈值过严 / 当日无 MA5 上拐 / 数据未更新到当日")
        return

    hits_df = pd.DataFrame(hits).sort_values('prob', ascending=False).reset_index(drop=True)

    # join 行业 / 板块 + PE/市值
    hits_df = hits_df.merge(
        universe[['ts_code', 'name', 'industry', 'market']],
        on='ts_code', how='left')

    # daily_basic
    from fundamentals_cache import get_basic_at_date
    basic = get_basic_at_date(target)
    if basic is not None and not basic.empty:
        basic = basic[['ts_code', 'pe_ttm', 'total_mv']].rename(columns={'total_mv': 'total_mv_wan'})
        hits_df = hits_df.merge(basic, on='ts_code', how='left')
        hits_df['mv_yi'] = (hits_df['total_mv_wan'] / 10000).round(1)

    print(f"\n=== 命中 {len(hits_df)} 只股票 (阈值 prob ≥ {args.threshold}) ===\n")
    show_cols = ['ts_code', 'name', 'industry', 'market', 'last_time', 'close', 'prob']
    if 'pe_ttm' in hits_df.columns:
        show_cols += ['pe_ttm', 'mv_yi']
    print(hits_df[show_cols].head(args.top_n).to_string(index=False))

    # 输出 markdown 报告
    report_path = OUT / f"predict_today_{target}.md"
    lines = [
        f"# 1h MA5 上拐推理报告 — {target_fmt}",
        "",
        f"- 模型: `output/uptrend_model_M2.pkl` (M2 baseline)",
        f"- 阈值: prob ≥ {args.threshold}",
        f"- 扫描股票: {n_scanned} 只（有 1h 数据的非 ST 股）",
        f"- 当日最后 bar 是 MA5 上拐: {n_with_prob} 只 ({n_with_prob/n_scanned*100:.1f}%)",
        f"- **命中: {n_hit} 只 ({n_hit/n_scanned*100:.2f}%)**",
        "",
        f"## 命中列表 (按 prob 降序，前 {args.top_n})",
        "",
    ]
    # 表头
    header = "| " + " | ".join(['ts_code', 'name', '行业', '板块', 'last_time', 'close', 'prob']
                                + (['pe_ttm', 'mv (亿)'] if 'pe_ttm' in hits_df.columns else [])) + " |"
    sep = "|" + "---|" * (header.count('|') - 1)
    lines += [header, sep]
    for _, r in hits_df.head(args.top_n).iterrows():
        row = [str(r['ts_code']), str(r.get('name', '')), str(r.get('industry', '')),
               str(r.get('market', '')), str(r['last_time']),
               f"{r['close']:.2f}", f"{r['prob']:.4f}"]
        if 'pe_ttm' in hits_df.columns:
            row += [f"{r['pe_ttm']:.1f}" if pd.notna(r.get('pe_ttm')) else '-',
                    f"{r['mv_yi']:.1f}" if pd.notna(r.get('mv_yi')) else '-']
        lines.append("| " + " | ".join(row) + " |")

    # 行业分布
    if len(hits_df) > 5:
        lines += ["", "## 行业分布"]
        ind_count = hits_df['industry'].value_counts().head(10)
        for ind, c in ind_count.items():
            lines.append(f"- {ind}: {c}")

    report_path.write_text('\n'.join(lines), encoding='utf-8')
    hits_df.to_parquet(OUT / f"predict_today_{target}.parquet", index=False)
    print(f"\n报告 → {report_path}")
    print(f"明细 → {OUT}/predict_today_{target}.parquet")


if __name__ == '__main__':
    main()
