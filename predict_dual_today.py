#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双池推荐脚本：同时跑 Uptrend (深跌反弹型) + Breakout (突破型)，分池输出。

校验依据: output/breakout_samples/validation_0522_to_0529.md
  - Uptrend T+5_1d 胜率 63.3%, 中位 +1.71%, 均值 +1.91%
  - Breakout T+5_1d 胜率 33.3%, 中位 -1.49%, 但少数大赢家在 T+20_4d 跑出
  - 两池 T+15_3d 后均显著回撤，实盘纪律是 T+5_1d 退出、-3% 止损

用法:
  python predict_dual_today.py                  # 默认最近交易日 + skip fetch
  python predict_dual_today.py --refresh        # 增量补 1h 数据
  python predict_dual_today.py --target-date 20260529
"""
import argparse
import os
import re
import sys
import time
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import tushare as ts

from config import load_config
from uptrend_signal import UptrendPredictor
from breakout_signal import BreakoutPredictor

UT_OUT = Path("output/uptrend_samples")
DEFAULT_HOURLY = UT_OUT / "hourly"
DEFAULT_DUAL_OUT = Path("output/dual_picks")

VALIDATION_SUMMARY = {
    "source": "output/breakout_samples/validation_0522_to_0529.md",
    "entry_time": "2026-05-22 15:00",
    "cutoff_time": "2026-05-28 15:00",
    "uptrend_t5": "胜率 63.3%, 中位 +1.71%, 均值 +1.91%",
    "breakout_t5": "胜率 33.3%, 中位 -1.49%, 均值 -1.38%",
    "discipline": "T+5_1d 退出、-3% 止损；避免持有到 T+15_3d 或更久",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target-date', type=str, default='')
    ap.add_argument('--ut-threshold', type=float, default=None,
                    help='Uptrend 概率阈值；默认读取 config.uptrend_threshold')
    ap.add_argument('--bo-threshold', type=float, default=None,
                    help='Breakout 概率阈值；默认读取 config.breakout_threshold')
    ap.add_argument('--refresh', action='store_true', help='增量补 1h 数据')
    ap.add_argument('--top-n', type=int, default=30)
    ap.add_argument('--universe-path', type=Path, default=UT_OUT / "universe.parquet")
    ap.add_argument('--hourly-dir', type=Path, default=DEFAULT_HOURLY)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_DUAL_OUT)
    ap.add_argument('--skip-fundamentals', action='store_true',
                    help='跳过 PE/市值补全，减少外部数据依赖')
    return ap.parse_args()


def normalize_target_date(raw: str) -> str:
    if not raw:
        return raw
    target = raw.replace('-', '').strip()
    if not re.fullmatch(r"\d{8}", target):
        raise ValueError("--target-date 必须是 YYYYMMDD 或 YYYY-MM-DD")
    return target


def latest_trading_day(pro):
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


def incremental_fetch_all(pro, hourly_dir: Path, codes, target_end: str, sleep=0.08):
    n_up = n_skip = n_fail = 0
    t0 = time.time()
    for i, code in enumerate(codes, 1):
        fp = hourly_dir / f"{code.replace('.', '_')}.parquet"
        if not fp.exists():
            n_fail += 1; continue
        try:
            df = pd.read_parquet(fp)
        except Exception:
            n_fail += 1; continue
        if df.empty:
            n_fail += 1; continue
        last_dt = pd.to_datetime(df['trade_time'].max())
        target_dt = pd.to_datetime(target_end + ' 15:00:00')
        if last_dt >= target_dt:
            n_skip += 1
        else:
            start = (last_dt + timedelta(hours=1)).strftime('%Y-%m-%d %H:%M:%S')
            end = target_end + ' 15:00:00'
            try:
                new_df = pro.stk_mins(ts_code=code, freq='60min',
                                      start_date=start, end_date=end)
                if new_df is not None and len(new_df) > 0:
                    combined = pd.concat([df, new_df], ignore_index=True)
                    combined = combined.sort_values('trade_time').drop_duplicates(subset=['trade_time']).reset_index(drop=True)
                    combined.to_parquet(fp, index=False)
                    n_up += 1
                else:
                    n_skip += 1
            except Exception:
                n_fail += 1
            time.sleep(sleep)
        if i % 500 == 0 or i == len(codes):
            print(f"  [{i}/{len(codes)}] updated={n_up} skip={n_skip} fail={n_fail} ETA {(len(codes)-i)/(i/(time.time()-t0)+1e-9)/60:.1f}min")
    print(f"[fetch] done updated={n_up} skipped={n_skip} failed={n_fail}")


def main():
    args = parse_args()
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = normalize_target_date(args.target_date) or latest_trading_day(pro)
    ut_threshold = args.ut_threshold if args.ut_threshold is not None else cfg.uptrend_threshold
    bo_threshold = args.bo_threshold if args.bo_threshold is not None else cfg.breakout_threshold
    target_fmt = f"{target[:4]}-{target[4:6]}-{target[6:8]}"
    print(f"target trading date: {target} ({target_fmt})")
    print(f"thresholds: uptrend >= {ut_threshold}  breakout >= {bo_threshold}")

    if not args.universe_path.exists():
        raise FileNotFoundError(f"universe not found: {args.universe_path}")
    if not args.hourly_dir.exists():
        raise FileNotFoundError(f"hourly cache dir not found: {args.hourly_dir}")

    universe = pd.read_parquet(args.universe_path)
    codes = universe['ts_code'].tolist()
    print(f"universe: {len(codes)}")

    if args.refresh:
        print(f"\n[1] 增量补 1h 数据 ({len(codes)} 只 → {target_fmt})...")
        incremental_fetch_all(pro, args.hourly_dir, codes, target_fmt)
    else:
        print(f"\n[1] 跳过增量更新（用现有缓存；加 --refresh 启用）")

    ut_pred = UptrendPredictor.load_default()
    bo_pred = BreakoutPredictor.load_default()
    print(f"\n[2] 全市场推理...")

    ut_hits, bo_hits = [], []
    n_scanned = 0
    for i, code in enumerate(codes, 1):
        fp = args.hourly_dir / f"{code.replace('.', '_')}.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
        except Exception:
            continue
        if len(df) < 65:
            continue
        n_scanned += 1

        ut_p = ut_pred.predict_from_df(df)
        bo_p = bo_pred.predict_from_df(df)
        last_close = df.iloc[-1]['close']
        last_time = df.iloc[-1]['trade_time']

        if ut_p is not None and ut_p >= ut_threshold:
            ut_hits.append({'ts_code': code, 'last_time': last_time,
                            'close': last_close, 'prob': ut_p})
        if bo_p is not None and bo_p >= bo_threshold:
            bo_hits.append({'ts_code': code, 'last_time': last_time,
                            'close': last_close, 'prob': bo_p})
        if i % 1000 == 0:
            print(f"  [{i}/{len(codes)}] ut_hits={len(ut_hits)} bo_hits={len(bo_hits)}")

    print(f"\n[result] uptrend {len(ut_hits)} | breakout {len(bo_hits)}")

    basic_df = None
    if not args.skip_fundamentals:
        try:
            from fundamentals_cache import get_basic_at_date
            basic_df = get_basic_at_date(target)
        except Exception as e:
            print(f"[warn] fundamentals skipped: {e}")

    def enrich(hits, label):
        df = pd.DataFrame(hits)
        if df.empty:
            return pd.DataFrame(columns=[
                'ts_code', 'last_time', 'close', 'prob', 'name', 'industry',
                'market', 'pool', 'pe_ttm', 'total_mv_wan', 'mv_yi'
            ])
        df = df.sort_values('prob', ascending=False).reset_index(drop=True)
        df = df.merge(universe[['ts_code', 'name', 'industry', 'market']],
                      on='ts_code', how='left')
        if basic_df is not None and not basic_df.empty:
            basic_cols = basic_df[['ts_code', 'pe_ttm', 'total_mv']].rename(columns={'total_mv': 'total_mv_wan'})
            df = df.merge(basic_cols, on='ts_code', how='left')
            df['mv_yi'] = (df['total_mv_wan'] / 10000).round(1)
        df['pool'] = label
        return df

    ut_df = enrich(ut_hits, 'A_uptrend')
    bo_df = enrich(bo_hits, 'B_breakout')

    # 交集
    ut_codes = set(ut_df['ts_code']) if not ut_df.empty else set()
    bo_codes = set(bo_df['ts_code']) if not bo_df.empty else set()
    both = ut_codes & bo_codes
    print(f"交集 (双共识): {len(both)} 只")

    lines = [
        f"# 双池推荐 — {target_fmt}",
        "",
        f"基于校验数据: `{VALIDATION_SUMMARY['source']}`",
        f"- 入场样本: {VALIDATION_SUMMARY['entry_time']}；校验截止: {VALIDATION_SUMMARY['cutoff_time']}",
        f"- **Uptrend Pool T+5_1d: {VALIDATION_SUMMARY['uptrend_t5']}**",
        f"- **Breakout Pool T+5_1d: {VALIDATION_SUMMARY['breakout_t5']}**；T+20_4d 有少数大赢家，但尾部风险高",
        f"- 交易纪律: **{VALIDATION_SUMMARY['discipline']}**",
        "",
        f"## 推荐持仓策略",
        f"1. 入场时机：本报告生成时点（信号当根 1h bar）",
        f"2. **目标退出**：T+5_1d（1 个交易日后收盘）",
        f"3. 止损：-3%（与训练 entry 回撤定义对齐）",
        f"4. 仓位：Pool A 主仓 70%，Pool B 卫星仓 30%（B 方差大）",
        f"5. 警告：避免持有到 T+15_3d 或更久；模型识别的是涨段起点，非中期趋势",
        "",
        f"---",
        "",
        f"## Pool A — Uptrend 深跌反弹型 ({len(ut_df)} 只, 阈值 {ut_threshold})",
        "",
        f"特点：低位反弹起点；T+5 胜率 63%；优先级 **高**",
        "",
    ]
    if not ut_df.empty:
        lines += ["| ts_code | name | 行业 | 板块 | close | prob | PE | 市值亿 |", "|---|---|---|---|---|---|---|---|"]
        for _, r in ut_df.head(args.top_n).iterrows():
            mark = " [BOTH]" if r['ts_code'] in both else ""
            row = [str(r['ts_code']) + mark, str(r.get('name', '')), str(r.get('industry', '')),
                   str(r.get('market', '')), f"{r['close']:.2f}", f"{r['prob']:.3f}",
                   f"{r['pe_ttm']:.1f}" if pd.notna(r.get('pe_ttm')) else '-',
                   f"{r['mv_yi']:.1f}" if pd.notna(r.get('mv_yi')) else '-']
            lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        f"---",
        "",
        f"## Pool B — Breakout 突破型 ({len(bo_df)} 只, 阈值 {bo_threshold})",
        "",
        f"特点：突破近期高点 + 量能；高方差，少数大赢家；优先级 **中**",
        "",
    ]
    if not bo_df.empty:
        lines += ["| ts_code | name | 行业 | 板块 | close | prob | PE | 市值亿 |", "|---|---|---|---|---|---|---|---|"]
        for _, r in bo_df.head(args.top_n).iterrows():
            mark = " [BOTH]" if r['ts_code'] in both else ""
            row = [str(r['ts_code']) + mark, str(r.get('name', '')), str(r.get('industry', '')),
                   str(r.get('market', '')), f"{r['close']:.2f}", f"{r['prob']:.3f}",
                   f"{r['pe_ttm']:.1f}" if pd.notna(r.get('pe_ttm')) else '-',
                   f"{r['mv_yi']:.1f}" if pd.notna(r.get('mv_yi')) else '-']
            lines.append("| " + " | ".join(row) + " |")

    if both:
        lines += ["", "---", "", f"## 双池共识 ({len(both)} 只)", "",
                  "**注意**：5/22 校验中 3 只双共识反而全亏（样本小，谨慎对待）；",
                  "双信号触发说明形态强度高，但当前只作观察标签，不自动提高仓位。", ""]
        for code in sorted(both):
            ut_r = ut_df[ut_df.ts_code == code].iloc[0]
            bo_r = bo_df[bo_df.ts_code == code].iloc[0]
            lines.append(f"- **{code} {ut_r['name']}** ({ut_r['industry']}, {ut_r['market']}, close {ut_r['close']:.2f}) — uptrend {ut_r['prob']:.3f} / breakout {bo_r['prob']:.3f}")

    # 行业分布
    if not ut_df.empty:
        lines += ["", "## Pool A 行业 Top 10"]
        for ind, n in ut_df['industry'].value_counts().head(10).items():
            lines.append(f"- {ind}: {n}")
    if not bo_df.empty:
        lines += ["", "## Pool B 行业 Top 10"]
        for ind, n in bo_df['industry'].value_counts().head(10).items():
            lines.append(f"- {ind}: {n}")

    report_path = args.out_dir / f"dual_picks_{target}.md"
    report_path.write_text('\n'.join(lines), encoding='utf-8')
    ut_df.to_parquet(args.out_dir / f"dual_picks_{target}_uptrend.parquet", index=False)
    bo_df.to_parquet(args.out_dir / f"dual_picks_{target}_breakout.parquet", index=False)
    print(f"\n报告 → {report_path}")
    print(f"明细 → {args.out_dir}/dual_picks_{target}_*.parquet")

    # 屏幕摘要
    print(f"\n{'='*70}")
    print(f"Pool A Uptrend Top 10:")
    if not ut_df.empty:
        print(ut_df.head(10)[['ts_code','name','industry','close','prob']].to_string(index=False))
    print(f"\nPool B Breakout Top 10:")
    if not bo_df.empty:
        print(bo_df.head(10)[['ts_code','name','industry','close','prob']].to_string(index=False))
    if both:
        print(f"\n双池共识 ({len(both)} 只): {sorted(both)}")


if __name__ == '__main__':
    main()
