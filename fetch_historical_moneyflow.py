#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
拉历史 moneyflow (3 年, 全市场) 用于 Pipeline D V3 元学习

策略:
  - 用 pro.moneyflow(trade_date=YYYYMMDD) 一次拉全市场某日（~5000 行）
  - 5 年 × ~250 交易日/年 = ~1250 调用
  - 重试 + 增量保存（每 50 日 flush 一次 parquet）
  - 最终聚合: dict (code, date) → main_net (大+特大单净) / total_net (含中小单)

输出:
  output/moneyflow_history_36m.parquet
"""
import os, sys, time
from pathlib import Path
from datetime import datetime, timedelta

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
if sys.stdout.encoding != 'utf-8':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass

import pandas as pd
import tushare as ts
from config import load_config

BASE_DIR = Path(__file__).parent
OUT_FP = BASE_DIR / "output" / "moneyflow_history_36m.parquet"
CHK_FP = BASE_DIR / "output" / "moneyflow_history_36m.checkpoint.parquet"


def fetch_one_day(pro, d, max_retry=3):
    for attempt in range(max_retry):
        try:
            df = pro.moneyflow(trade_date=d)
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            time.sleep(3)
    return None


def main():
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()

    # 取 3 年交易日历
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=36 * 30)).strftime("%Y%m%d")
    cal = pro.trade_cal(start_date=start, end_date=end)
    cal = cal[cal.is_open == 1]
    days = sorted(cal.cal_date.tolist())
    print(f"[日历] 3 年共 {len(days)} 交易日，从 {days[0]} 到 {days[-1]}")

    # 续断: 已有 checkpoint
    done_days = set()
    cached = []
    if CHK_FP.exists():
        existing = pd.read_parquet(CHK_FP)
        done_days = set(existing["trade_date"].astype(str).unique().tolist())
        cached.append(existing)
        print(f"[续断] 已有 {len(done_days)} 日数据, 跳过")

    todo = [d for d in days if d not in done_days]
    print(f"[计划] 还需拉 {len(todo)} 日")

    rows = list(cached)
    t0 = time.time()
    n_fail = 0
    for i, d in enumerate(todo):
        df = fetch_one_day(pro, d)
        if df is None:
            n_fail += 1
            print(f"  ! {d} 失败")
            time.sleep(2)
            continue
        df["main_net"] = (df.buy_lg_amount + df.buy_elg_amount
                          - df.sell_lg_amount - df.sell_elg_amount)
        keep = df[["ts_code","trade_date","buy_elg_amount","sell_elg_amount",
                    "buy_lg_amount","sell_lg_amount","buy_md_amount","sell_md_amount",
                    "buy_sm_amount","sell_sm_amount","net_mf_amount","main_net"]]
        rows.append(keep)
        if (i+1) % 50 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i+1) * (len(todo) - i - 1)
            print(f"  [{i+1}/{len(todo)}] {d}: rows={len(df)}  fail={n_fail}  "
                  f"耗时 {elapsed:.0f}s  ETA {eta:.0f}s")
            # checkpoint
            chk = pd.concat(rows, ignore_index=True)
            chk.to_parquet(CHK_FP, index=False)
        time.sleep(0.3)

    if not rows:
        print("无数据"); return
    final = pd.concat(rows, ignore_index=True)
    final["code"] = final["ts_code"].str.split(".").str[0]
    final = final.drop(columns=["ts_code"])
    final.to_parquet(OUT_FP, index=False)
    print(f"\n[完成] {len(final)} 行, {final['code'].nunique()} 只股, {final['trade_date'].nunique()} 日")
    print(f"→ {OUT_FP} ({OUT_FP.stat().st_size/1e6:.1f} MB)")
    if CHK_FP.exists():
        CHK_FP.unlink()


if __name__ == "__main__":
    main()
