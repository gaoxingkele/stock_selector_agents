#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
补全 fund_portfolio 不完整季度，加强重试逻辑：
  - 续传式拉取（不删除现有缓存，从最大已拉 offset 续）
  - 5 次重试 + 指数 backoff
  - 单页失败仅跳过该页，不 break 整季
"""
import os, sys, time
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import pandas as pd
import tushare as ts
from pathlib import Path
from config import load_config

cfg = load_config()
ts.set_token(cfg.tushare_token)
pro = ts.pro_api()

OUT = Path('output/uptrend_samples')
INCOMPLETE_QUARTERS = ['20240630', '20240930', '20250630', '20251231']
PAGE_SIZE = 8000


def backfill_quarter(qend: str, max_pages: int = 50):
    """从最大已拉 offset 起续传"""
    cache_fp = OUT / f"fund_portfolio_{qend}.parquet"
    existing = pd.read_parquet(cache_fp) if cache_fp.exists() else None
    start_offset = (len(existing) // PAGE_SIZE) * PAGE_SIZE if existing is not None else 0
    print(f"\n[{qend}] 已有 rows={len(existing) if existing is not None else 0}, 从 offset={start_offset} 续传")

    new_pages = []
    offset = start_offset
    consecutive_fail = 0
    for page_i in range(max_pages):
        page = None
        for attempt in range(5):
            try:
                page = pro.fund_portfolio(period=qend, offset=offset, limit=PAGE_SIZE)
                break
            except Exception as e:
                sleep_s = 2 ** attempt  # 1, 2, 4, 8, 16
                print(f"    offset={offset} 重试 {attempt+1}/5 (sleep {sleep_s}s): {type(e).__name__}")
                time.sleep(sleep_s)
        if page is None:
            print(f"    offset={offset} 5 次重试均失败，跳过这页")
            offset += PAGE_SIZE
            consecutive_fail += 1
            if consecutive_fail >= 3:
                print(f"    连续 3 页失败，认定季度可能已拉完")
                break
            continue
        consecutive_fail = 0
        if len(page) == 0:
            print(f"    offset={offset} 返回空，季度拉完")
            break
        new_pages.append(page)
        print(f"    offset={offset} rows={len(page)}")
        if len(page) < PAGE_SIZE:
            print(f"    末页，季度拉完")
            break
        offset += PAGE_SIZE
        time.sleep(0.3)

    if new_pages:
        new_df = pd.concat(new_pages, ignore_index=True)
        if existing is not None and len(existing) > 0:
            # 用 (ts_code, symbol, ann_date) 去重避免重复
            full = pd.concat([existing, new_df], ignore_index=True)
            before = len(full)
            full = full.drop_duplicates(subset=['ts_code', 'symbol', 'ann_date']).reset_index(drop=True)
            print(f"  合并: existing {len(existing)} + new {len(new_df)} = {before}, 去重后 {len(full)}")
        else:
            full = new_df
        full.to_parquet(cache_fp, index=False)
        print(f"  保存 rows={len(full)}, unique_funds={full.ts_code.nunique()}, unique_symbols={full.symbol.nunique()}")
    else:
        print(f"  无新增数据")


for q in INCOMPLETE_QUARTERS:
    backfill_quarter(q)

print("\n所有补全完成。可重跑 mine_uptrend_fund_patch.py 刷新 samples_with_ctx.parquet 的 n_funds_holding。")
