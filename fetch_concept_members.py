#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""拉所有概念板块的成分股 → output/concept_members.parquet"""
import os, sys, time
from pathlib import Path

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
if sys.stdout.encoding != 'utf-8':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass

import pandas as pd
import tushare as ts
from config import load_config

BASE = Path(__file__).parent
cfg = load_config(); ts.set_token(cfg.tushare_token); pro = ts.pro_api()

clist = pd.read_csv(BASE / "output" / "concept_list.csv")
print(f"[概念] {len(clist)} 个")

rows = []
t0 = time.time()
for i, r in clist.iterrows():
    cid = r["code"]; cname = r["name"]
    retry = 0
    while retry < 3:
        try:
            m = pro.concept_detail(id=cid)
            if m is not None and len(m) > 0:
                m["concept_id"] = cid
                m["concept_name"] = cname
                rows.append(m)
            break
        except Exception:
            retry += 1; time.sleep(2)
    time.sleep(0.3)
    if (i+1) % 100 == 0:
        elapsed = time.time() - t0
        print(f"  [{i+1}/{len(clist)}] 累计 {sum(len(x) for x in rows)} 关系  耗时 {elapsed:.0f}s")

if rows:
    df = pd.concat(rows, ignore_index=True)
    df["code6"] = df["ts_code"].str.split(".").str[0]
    out = BASE / "output" / "concept_members.parquet"
    df.to_parquet(out, index=False)
    print(f"\n[完成] {len(df)} 关系, {df['code6'].nunique()} 股, {df['concept_id'].nunique()} 概念")
    print(f"→ {out}")
