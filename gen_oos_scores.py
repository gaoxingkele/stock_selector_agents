#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S6 辅助：生成 OOS-clean FactorGCL 分数(train≤cut, >cut 为无 look-ahead 的干净 OOS)。"""
import os, sys
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass
import numpy as np, pandas as pd
import factorgcl_infer as fi

df = pd.read_parquet(fi.RICH); df["date"]=df["date"].astype(str); df["code"]=df["code"].astype(str).str.zfill(6)
df = df.dropna().reset_index(drop=True)
ud = np.sort(df.date.unique()); cut = ud[int(len(ud)*0.7)]
print(f"train ≤{cut}, score 全部 (>cut 为干净 OOS)")
b = fi.train(df[df.date <= cut], verbose=False)
s = fi.score(b, df, df.date.values, df.code.values)
out = pd.DataFrame({"date":df.date.values, "code":df.code.values, "factorgcl_score":s})
out.to_parquet("output/factorgcl_scores_oos.parquet", index=False)
n_oos = int((out.date > cut).sum())
print(f"OOS-clean 分数 {len(out)}行 → output/factorgcl_scores_oos.parquet | cut={cut} | 干净OOS {n_oos}行/{out[out.date>cut].date.nunique()}日")
