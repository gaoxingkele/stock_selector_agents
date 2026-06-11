#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FactorGCL 全窗口打分表 (S4 前置)：用已存模型对富面板所有(date,code)打分。

输出 output/factorgcl_scores_all.parquet [date, code, factorgcl_score]
供 data_engine L1 / historical_backtest 按 date 查询 Top N% 作第三路候选。
(生产日度可由 predict_*_today 增量追加; 本表覆盖回测/验证窗口。)
"""
import os, sys, time
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass
from pathlib import Path
import numpy as np, pandas as pd
import factorgcl_infer as fi

BASE=Path(__file__).parent
def main():
    t0=time.time()
    b=fi.load_bundle(BASE/"output"/"factorgcl_model.pt")
    df=pd.read_parquet(fi.RICH); df["date"]=df["date"].astype(str); df["code"]=df["code"].astype(str).str.zfill(6)
    df=df.dropna(subset=b["feat_cols"]).reset_index(drop=True)
    print(f"[打分] {len(df)}行 / {df.date.nunique()}日")
    s=fi.score(b, df, df.date.values, df.code.values)
    out=pd.DataFrame({"date":df.date.values,"code":df.code.values,"factorgcl_score":s})
    fp=BASE/"output"/"factorgcl_scores_all.parquet"; out.to_parquet(fp,index=False)
    print(f"[完成] {len(out)}行, {out.date.nunique()}日 → {fp} | 耗时 {time.time()-t0:.0f}s")
    print(f"  每日股数中位 {int(out.groupby('date').size().median())}")
if __name__=="__main__": main()
