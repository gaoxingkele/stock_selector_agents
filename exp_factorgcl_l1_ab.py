#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S6: FactorGCL L1 第三路候选质量 A/B (OOS-clean, 防 look-ahead)。

用 OOS-clean 分数(factorgcl_scores_oos.parquet, train≤cut 模型)在【纯 OOS 日(>cut)】
比 FactorGCL Top5% 候选的 T+5 收益/胜率 vs v10固定复合分 Top5% vs 全市场均值。
直接回答"第三路引入的候选质量好不好"(full-pipeline 集成回测见后续, 此为聚焦轻量版)。
"""
import os, sys
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass
from pathlib import Path
import numpy as np, pandas as pd

BASE=Path(__file__).parent
L2W={"tail_n":0.45,"wvma_s":0.25,"dv_n":0.15,"dd_n":0.05}
TOPPCT=0.05

def topn_perf(df, col, pct):
    rs=[]; ws=[]
    for d,g in df.groupby("date"):
        n=max(1,int(len(g)*pct)); top=g.nlargest(n,col)
        rs.append(top.ret5.mean()); ws.append((top.ret5>0).mean()*100)
    return np.mean(rs), np.mean(ws)

def main():
    rich=pd.read_parquet(BASE/"output"/"factor_panel_rich.parquet")
    rich["date"]=rich["date"].astype(str); rich["code"]=rich["code"].astype(str).str.zfill(6)
    sc=pd.read_parquet(BASE/"output"/"factorgcl_scores_oos.parquet")
    sc["date"]=sc["date"].astype(str); sc["code"]=sc["code"].astype(str).str.zfill(6)
    ud=np.sort(rich.date.unique()); cut=ud[int(len(ud)*0.7)]
    m=rich.merge(sc,on=["date","code"],how="inner")
    m["v10fix"]=sum(L2W[k]*m[k] for k in L2W)
    oos=m[m.date>cut].dropna(subset=["ret5"]).copy()
    print(f"OOS-clean A/B: cut={cut}, {oos.date.nunique()}日, {len(oos)}行")
    base=oos.ret5.mean(); bwin=(oos.ret5>0).mean()*100
    print(f"\n=== 第三路候选质量 (OOS-clean Top{TOPPCT:.0%}/日, T+5) ===")
    print(f"{'打分':16s}{'ret5均值':>12}{'胜率':>9}{'超额':>10}")
    print(f"{'全市场均值':16s}{base:>11.3f}%{bwin:>8.1f}%{'—':>10}")
    rows=[("v10固定复合","v10fix"),("FactorGCL(OOS-clean)","factorgcl_score")]
    out=[f"# S6 FactorGCL L1 第三路候选质量 A/B (OOS-clean)\n",
         f"cut={cut}, OOS {oos.date.nunique()}日, Top{TOPPCT:.0%}/日, T+5。市场均值 {base:+.3f}%/{bwin:.1f}%\n",
         "|打分|ret5|胜率|超额|","|---|---:|---:|---:|"]
    for name,col in rows:
        r,w=topn_perf(oos,col,TOPPCT)
        print(f"{name:16s}{r:>11.3f}%{w:>8.1f}%{r-base:>+9.3f}%")
        out.append(f"|{name}|{r:+.3f}%|{w:.1f}%|{r-base:+.3f}%|")
    (BASE/"output"/"factorgcl_l1_ab.md").write_text("\n".join(out)+
        "\n\n结论: FactorGCL 第三路候选 T+5 超额 vs v10/市场。full-pipeline 集成回测为后续。\n",encoding="utf-8")
    print(f"\n→ output/factorgcl_l1_ab.md")

if __name__=="__main__": main()
