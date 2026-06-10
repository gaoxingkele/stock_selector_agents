#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
②(首版) FactorGCL 隐藏分接元学习器 A/B — 近150日重叠区。

FactorGCL 在富面板(全市场,近150日)训练+全量推理 → 每(date,code)一个隐藏分。
元学习器 V3_60m(lambdarank) 对 Pipeline D 候选打分。在两者重叠的(date,code)上：
  比 [meta 单独] vs [meta×FactorGCL 混合] 的 Top20/日命中。
口径：候选已是预筛子集(FactorGCL 排序力可能衰减,故此为保守首版)。
定版需全市场×5年富面板把 FactorGCL 当 meta 训练特征,见 memory p2b。
"""
import os, sys, time, pickle
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import HypergraphConv

BASE=Path(__file__).parent
V3=["lbc_prob","xg_hit_0d","db_hit_0d","cl_hit_0d","rs_hit_0d","n_hits_0d",
    "xg_hit_5d","db_hit_5d","cl_hit_5d","rs_hit_5d","n_hits_5d",
    "sector_co_hits_5d","concept_max_density","real_mf_score"]


def load_sector():
    try:
        import tushare as ts; from config import load_config
        ts.set_token(load_config().tushare_token)
        d=ts.pro_api().stock_basic(fields="ts_code,industry")
        return {r.ts_code.split(".")[0]:(r.industry or "NA") for r in d.itertuples()}
    except Exception: return {}

def hyperedges(dates,codes,sec):
    ni,ei,e=[],[],0; g={}
    for i,d in enumerate(dates): g.setdefault(d,[]).append(i)
    for n in g.values(): ni+=n; ei+=[e]*len(n); e+=1
    if sec:
        sg={}
        for i,(d,c) in enumerate(zip(dates,codes)): sg.setdefault((d,sec.get(c,"NA")),[]).append(i)
        for n in sg.values():
            if len(n)>=3: ni+=n; ei+=[e]*len(n); e+=1
    return torch.tensor([ni,ei],dtype=torch.long)

class FactorGCL(nn.Module):
    def __init__(s,d,h=64):
        super().__init__(); s.enc=nn.Sequential(nn.Linear(d,h),nn.ReLU())
        s.hg1=HypergraphConv(h,h); s.hg2=HypergraphConv(h,h)
        s.head=nn.Sequential(nn.Linear(d+h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,x,hi):
        z=torch.relu(s.hg2(torch.relu(s.hg1(s.enc(x),hi)),hi)); return s.head(torch.cat([x,z],-1)).squeeze(-1)


def gcl_scores():
    """训练 FactorGCL 并对全富面板推理 → DataFrame[date,code,gcl]。"""
    df=pd.read_parquet(BASE/"output"/"factor_panel_rich.parquet")
    df["date"]=df["date"].astype(str); df["code"]=df["code"].astype(str).str.zfill(6)
    FEAT=[c for c in df.columns if c not in ("date","code","ret5")]
    df=df.dropna(subset=FEAT+["ret5"]).reset_index(drop=True)
    sec=load_sector()
    X=df[FEAT].values.astype(np.float32); X=(X-X.mean(0))/(X.std(0)+1e-8)
    y=df["ret5"].values.astype(np.float32); dts=df["date"].values; cds=df["code"].values
    ud=np.sort(np.unique(dts)); cut=ud[int(len(ud)*0.7)]; tr=dts<=cut
    Xtr,ytr=torch.tensor(X[tr]),torch.tensor(y[tr]); hg_tr=hyperedges(dts[tr],cds[tr],sec); hg_all=hyperedges(dts,cds,sec)
    torch.manual_seed(0); g=FactorGCL(len(FEAT)); op=torch.optim.Adam(g.parameters(),lr=0.005,weight_decay=1e-4)
    for _ in range(150): g.train();op.zero_grad();nn.MSELoss()(g(Xtr,hg_tr),ytr).backward();op.step()
    g.eval()
    with torch.no_grad(): s=g(torch.tensor(X),hg_all).numpy()
    return pd.DataFrame({"date":dts,"code":cds,"gcl":s})


def top20_hit(df,col):
    d=df.sort_values(["date",col],ascending=[True,False]); d=d.assign(rk=d.groupby("date").cumcount()+1)
    return d[d.rk<=20]["label"].mean()*100


def main():
    t0=time.time()
    print("[1/3] 训练 FactorGCL + 全量推理隐藏分")
    gdf=gcl_scores(); print(f"  FactorGCL 分 {len(gdf)} 行, {gdf.date.nunique()}日")

    print("[2/3] 元学习器 V3_60m(lambdarank) 打分")
    d=np.load(BASE/"output"/"meta_features_v3_60m.npz",allow_pickle=True)
    fa=list(d["feature_names"]); idx=[fa.index(f) for f in V3]
    X=d["X"].astype(np.float32)[:,idx]; y=d["y"].astype(np.int32)
    dates=d["date"].astype(str); codes=np.array([str(c).zfill(6) for c in d["code"]])
    with open(BASE/"output"/"meta_model_v3_60m.pkl","rb") as f: meta=pickle.load(f)
    ms=meta["lgb"].predict(X)
    mdf=pd.DataFrame({"date":dates,"code":codes,"label":y,"meta":ms})

    print("[3/3] 重叠区合并 + Top20 A/B")
    m=mdf.merge(gdf,on=["date","code"],how="inner")
    print(f"  重叠 {len(m)} 行, {m.date.nunique()}日, base命中 {m.label.mean()*100:.2f}%")
    # 按日 rank z-score 后混合
    for col in ["meta","gcl"]:
        z=np.zeros(len(m))
        for dt in m.date.unique():
            msk=(m.date==dt).values; r=rankdata(m.loc[msk,col]); z[msk]=(r-r.mean())/(r.std()+1e-9)
        m[col+"_z"]=z
    print(f"\n=== meta 单独 vs meta×FactorGCL 混合 (Top20/日命中, 重叠区) ===")
    rows=[]
    for w in [1.0,0.8,0.6,0.5,0.4,0.2,0.0]:
        m["blend"]=w*m["meta_z"]+(1-w)*m["gcl_z"]
        hit=top20_hit(m,"blend")
        tag="←meta单独" if w==1 else ("←纯GCL" if w==0 else "")
        rows.append((w,hit)); print(f"  w_meta={w:.1f}: Top20命中 {hit:.2f}% {tag}")
    base=top20_hit(m,"meta"); bestw,besth=max(rows,key=lambda x:x[1])
    print(f"\n  meta 单独 {base:.2f}% | 最佳混合 w_meta={bestw} {besth:.2f}% (Δ{besth-base:+.2f}pp) | 耗时 {time.time()-t0:.0f}s")
    v=f"meta+FactorGCL 混合最佳 w_meta={bestw}: {besth:.2f}% vs meta单独 {base:.2f}% (Δ{besth-base:+.2f}pp)"
    (BASE/"output"/"exp_meta_factorgcl_ab.md").write_text("# ② FactorGCL 接元学习器(重叠区首版)\n\n"+v+
        "\n\n注:重叠近150日,候选预筛子集(保守).定版需全市场×5年面板把GCL当meta训练特征。\n",encoding="utf-8")
    print(f"  → {v}")


if __name__=="__main__":
    main()
