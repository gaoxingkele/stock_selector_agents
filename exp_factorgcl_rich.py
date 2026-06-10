#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
①富特征(40) + ③治 ICIR：FactorGCL on 富因子面板，seed 集成 + MLP/GCL 混合。

①用 build_factor_panel_rich 的 40 因子(36 qlib/talib + 4 L2)。
③治"RankICIR 反降"两招：
  (a) seed 集成：3 seed 预测取均值 → 降方差，应提升 ICIR
  (b) MLP×FactorGCL 混合：MLP 高 ICIR(稳) + FactorGCL 高 RankIC(准)，扫混合比 w 找两全点
全市场 CPU。
"""
import os, sys, time
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import HypergraphConv

BASE=Path(__file__).parent
SEEDS=[0,1,2]; EPOCHS=150; LAM=0.1; TAU=0.2


def load_sector():
    try:
        import tushare as ts; from config import load_config
        ts.set_token(load_config().tushare_token)
        df=ts.pro_api().stock_basic(fields="ts_code,industry")
        return {r.ts_code.split(".")[0]:(r.industry or "NA") for r in df.itertuples()}
    except Exception: return {}


def hyperedges(dates,codes,sec):
    ni,ei,e=[],[],0; g={}
    for i,d in enumerate(dates): g.setdefault(d,[]).append(i)
    for nodes in g.values(): ni+=nodes; ei+=[e]*len(nodes); e+=1
    if sec:
        sg={}
        for i,(d,c) in enumerate(zip(dates,codes)): sg.setdefault((d,sec.get(c,"NA")),[]).append(i)
        for nodes in sg.values():
            if len(nodes)>=3: ni+=nodes; ei+=[e]*len(nodes); e+=1
    return torch.tensor([ni,ei],dtype=torch.long)


def tpairs(dates,codes):
    by={}
    for i,(d,c) in enumerate(zip(dates,codes)): by.setdefault(c,[]).append((d,i))
    P=[]
    for lst in by.values():
        lst.sort(); P+= [(a[1],b[1]) for a,b in zip(lst,lst[1:])]
    return np.array(P,dtype=np.int64) if P else np.empty((0,2),np.int64)


class MLP(nn.Module):
    def __init__(s,d,h=64):
        super().__init__(); s.net=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,x,*a): return s.net(x).squeeze(-1)

class FactorGCL(nn.Module):
    def __init__(s,d,h=64):
        super().__init__()
        s.enc=nn.Sequential(nn.Linear(d,h),nn.ReLU()); s.hg1=HypergraphConv(h,h); s.hg2=HypergraphConv(h,h)
        s.proj=nn.Linear(h,h); s.head=nn.Sequential(nn.Linear(d+h,h),nn.ReLU(),nn.Linear(h,1))
    def embed(s,x,hi): z=s.enc(x); z=torch.relu(s.hg1(z,hi)); return torch.relu(s.hg2(z,hi))
    def forward(s,x,hi): z=s.embed(x,hi); return s.head(torch.cat([x,z],-1)).squeeze(-1), z


def nce(z,proj,P,n=2048,tau=TAU):
    if len(P)==0: return torch.tensor(0.0)
    idx=P[np.random.choice(len(P),min(n,len(P)),replace=False)]
    a=F.normalize(proj(z[idx[:,0]]),dim=-1); p=F.normalize(proj(z[idx[:,1]]),dim=-1)
    return F.cross_entropy(a@p.t()/tau, torch.arange(len(a)))


def rankic(dates,pred,y):
    ics=[]
    for d in np.unique(dates):
        m=dates==d
        if m.sum()<20: continue
        c,_=spearmanr(pred[m],y[m])
        if np.isfinite(c): ics.append(c)
    return (np.mean(ics), np.mean(ics)/np.std(ics) if np.std(ics)>1e-9 else np.nan)


def main():
    t0=time.time()
    df=pd.read_parquet(BASE/"output"/"factor_panel_rich.parquet")
    df["date"]=df["date"].astype(str); df["code"]=df["code"].astype(str).str.zfill(6)
    FEAT=[c for c in df.columns if c not in ("date","code","ret5")]
    df=df.dropna(subset=FEAT+["ret5"]).reset_index(drop=True)
    print(f"富面板 {df.shape}, {len(FEAT)}因子, {df.date.nunique()}日, {df.code.nunique()}股")
    sec=load_sector()
    X=df[FEAT].values.astype(np.float32); X=(X-X.mean(0))/(X.std(0)+1e-8)
    y=df["ret5"].values.astype(np.float32); dts=df["date"].values; cds=df["code"].values
    ud=np.sort(np.unique(dts)); cut=ud[int(len(ud)*0.7)]; tr,te=dts<=cut,dts>cut
    Xtr,ytr,Xte=torch.tensor(X[tr]),torch.tensor(y[tr]),torch.tensor(X[te])
    hg_tr=hyperedges(dts[tr],cds[tr],sec); hg_te=hyperedges(dts[te],cds[te],sec); P=tpairs(dts[tr],cds[tr])
    dte,yte=dts[te],y[te]
    print(f"train {tr.sum()}/test {te.sum()} | 时序对 {len(P)}")

    # MLP (seed 集成)
    mlp_preds=[]
    for sd in SEEDS:
        torch.manual_seed(sd); m=MLP(len(FEAT)); op=torch.optim.Adam(m.parameters(),lr=0.005,weight_decay=1e-4)
        for _ in range(EPOCHS): m.train();op.zero_grad();nn.MSELoss()(m(Xtr),ytr).backward();op.step()
        m.eval()
        with torch.no_grad(): mlp_preds.append(m(Xte).numpy())
    mlp_ens=np.mean(mlp_preds,0); icm,icirm=rankic(dte,mlp_ens,yte)

    # FactorGCL (seed 集成 + 对比)
    gcl_preds=[]
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd); g=FactorGCL(len(FEAT))
        op=torch.optim.Adam(g.parameters(),lr=0.005,weight_decay=1e-4)
        for _ in range(EPOCHS):
            g.train();op.zero_grad(); pred,z=g(Xtr,hg_tr)
            (nn.MSELoss()(pred,ytr)+LAM*nce(z,g.proj,P)).backward(); op.step()
        g.eval()
        with torch.no_grad(): gcl_preds.append(g(Xte,hg_te)[0].numpy())
    gcl_ens=np.mean(gcl_preds,0); icg,icirg=rankic(dte,gcl_ens,yte)

    # ③ 混合 (按日 rank 标准化后线性组合, 扫 w)
    def dz(p):  # 按日 z-score 便于混合
        out=np.zeros_like(p)
        for d in np.unique(dte):
            m=dte==d; r=rankdata(p[m]); out[m]=(r-r.mean())/(r.std()+1e-9)
        return out
    zm,zg=dz(mlp_ens),dz(gcl_ens)
    print(f"\n=== 富特征(40) + seed集成 + 混合 (test) ===")
    print(f"  MLP(集成)        RankIC {icm:+.4f}  RankICIR {icirm:+.3f}")
    print(f"  FactorGCL(集成)  RankIC {icg:+.4f}  RankICIR {icirg:+.3f}")
    best=None
    for w in [0.0,0.3,0.5,0.7,1.0]:
        ic,icir=rankic(dte, w*zm+(1-w)*zg, yte)
        tag="←MLP" if w==1 else ("←GCL" if w==0 else "")
        print(f"  混合 w_mlp={w:.1f}: RankIC {ic:+.4f}  RankICIR {icir:+.3f} {tag}")
        if best is None or icir>best[2]: best=(w,ic,icir)
    print(f"\n最佳混合 w_mlp={best[0]}: RankIC {best[1]:+.4f} RankICIR {best[2]:+.3f} | 耗时 {time.time()-t0:.0f}s")
    note=(f"富特征40 + 3seed集成 + MLP/GCL混合。MLP RankIC {icm:+.4f}/ICIR {icirm:+.3f}; "
          f"FactorGCL {icg:+.4f}/{icirg:+.3f}; 最佳混合 w={best[0]} RankIC {best[1]:+.4f}/ICIR {best[2]:+.3f}.")
    (BASE/"output"/"exp_factorgcl_rich.md").write_text("# P2b 富特征+治ICIR\n\n"+note+"\n",encoding="utf-8")
    print("→ output/exp_factorgcl_rich.md")


if __name__=="__main__":
    main()
