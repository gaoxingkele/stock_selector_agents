#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2b 收尾验证：FactorGCL 作【全市场选股器】—— Top20/日选出的股前向收益好吗？

②证伪了"FactorGCL 当 meta 特征"，转向"作 L1 全市场选股器"。本脚本直接验证该用例：
OOS 期每日从全市场按各打分取 Top20，比它们的实现 ret5 均值/胜率。
对照：FactorGCL vs MLP vs v10固定复合分 vs 全市场均值(base)。
全市场富面板, CPU。
"""
import os, sys, time
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch_geometric.nn import HypergraphConv

BASE=Path(__file__).parent
L2W={"tail_n":0.45,"wvma_s":0.25,"dv_n":0.15,"dd_n":0.05}  # v10 固定(4分量)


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

class MLP(nn.Module):
    def __init__(s,d,h=64):
        super().__init__(); s.net=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,x,*a): return s.net(x).squeeze(-1)
class FactorGCL(nn.Module):
    def __init__(s,d,h=64):
        super().__init__(); s.enc=nn.Sequential(nn.Linear(d,h),nn.ReLU())
        s.hg1=HypergraphConv(h,h); s.hg2=HypergraphConv(h,h)
        s.head=nn.Sequential(nn.Linear(d+h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,x,hi):
        z=torch.relu(s.hg2(torch.relu(s.hg1(s.enc(x),hi)),hi)); return s.head(torch.cat([x,z],-1)).squeeze(-1)


def topn_perf(df, col, n=20):
    """每日按 col 取 TopN, 返回 (ret5均值, 胜率%)。"""
    d=df.sort_values(["date",col],ascending=[True,False]); d=d.assign(rk=d.groupby("date").cumcount()+1)
    top=d[d.rk<=n]
    return top["ret5"].mean(), (top["ret5"]>0).mean()*100


def main():
    t0=time.time()
    df=pd.read_parquet(BASE/"output"/"factor_panel_rich.parquet")
    df["date"]=df["date"].astype(str); df["code"]=df["code"].astype(str).str.zfill(6)
    FEAT=[c for c in df.columns if c not in ("date","code","ret5")]
    df=df.dropna(subset=FEAT+["ret5"]).reset_index(drop=True)
    sec=load_sector()
    X=df[FEAT].values.astype(np.float32); Xn=(X-X.mean(0))/(X.std(0)+1e-8)
    dts=df["date"].values; cds=df["code"].values
    ud=np.sort(np.unique(dts)); cut=ud[int(len(ud)*0.7)]; tr,te=dts<=cut,dts>cut
    yv=df["ret5"].values.astype(np.float32)
    Xtr,ytr=torch.tensor(Xn[tr]),torch.tensor(yv[tr]); hg_tr=hyperedges(dts[tr],cds[tr],sec); hg_all=hyperedges(dts,cds,sec)
    print(f"富面板 {df.shape} | train {tr.sum()}/test {te.sum()} (cut={cut})")

    torch.manual_seed(0); m=MLP(len(FEAT)); op=torch.optim.Adam(m.parameters(),lr=0.005,weight_decay=1e-4)
    for _ in range(150): m.train();op.zero_grad();nn.MSELoss()(m(Xtr),ytr).backward();op.step()
    torch.manual_seed(0); g=FactorGCL(len(FEAT)); op=torch.optim.Adam(g.parameters(),lr=0.005,weight_decay=1e-4)
    for _ in range(150): g.train();op.zero_grad();nn.MSELoss()(g(Xtr,hg_tr),ytr).backward();op.step()
    m.eval(); g.eval()
    with torch.no_grad():
        df["mlp"]=m(torch.tensor(Xn)).numpy(); df["gcl"]=g(torch.tensor(Xn),hg_all).numpy()
    df["v10fix"]=sum(L2W[k]*df[k] for k in L2W)

    oos=df[df.date.isin(set(ud[ud>cut]))].copy()
    base=oos["ret5"].mean(); basewin=(oos["ret5"]>0).mean()*100
    print(f"\n=== 全市场 Top20/日 选股器对比 (OOS {oos.date.nunique()}日, ret5) ===")
    print(f"{'打分':14s}{'Top20 ret5均值':>16}{'胜率':>10}")
    print(f"{'全市场均值(base)':14s}{base:>15.3f}%{basewin:>9.1f}%")
    rows=[("v10固定复合","v10fix"),("MLP","mlp"),("FactorGCL","gcl")]
    out=[f"# P2b 收尾: FactorGCL 全市场选股器\n\nOOS {oos.date.nunique()}日, Top20/日 ret5。base均值 {base:+.3f}%/胜率{basewin:.1f}%\n",
         "|打分|Top20 ret5均值|胜率|超额(vs base)|","|---|---:|---:|---:|"]
    for name,col in rows:
        r,w=topn_perf(oos,col)
        print(f"{name:14s}{r:>15.3f}%{w:>9.1f}%   (超额 {r-base:+.3f}%)")
        out.append(f"|{name}|{r:+.3f}%|{w:.1f}%|{r-base:+.3f}%|")
    print(f"\n耗时 {time.time()-t0:.0f}s")
    (BASE/"output"/"exp_factorgcl_selector.md").write_text("\n".join(out)+
        "\n\n结论:FactorGCL 作全市场选股器, Top20 前向收益是否超 v10/MLP/base。\n",encoding="utf-8")
    print("→ output/exp_factorgcl_selector.md")


if __name__=="__main__":
    main()
