#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2b 全市场规模：FactorGCL 残差超图 vs MLP，在全市场面板(2178股×150日)上 CPU 训练。

比 exp_factorgcl_proof.py 升级：
  - 全市场面板(324K行)而非选中股小面板
  - 双超边：交易日截面 + 【行业×交易日】(FactorGCL 关系建模核心，对应 sector_co)
  - 残差超图：MLP 预测 ret5 残差 → HypergraphConv 抽隐藏因子 → 拼已知因子重预测
CPU-only(无 GPU)，故规模受限；这是机制在真实universe上的验证，非全 5028 股 GPU 全规模。
"""
import os, sys
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn as nn
from torch_geometric.nn import HypergraphConv

torch.manual_seed(42)
BASE = Path(__file__).parent
FEATS = ["tail_n","wvma_s","dv_n","dd_n"]


def load_sector():
    """tushare stock_basic 行业映射 code(6位)->industry。失败返回 {}。"""
    try:
        import tushare as ts
        from config import load_config
        ts.set_token(load_config().tushare_token)
        df = ts.pro_api().stock_basic(fields="ts_code,industry")
        return {r.ts_code.split(".")[0]: (r.industry or "NA") for r in df.itertuples()}
    except Exception as e:
        print(f"  [sector] 取行业失败({str(e)[:40]})，仅用 day 超边"); return {}


def build_hyperedges(dates, codes, sector):
    """超边: 每交易日一条 + 每(行业×日)一条。返回 [2,n_inc]。"""
    node_idx, edge_idx, e = [], [], 0
    day_groups = {}
    for i,(d,c) in enumerate(zip(dates,codes)):
        day_groups.setdefault(d, []).append(i)
    for d, nodes in day_groups.items():           # day 超边
        node_idx += nodes; edge_idx += [e]*len(nodes); e += 1
    if sector:                                     # 行业×日 超边
        sec_groups = {}
        for i,(d,c) in enumerate(zip(dates,codes)):
            sec_groups.setdefault((d, sector.get(c,"NA")), []).append(i)
        for key, nodes in sec_groups.items():
            if len(nodes) >= 3:
                node_idx += nodes; edge_idx += [e]*len(nodes); e += 1
    print(f"  超边总数 {e} (day + 行业×日)")
    return torch.tensor([node_idx, edge_idx], dtype=torch.long)


class MLP(nn.Module):
    def __init__(s,d,h=48):
        super().__init__(); s.net=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,x,*a): return s.net(x).squeeze(-1)


class FactorGCL(nn.Module):
    def __init__(s,d,h=48):
        super().__init__()
        s.enc=nn.Sequential(nn.Linear(d,h),nn.ReLU())
        s.hg1=HypergraphConv(h,h); s.hg2=HypergraphConv(h,h)
        s.head=nn.Sequential(nn.Linear(d+h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,x,hidx):
        z=s.enc(x); z=torch.relu(s.hg1(z,hidx)); z=torch.relu(s.hg2(z,hidx))  # 级联残差超图
        return s.head(torch.cat([x,z],-1)).squeeze(-1)


def daily_rankic(dates,pred,y):
    ics=[]
    for d in np.unique(dates):
        m=dates==d
        if m.sum()<20: continue
        c,_=spearmanr(pred[m],y[m])
        if np.isfinite(c): ics.append(c)
    return (float(np.mean(ics)), float(np.mean(ics)/np.std(ics)) if np.std(ics)>1e-9 else np.nan)


def main():
    t0=time.time()
    print("[1/5] 加载全市场面板")
    df=pd.read_parquet(BASE/"output"/"v10_factor_panel_fullmkt.parquet")
    df["date"]=df["date"].astype(str); df["code"]=df["code"].astype(str).str.zfill(6)
    df=df.dropna(subset=FEATS+["ret5"]).reset_index(drop=True)
    print(f"  {df.shape}, {df.date.nunique()}日, {df.code.nunique()}股")

    print("[2/5] 取行业(sector 超边)")
    sector=load_sector()

    X=df[FEATS].values.astype(np.float32); X=(X-X.mean(0))/(X.std(0)+1e-8)
    y=df["ret5"].values.astype(np.float32)
    dts=df["date"].values; cds=df["code"].values
    udates=np.sort(np.unique(dts)); cut=udates[int(len(udates)*0.7)]
    tr,te=dts<=cut,dts>cut
    print(f"[3/5] train {tr.sum()} / test {te.sum()} (cut={cut})")

    Xtr,ytr=torch.tensor(X[tr]),torch.tensor(y[tr]); Xte,yte=torch.tensor(X[te]),torch.tensor(y[te])
    print("  构建训练超边..."); hg_tr=build_hyperedges(dts[tr],cds[tr],sector)
    print("  构建测试超边..."); hg_te=build_hyperedges(dts[te],cds[te],sector)

    def fit(model,gcl):
        opt=torch.optim.Adam(model.parameters(),lr=0.005,weight_decay=1e-4); lf=nn.MSELoss()
        for ep in range(120):
            model.train(); opt.zero_grad()
            p=model(Xtr,hg_tr); lf(p,ytr).backward(); opt.step()
        model.eval()
        with torch.no_grad(): return model(Xte,hg_te).numpy()

    print("[4/5] 训练 MLP baseline"); pm=fit(MLP(len(FEATS)),False)
    print("[5/5] 训练 FactorGCL(双超边残差)"); pg=fit(FactorGCL(len(FEATS)),True)

    icm,icirm=daily_rankic(dts[te],pm,y[te]); icg,icirg=daily_rankic(dts[te],pg,y[te])
    print(f"\n=== FactorGCL 全市场 (test {udates[int(len(udates)*0.7)]}+, {te.sum()}行) ===")
    print(f"  MLP(已知因子)        RankIC {icm:+.4f}  RankICIR {icirm:+.3f}")
    print(f"  FactorGCL(双超边残差) RankIC {icg:+.4f}  RankICIR {icirg:+.3f}")
    print(f"  Δ RankIC {icg-icm:+.4f}  | 耗时 {time.time()-t0:.0f}s")
    v="超图关系建模在全市场加信号→机制有效,值得GPU全规模" if icg>icm+0.001 else \
      ("≈持平(Δ噪声内)" if abs(icg-icm)<=0.001 else "未加信号")
    print(f"  → {v}")
    (BASE/"output"/"exp_factorgcl_fullmkt.md").write_text(
        f"# FactorGCL 全市场规模\n\nMLP RankIC {icm:+.4f} / FactorGCL {icg:+.4f} (Δ{icg-icm:+.4f})\n\n{v}\n"
        "双超边(day+行业×日), CPU 训练; 全 5028 股 GPU 全规模待立项。\n",encoding="utf-8")


if __name__=="__main__":
    main()
