#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2b 完整版 (CPU)：FactorGCL 残差超图 + 时序对比学习 + 多 seed，全市场。

补齐之前 CPU 版省掉的 FactorGCL 真正 novelty：
  - 时序残差对比学习(InfoNCE)：同股相邻交易日的隐藏因子互为正样本(时序一致),
    in-batch 其它为负 → 让隐藏因子捕捉稳定的截面结构(而非逐日噪声)
  - 多 seed(3) 取均值±std → 回应"RankICIR 不稳"caveat
全市场面板(~5000股) + 双超边(交易日 + 行业×日)。CPU-only, 慢一点但能跑。
"""
import os, sys, time
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HypergraphConv

BASE = Path(__file__).parent
FEATS = ["tail_n","wvma_s","dv_n","dd_n"]
SEEDS = [0, 1, 2]
EPOCHS = 150
LAMBDA_CL = 0.1
TAU = 0.2


def load_sector():
    try:
        import tushare as ts
        from config import load_config
        ts.set_token(load_config().tushare_token)
        df = ts.pro_api().stock_basic(fields="ts_code,industry")
        return {r.ts_code.split(".")[0]: (r.industry or "NA") for r in df.itertuples()}
    except Exception:
        return {}


def build_hyperedges(dates, codes, sector):
    node_idx, edge_idx, e = [], [], 0
    g = {}
    for i, d in enumerate(dates): g.setdefault(d, []).append(i)
    for d, nodes in g.items():
        node_idx += nodes; edge_idx += [e]*len(nodes); e += 1
    if sector:
        sg = {}
        for i,(d,c) in enumerate(zip(dates,codes)): sg.setdefault((d,sector.get(c,"NA")),[]).append(i)
        for nodes in sg.values():
            if len(nodes) >= 3: node_idx += nodes; edge_idx += [e]*len(nodes); e += 1
    return torch.tensor([node_idx, edge_idx], dtype=torch.long), e


def temporal_pairs(dates, codes):
    """同股相邻交易日的行下标对 (anchor, positive)，供对比学习。"""
    by = {}
    for i,(d,c) in enumerate(zip(dates,codes)): by.setdefault(c, []).append((d,i))
    pairs = []
    for c, lst in by.items():
        lst.sort()
        for a,b in zip(lst, lst[1:]): pairs.append((a[1], b[1]))
    return np.array(pairs, dtype=np.int64) if pairs else np.empty((0,2),dtype=np.int64)


class FactorGCL(nn.Module):
    def __init__(s,d,h=48):
        super().__init__()
        s.enc=nn.Sequential(nn.Linear(d,h),nn.ReLU())
        s.hg1=HypergraphConv(h,h); s.hg2=HypergraphConv(h,h)
        s.proj=nn.Linear(h,h)                       # 对比学习投影头
        s.head=nn.Sequential(nn.Linear(d+h,h),nn.ReLU(),nn.Linear(h,1))
    def embed(s,x,hidx):
        z=s.enc(x); z=torch.relu(s.hg1(z,hidx)); z=torch.relu(s.hg2(z,hidx)); return z
    def forward(s,x,hidx):
        z=s.embed(x,hidx); return s.head(torch.cat([x,z],-1)).squeeze(-1), z


class MLP(nn.Module):
    def __init__(s,d,h=48):
        super().__init__(); s.net=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,x,*a): return s.net(x).squeeze(-1)


def info_nce(z, proj, pairs, n_sample=2048, tau=TAU):
    """时序一致 InfoNCE：采样 anchor-positive 对，in-batch 负样本。"""
    if len(pairs)==0: return torch.tensor(0.0)
    idx = pairs[np.random.choice(len(pairs), min(n_sample,len(pairs)), replace=False)]
    a = F.normalize(proj(z[idx[:,0]]), dim=-1)
    p = F.normalize(proj(z[idx[:,1]]), dim=-1)
    logits = a @ p.t() / tau                        # [B,B], 对角=正
    labels = torch.arange(len(a))
    return F.cross_entropy(logits, labels)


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
    df=pd.read_parquet(BASE/"output"/"v10_factor_panel_fullmkt.parquet")
    df["date"]=df["date"].astype(str); df["code"]=df["code"].astype(str).str.zfill(6)
    df=df.dropna(subset=FEATS+["ret5"]).reset_index(drop=True)
    print(f"面板 {df.shape}, {df.date.nunique()}日, {df.code.nunique()}股")
    sector=load_sector(); print(f"行业映射 {len(sector)} 股")

    X=df[FEATS].values.astype(np.float32); X=(X-X.mean(0))/(X.std(0)+1e-8)
    y=df["ret5"].values.astype(np.float32); dts=df["date"].values; cds=df["code"].values
    ud=np.sort(np.unique(dts)); cut=ud[int(len(ud)*0.7)]; tr,te=dts<=cut,dts>cut
    Xtr,ytr=torch.tensor(X[tr]),torch.tensor(y[tr]); Xte=torch.tensor(X[te])
    hg_tr,ne_tr=build_hyperedges(dts[tr],cds[tr],sector); hg_te,_=build_hyperedges(dts[te],cds[te],sector)
    pairs=temporal_pairs(dts[tr],cds[tr])
    print(f"train {tr.sum()}/test {te.sum()} | 超边 {ne_tr} | 时序正样本对 {len(pairs)}")

    # MLP baseline (单次)
    torch.manual_seed(0); m=MLP(len(FEATS)); opt=torch.optim.Adam(m.parameters(),lr=0.005,weight_decay=1e-4)
    for _ in range(EPOCHS): m.train();opt.zero_grad();nn.MSELoss()(m(Xtr),ytr).backward();opt.step()
    m.eval()
    with torch.no_grad(): icm,icirm=daily_rankic(dts[te],m(Xte).numpy(),y[te])
    print(f"\nMLP baseline: RankIC {icm:+.4f} ICIR {icirm:+.3f}")

    # FactorGCL + 对比学习, 多 seed
    res=[]
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        g=FactorGCL(len(FEATS)); opt=torch.optim.Adam(g.parameters(),lr=0.005,weight_decay=1e-4)
        for ep in range(EPOCHS):
            g.train();opt.zero_grad()
            pred,z=g(Xtr,hg_tr)
            loss=nn.MSELoss()(pred,ytr)+LAMBDA_CL*info_nce(z,g.proj,pairs)
            loss.backward();opt.step()
        g.eval()
        with torch.no_grad():
            pg,_=g(Xte,hg_te); ic,icir=daily_rankic(dts[te],pg.numpy(),y[te])
        res.append((ic,icir)); print(f"  seed{sd}: RankIC {ic:+.4f} ICIR {icir:+.3f}")

    ics=[r[0] for r in res]; icirs=[r[1] for r in res]
    print(f"\n=== P2b 完整版 (CPU, 对比学习+多seed) ===")
    print(f"  MLP                 RankIC {icm:+.4f}  ICIR {icirm:+.3f}")
    print(f"  FactorGCL(3seed均)  RankIC {np.mean(ics):+.4f}±{np.std(ics):.4f}  ICIR {np.mean(icirs):+.3f}")
    print(f"  Δ RankIC {np.mean(ics)-icm:+.4f}  | 耗时 {time.time()-t0:.0f}s")
    out=f"# P2b 完整 CPU 版 (对比学习+多seed)\n\nMLP RankIC {icm:+.4f}\nFactorGCL {np.mean(ics):+.4f}±{np.std(ics):.4f} (Δ{np.mean(ics)-icm:+.4f})\nICIR {icirm:+.3f}→{np.mean(icirs):+.3f}\n\nCPU 全市场, 双超边+InfoNCE 时序对比, 3 seed。证明 P2b 可 CPU 跑完整版。\n"
    (BASE/"output"/"exp_factorgcl_full_cpu.md").write_text(out,encoding="utf-8")
    print(f"→ output/exp_factorgcl_full_cpu.md")


if __name__=="__main__":
    main()
