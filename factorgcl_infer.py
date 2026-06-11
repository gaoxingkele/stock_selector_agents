#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FactorGCL L1 选股器 — 推理模块 (S1)。

提供可复用接口：
  train(panel_df) -> bundle  训练 FactorGCL 3seed 集成 + MLP(供混合) + 标准化参数
  score(bundle, feat_df, dates, codes) -> np.array  对一批(date,code)出最终分(GCL/MLP混合)
  score_date(bundle, asof) -> DataFrame[code, score]  对 as-of 日全市场打分(用富面板该日特征)

默认: 40 因子, 3 seed 集成, MLP×GCL 混合 w_mlp=0.3 (见 plan D5 / memory p2b)。
__main__: 用 factor_panel_rich 训练, 验证 OOS RankIC(~+0.057), 落最近日打分 parquet。
持久化(save/load)见 S2。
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

BASE = Path(__file__).parent
RICH = BASE / "output" / "factor_panel_rich.parquet"
SEEDS = [0,1,2]; EPOCHS = 150; LAM = 0.1; TAU = 0.2; BLEND_WMLP = 0.3


def _sector():
    try:
        import tushare as ts; from config import load_config
        ts.set_token(load_config().tushare_token)
        d = ts.pro_api().stock_basic(fields="ts_code,industry")
        return {r.ts_code.split(".")[0]: (r.industry or "NA") for r in d.itertuples()}
    except Exception:
        return {}


def _hyperedges(dates, codes, sec):
    ni, ei, e = [], [], 0; g = {}
    for i, d in enumerate(dates): g.setdefault(d, []).append(i)
    for n in g.values(): ni += n; ei += [e]*len(n); e += 1
    if sec:
        sg = {}
        for i,(d,c) in enumerate(zip(dates,codes)): sg.setdefault((d,sec.get(c,"NA")),[]).append(i)
        for n in sg.values():
            if len(n) >= 3: ni += n; ei += [e]*len(n); e += 1
    return torch.tensor([ni, ei], dtype=torch.long)


def _tpairs(dates, codes):
    by = {}
    for i,(d,c) in enumerate(zip(dates,codes)): by.setdefault(c, []).append((d,i))
    P = []
    for lst in by.values():
        lst.sort(); P += [(a[1],b[1]) for a,b in zip(lst,lst[1:])]
    return np.array(P, dtype=np.int64) if P else np.empty((0,2),np.int64)


class MLP(nn.Module):
    def __init__(s,d,h=64):
        super().__init__(); s.net=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,x,*a): return s.net(x).squeeze(-1)

class FactorGCL(nn.Module):
    def __init__(s,d,h=64):
        super().__init__(); s.enc=nn.Sequential(nn.Linear(d,h),nn.ReLU())
        s.hg1=HypergraphConv(h,h); s.hg2=HypergraphConv(h,h); s.proj=nn.Linear(h,h)
        s.head=nn.Sequential(nn.Linear(d+h,h),nn.ReLU(),nn.Linear(h,1))
    def emb(s,x,hi): return torch.relu(s.hg2(torch.relu(s.hg1(s.enc(x),hi)),hi))
    def forward(s,x,hi): z=s.emb(x,hi); return s.head(torch.cat([x,z],-1)).squeeze(-1), z


def _nce(z,proj,P,n=2048,tau=TAU):
    if len(P)==0: return torch.tensor(0.0)
    idx=P[np.random.choice(len(P),min(n,len(P)),replace=False)]
    a=F.normalize(proj(z[idx[:,0]]),dim=-1); p=F.normalize(proj(z[idx[:,1]]),dim=-1)
    return F.cross_entropy(a@p.t()/tau, torch.arange(len(a)))


def feat_cols(df):
    return [c for c in df.columns if c not in ("date","code","ret5")]


def train(panel_df, seeds=SEEDS, verbose=True):
    """训练 FactorGCL(3seed) + MLP(3seed)。返回 bundle(含 state_dicts/标准化/特征列/sector)。"""
    df = panel_df.dropna().reset_index(drop=True)
    FC = feat_cols(df)
    X = df[FC].values.astype(np.float32); mu = X.mean(0); sd = X.std(0)+1e-8; Xn=(X-mu)/sd
    y = df["ret5"].values.astype(np.float32); dts=df["date"].values; cds=df["code"].values
    sec = _sector()
    hg = _hyperedges(dts, cds, sec); P = _tpairs(dts, cds)
    Xt, yt = torch.tensor(Xn), torch.tensor(y)
    gcl_states, mlp_states = [], []
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        g = FactorGCL(len(FC)); op = torch.optim.Adam(g.parameters(),lr=0.005,weight_decay=1e-4)
        for _ in range(EPOCHS):
            g.train(); op.zero_grad(); pred,z=g(Xt,hg)
            (nn.MSELoss()(pred,yt)+LAM*_nce(z,g.proj,P)).backward(); op.step()
        gcl_states.append({k:v.clone() for k,v in g.state_dict().items()})
        torch.manual_seed(s); m=MLP(len(FC)); op=torch.optim.Adam(m.parameters(),lr=0.005,weight_decay=1e-4)
        for _ in range(EPOCHS): m.train();op.zero_grad();nn.MSELoss()(m(Xt),yt).backward();op.step()
        mlp_states.append({k:v.clone() for k,v in m.state_dict().items()})
        if verbose: print(f"  trained seed {s}")
    return {"gcl_states":gcl_states,"mlp_states":mlp_states,"mu":mu,"sd":sd,
            "feat_cols":FC,"sector":sec,"blend_wmlp":BLEND_WMLP}


def save_bundle(bundle, path):
    torch.save(bundle, path)

def load_bundle(path):
    return torch.load(path, weights_only=False)


def _daily_z(vals, dates):
    out=np.zeros(len(vals))
    for d in np.unique(dates):
        m=dates==d; r=rankdata(vals[m]); out[m]=(r-r.mean())/(r.std()+1e-9)
    return out


def score(bundle, feat_df, dates, codes):
    """对一批(date,code)出最终分 = w_mlp*MLP_z + (1-w_mlp)*GCL_z (按日 rank z-score 混合)。"""
    FC=bundle["feat_cols"]; X=feat_df[FC].values.astype(np.float32)
    Xn=(X-bundle["mu"])/bundle["sd"]; Xt=torch.tensor(Xn)
    hg=_hyperedges(dates,codes,bundle["sector"])
    gpred=np.zeros(len(Xn)); mpred=np.zeros(len(Xn))
    for st in bundle["gcl_states"]:
        g=FactorGCL(len(FC)); g.load_state_dict(st); g.eval()
        with torch.no_grad(): gpred+=g(Xt,hg)[0].numpy()
    for st in bundle["mlp_states"]:
        m=MLP(len(FC)); m.load_state_dict(st); m.eval()
        with torch.no_grad(): mpred+=m(Xt).numpy()
    gpred/=len(bundle["gcl_states"]); mpred/=len(bundle["mlp_states"])
    w=bundle["blend_wmlp"]
    return w*_daily_z(mpred,np.asarray(dates))+(1-w)*_daily_z(gpred,np.asarray(dates))


def _rankic(dates,pred,y):
    ics=[]
    for d in np.unique(dates):
        m=dates==d
        if m.sum()<20: continue
        c,_=spearmanr(pred[m],y[m])
        if np.isfinite(c): ics.append(c)
    return float(np.mean(ics)), (float(np.mean(ics)/np.std(ics)) if np.std(ics)>1e-9 else np.nan)


def main():
    t0=time.time()
    df=pd.read_parquet(RICH); df["date"]=df["date"].astype(str); df["code"]=df["code"].astype(str).str.zfill(6)
    df=df.dropna().reset_index(drop=True)
    ud=np.sort(df.date.unique()); cut=ud[int(len(ud)*0.7)]
    tr=df[df.date<=cut]; print(f"[S1] 训练 (train {len(tr)}行, ≤{cut})")
    bundle=train(tr)
    # 验证: OOS RankIC 应 ~+0.05
    oos=df[df.date>cut].reset_index(drop=True)
    sc=score(bundle, oos, oos.date.values, oos.code.values)
    ic,icir=_rankic(oos.date.values, sc, oos.ret5.values)
    print(f"[S1-验证] OOS RankIC {ic:+.4f} ICIR {icir:+.3f} (目标≈+0.05~0.06)")
    # 最近日打分落盘
    last=ud[-1]; ld=df[df.date==last].reset_index(drop=True)
    ls=score(bundle, ld, ld.date.values, ld.code.values)
    out=pd.DataFrame({"date":last,"code":ld.code.values,"factorgcl_score":ls}).sort_values("factorgcl_score",ascending=False)
    fp=BASE/"output"/f"factorgcl_scores_{last}.parquet"; out.to_parquet(fp,index=False)
    print(f"[S1] 最近日 {last} 打分 {len(out)} 股 → {fp}")
    print(f"  Top5: {out.head(5)[['code','factorgcl_score']].to_dict('records')}")
    print(f"  耗时 {time.time()-t0:.0f}s")
    ok = 0.03 <= ic <= 0.09
    print(f"[S1] 验证{'通过 ✓' if ok else '注意: OOS RankIC 偏离预期'}")


if __name__=="__main__":
    main()
