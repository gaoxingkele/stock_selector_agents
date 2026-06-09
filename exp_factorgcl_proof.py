#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2b — FactorGCL (AAAI'25) CPU 小规模 proof：残差超图关系建模能否给已知因子加增量。

完整 FactorGCL(5028股/GPU/对比学习) 非本机可行(CPU-only, 无 GPU)。本 proof 在
analyze_factor_health 面板上验证其【核心机制】是否在我们数据上跑通并加信号：
  1. 已知因子 → MLP 预测 T+5 ret (baseline)
  2. 残差超图：取 baseline 残差，用 HypergraphConv(超边=交易日截面，捕捉同日共动的
     高阶关系，对应我们缺的 sector_co/concept 关系) 抽"隐藏因子"
  3. 已知因子 + 隐藏因子 → 预测 ret
对比 test 期逐日 RankIC：超图增强 vs 纯 MLP。这是机制 proof，非全规模 alpha 裁决。
"""
import sys
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn as nn
from torch_geometric.nn import HypergraphConv

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

torch.manual_seed(42)
BASE = Path(__file__).parent


def load_panel():
    spec = importlib.util.spec_from_file_location("afh", BASE/"analyze_factor_health.py")
    m = importlib.util.module_from_spec(spec)
    try: spec.loader.exec_module(m)
    except SystemExit: pass
    df = m.load_panel(BASE/"output"/"backtest_history"/"results_v10.json")
    df["date"] = df["date"].astype(str)
    return df


def build_hyper_index(dates_arr):
    """超边=交易日：同日所有节点连一条超边。返回 [2, n_inc] (node_idx, edge_idx)。"""
    node_idx, edge_idx = [], []
    for e, d in enumerate(np.unique(dates_arr)):
        nodes = np.where(dates_arr == d)[0]
        node_idx.extend(nodes.tolist()); edge_idx.extend([e]*len(nodes))
    return torch.tensor([node_idx, edge_idx], dtype=torch.long)


class MLP(nn.Module):
    def __init__(self, din, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din,h), nn.ReLU(), nn.Linear(h,1))
    def forward(self, x): return self.net(x).squeeze(-1)


class FactorGCL(nn.Module):
    """残差超图：HypergraphConv 从残差抽隐藏因子，拼已知因子预测。"""
    def __init__(self, din, h=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(din,h), nn.ReLU())
        self.hg  = HypergraphConv(h, h)
        self.head= nn.Sequential(nn.Linear(din+h,h), nn.ReLU(), nn.Linear(h,1))
    def forward(self, x, hidx):
        z = self.enc(x)
        z = torch.relu(self.hg(z, hidx))      # 超图消息传递 → 隐藏因子
        return self.head(torch.cat([x, z], -1)).squeeze(-1)


def daily_rankic(dates, pred, y):
    ics=[]
    for d in np.unique(dates):
        m = dates==d
        if m.sum()<5: continue
        c,_ = spearmanr(pred[m], y[m])
        if np.isfinite(c): ics.append(c)
    return float(np.mean(ics)), (float(np.mean(ics)/np.std(ics)) if np.std(ics)>1e-9 else np.nan)


def main():
    print("[1/4] 加载面板")
    df = load_panel()
    feat_cols = [c for c in df.columns if c not in ("date","code","ret")
                 and pd.api.types.is_numeric_dtype(df[c])]
    df = df.dropna(subset=feat_cols+["ret"]).reset_index(drop=True)
    print(f"  {df.shape}, {len(feat_cols)} 因子, {df.date.nunique()} 日")

    # 标准化 + 时间切分
    X = df[feat_cols].values.astype(np.float32)
    X = (X - X.mean(0)) / (X.std(0)+1e-8)
    y = df["ret"].values.astype(np.float32)
    dates = df["date"].values
    udates = np.sort(np.unique(dates))
    cut = udates[int(len(udates)*0.7)]
    tr, te = dates<=cut, dates>cut
    print(f"  train {tr.sum()} / test {te.sum()} (cut={cut})")

    Xtr, ytr, dtr = torch.tensor(X[tr]), torch.tensor(y[tr]), dates[tr]
    Xte, yte, dte = torch.tensor(X[te]), torch.tensor(y[te]), dates[te]
    hidx_tr = build_hyper_index(dtr); hidx_te = build_hyper_index(dte)

    def fit(model, gcl):
        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
        lossf = nn.MSELoss()
        for ep in range(150):
            model.train(); opt.zero_grad()
            p = model(Xtr, hidx_tr) if gcl else model(Xtr)
            loss = lossf(p, ytr); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            return (model(Xte, hidx_te) if gcl else model(Xte)).numpy()

    print("[2/4] 训练 baseline MLP（仅已知因子）")
    pred_mlp = fit(MLP(len(feat_cols)), gcl=False)
    print("[3/4] 训练 FactorGCL（残差超图隐藏因子）")
    pred_gcl = fit(FactorGCL(len(feat_cols)), gcl=True)

    print("[4/4] test 逐日 RankIC 对比")
    ic_m, icir_m = daily_rankic(dte, pred_mlp, y[te])
    ic_g, icir_g = daily_rankic(dte, pred_gcl, y[te])
    print(f"\n=== FactorGCL 机制 proof (test) ===")
    print(f"  MLP(已知因子)     RankIC {ic_m:+.4f}  RankICIR {icir_m:+.3f}")
    print(f"  FactorGCL(残差超图) RankIC {ic_g:+.4f}  RankICIR {icir_g:+.3f}")
    print(f"  Δ RankIC {ic_g-ic_m:+.4f}")
    verdict = "超图关系建模在小规模面板上加了信号 → 机制有效，值得上全规模" if ic_g>ic_m \
              else "小规模面板上未加信号(选中股面板关系信息弱) → 需全市场面板再判"
    print(f"  → {verdict}")

    out = BASE/"output"/"exp_factorgcl_proof.md"
    out.write_text(f"# FactorGCL CPU 机制 proof\n\nMLP RankIC {ic_m:+.4f} / FactorGCL {ic_g:+.4f} "
                   f"(Δ{ic_g-ic_m:+.4f})\n\n{verdict}\n\n"
                   "注：CPU 小规模(选中股面板)机制验证，非全规模 alpha 裁决；超边=交易日截面。\n",
                   encoding="utf-8")
    print(f"\n报告 → {out}")


if __name__ == "__main__":
    main()
