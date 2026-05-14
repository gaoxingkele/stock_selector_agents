#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
局部底分类器 — P2: 1D-CNN (简易 TCN)

输入张量: (N, T=16, F=36) → permute 到 (N, F, T) 作为 channels × time
简易 CNN：3 层 conv1d（kernel=3, dilation 1/2/4） + global avg pool + MLP 头

相比 LightGBM baseline, CNN 能捕捉:
  - 时序相邻性（MA 交叉、指标趋势反转的几何形态）
  - 多尺度模式（放量拐头 + 随后几日跟随）

输出:
  output/bottom_tcn_metrics.md
  output/bottom_tcn_model.pt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, roc_auc_score

BASE_DIR = Path(__file__).parent

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TCN(nn.Module):
    def __init__(self, n_feat=36, t_len=16, channels=(64, 96, 128), dropout=0.2):
        super().__init__()
        layers = []
        in_c = n_feat
        for i, c in enumerate(channels):
            d = 2 ** i  # 1, 2, 4
            pad = (3 - 1) * d // 2  # same padding for kernel=3
            layers += [
                nn.Conv1d(in_c, c, kernel_size=3, padding=pad, dilation=d),
                nn.BatchNorm1d(c),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            in_c = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(channels[-1], 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (B, F, T)
        h = self.features(x)
        h = self.pool(h).squeeze(-1)
        logit = self.head(h).squeeze(-1)
        return logit


def load_dataset(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return {
        "X": d["X"].astype(np.float32),
        "y": d["y"].astype(np.int32),
        "date": d["date"],
        "feature_names": list(d["feature_names"]),
    }


def split_by_date(dates, train_end, val_end):
    tr = np.where(dates <= train_end)[0]
    va = np.where((dates > train_end) & (dates <= val_end))[0]
    te = np.where(dates > val_end)[0]
    return tr, va, te


def normalize_features(X_train, X_val, X_test):
    """对每个 feature（F 维）做 robust 归一化：median / MAD"""
    # X shape (N, T, F)
    # 用 train 统计量
    flat = X_train.reshape(-1, X_train.shape[-1])  # (N*T, F)
    # NaN → 0 先
    flat = np.where(np.isnan(flat), 0.0, flat)
    med = np.nanmedian(flat, axis=0)
    mad = np.nanmedian(np.abs(flat - med), axis=0) + 1e-6

    def _norm(X):
        X = np.where(np.isnan(X), 0.0, X)
        return ((X - med) / (mad * 1.4826)).astype(np.float32)

    return _norm(X_train), _norm(X_val), _norm(X_test), med, mad


def eval_model(model, loader):
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            logit = model(x)
            p = torch.sigmoid(logit).cpu().numpy()
            ps.append(p); ys.append(y.numpy())
    p = np.concatenate(ps); y = np.concatenate(ys)
    pr = average_precision_score(y, p) if y.sum() > 0 else float("nan")
    roc = roc_auc_score(y, p) if y.sum() > 0 else float("nan")
    order = np.argsort(-p)
    def p_at_top(pct):
        k = max(1, int(len(p)*pct))
        return float(y[order[:k]].mean())
    return {
        "pr_auc": float(pr), "roc_auc": float(roc),
        "prec@top1%": p_at_top(0.01),
        "prec@top5%": p_at_top(0.05),
        "prec@top10%": p_at_top(0.10),
        "n": len(y), "pos_rate": float(y.mean()),
    }, p, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="output/bottom_features_A_36m.npz")
    ap.add_argument("--train-end", default="20241231")
    ap.add_argument("--val-end", default="20250630")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="输出文件名后缀")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[读取] {args.npz}")
    ds = load_dataset(args.npz)
    X, y, dates = ds["X"], ds["y"], ds["date"]
    N, T, F_ = X.shape
    print(f"  X={X.shape} y pos={y.sum()} ({y.mean()*100:.2f}%)")

    itr, iva, ite = split_by_date(dates, args.train_end, args.val_end)
    print(f"  train {len(itr)}  val {len(iva)}  test {len(ite)}")
    print(f"  train pos={y[itr].sum()}  val pos={y[iva].sum()}  test pos={y[ite].sum()}")

    Xtr, Xva, Xte = X[itr], X[iva], X[ite]
    ytr, yva, yte = y[itr], y[iva], y[ite]

    Xtr, Xva, Xte, med, mad = normalize_features(Xtr, Xva, Xte)
    # permute to (N, F, T)
    Xtr = np.transpose(Xtr, (0, 2, 1))
    Xva = np.transpose(Xva, (0, 2, 1))
    Xte = np.transpose(Xte, (0, 2, 1))

    def mk_loader(X_, y_, shuffle):
        ds_ = TensorDataset(torch.from_numpy(X_), torch.from_numpy(y_.astype(np.float32)))
        return DataLoader(ds_, batch_size=args.batch, shuffle=shuffle,
                          num_workers=0, pin_memory=False)
    tr_loader = mk_loader(Xtr, ytr, True)
    va_loader = mk_loader(Xva, yva, False)
    te_loader = mk_loader(Xte, yte, False)

    # pos_weight: (neg/pos) 放大正样本 loss
    pos_weight = (ytr == 0).sum() / max(ytr.sum(), 1)
    print(f"  pos_weight = {pos_weight:.2f}")

    # 模型
    model = TCN(n_feat=F_, t_len=T, dropout=args.dropout).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] TCN 参数数 {n_params/1e3:.1f}k")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=DEVICE))

    best_val_pr = -1.0
    best_state = None
    log = []
    print(f"\n[训练] epochs={args.epochs}  batch={args.batch}  lr={args.lr}  device={DEVICE}")
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0; n_batch = 0
        t0 = time.time()
        for x, yy in tr_loader:
            x, yy = x.to(DEVICE), yy.to(DEVICE)
            opt.zero_grad()
            logit = model(x)
            loss = criterion(logit, yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += loss.item(); n_batch += 1
        sch.step()
        tr_loss = tot_loss / max(n_batch, 1)

        m_va, _, _ = eval_model(model, va_loader)
        elapsed = time.time() - t0
        log.append({"epoch": ep, "loss": tr_loss, **m_va})
        print(f"  ep{ep:02d} loss={tr_loss:.4f}  val PR={m_va['pr_auc']:.4f} "
              f"ROC={m_va['roc_auc']:.4f}  P@top1%={m_va['prec@top1%']:.3f}  "
              f"({elapsed:.1f}s)")

        if m_va["pr_auc"] > best_val_pr:
            best_val_pr = m_va["pr_auc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    print(f"\n[最佳 val PR-AUC] {best_val_pr:.4f}")
    model.load_state_dict(best_state)

    print("\n=== 最终评估 ===")
    m_tr, _, _ = eval_model(model, tr_loader)
    m_va, _, _ = eval_model(model, va_loader)
    m_te, _, _ = eval_model(model, te_loader)
    for name, m in [("train", m_tr), ("val", m_va), ("test", m_te)]:
        print(f"{name}: PR={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} "
              f"P@top1%={m['prec@top1%']:.3f} P@top5%={m['prec@top5%']:.3f}")

    # 保存
    out_pt = BASE_DIR / "output" / f"bottom_tcn_model{args.tag}.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "feature_names": ds["feature_names"],
        "norm_median": med, "norm_mad": mad,
        "T": T, "F": F_,
        "metrics": {"train": m_tr, "val": m_va, "test": m_te},
    }, out_pt)
    print(f"→ {out_pt}")

    out_md = BASE_DIR / "output" / f"bottom_tcn_metrics{args.tag}.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(f"# Local-Bottom Classifier TCN\n\n")
        f.write(f"- Dataset: {args.npz}  |  N={N}  T={T}  F={F_}\n")
        f.write(f"- Split: train ≤ {args.train_end}  |  val ≤ {args.val_end}  |  test > {args.val_end}\n")
        f.write(f"- Hyperparams: epochs={args.epochs} batch={args.batch} lr={args.lr} dropout={args.dropout}\n\n")
        f.write(f"## Metrics\n\n")
        f.write(f"| Set | PR-AUC | ROC-AUC | P@top1% | P@top5% | P@top10% |\n")
        f.write(f"|---|---:|---:|---:|---:|---:|\n")
        for name, m in [("train", m_tr), ("val", m_va), ("test", m_te)]:
            f.write(f"| {name} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | "
                    f"{m['prec@top1%']:.3f} | {m['prec@top5%']:.3f} | "
                    f"{m['prec@top10%']:.3f} |\n")
        f.write("\n## Epoch log\n\n")
        for row in log:
            f.write(f"- ep{row['epoch']:02d}: loss={row['loss']:.4f} "
                    f"val PR={row['pr_auc']:.4f} P@top1%={row['prec@top1%']:.3f}\n")
    print(f"→ {out_md}")


if __name__ == "__main__":
    main()
