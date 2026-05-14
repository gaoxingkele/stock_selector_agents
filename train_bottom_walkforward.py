#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
局部底分类器 — Walk-forward 验证（LightGBM）

按季度切 3 折，每折都重新训一个 LGB，评估 test 段性能，给出均值/std。

折 1: train 2023Q3-2024Q2, val 2024Q3, test 2024Q4-2025Q1 (含 924)
折 2: train 2023Q3-2024Q4, val 2025Q1,  test 2025Q2-2025Q3
折 3: train 2023Q3-2025Q2, val 2025Q3,  test 2025Q4-2026Q1

输出:
  output/bottom_walkforward_<tag>.md
"""
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import average_precision_score, roc_auc_score

BASE_DIR = Path(__file__).parent

FOLDS = [
    {"name": "F1", "train_end": "20240630", "val_end": "20240930", "test_end": "20250331"},
    {"name": "F2", "train_end": "20241231", "val_end": "20250331", "test_end": "20250930"},
    {"name": "F3", "train_end": "20250630", "val_end": "20250930", "test_end": "20260331"},
]


def load_dataset(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return {"X": d["X"], "y": d["y"], "date": d["date"],
            "feature_names": list(d["feature_names"])}


def eval_top(y, p, pct):
    k = max(1, int(len(p)*pct))
    order = np.argsort(-p)
    return float(y[order[:k]].mean())


def run_fold(X, y, dates, fold):
    tr = np.where(dates <= fold["train_end"])[0]
    va = np.where((dates > fold["train_end"]) & (dates <= fold["val_end"]))[0]
    te = np.where((dates > fold["val_end"]) & (dates <= fold["test_end"]))[0]
    if len(tr) == 0 or len(va) == 0 or len(te) == 0:
        return None

    Xf = X.reshape(X.shape[0], -1)
    pw = (y[tr] == 0).sum() / max(y[tr].sum(), 1)
    d_tr = lgb.Dataset(Xf[tr], y[tr])
    d_va = lgb.Dataset(Xf[va], y[va], reference=d_tr)
    params = {
        "objective": "binary", "metric": "average_precision",
        "learning_rate": 0.05, "num_leaves": 63,
        "min_child_samples": 40,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "scale_pos_weight": pw, "verbose": -1,
    }
    model = lgb.train(params, d_tr, num_boost_round=500,
                      valid_sets=[d_tr, d_va], valid_names=["train","val"],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(0)])
    p_te = model.predict(Xf[te])
    return {
        "fold": fold["name"],
        "n_tr": len(tr), "n_va": len(va), "n_te": len(te),
        "pos_tr": int(y[tr].sum()), "pos_va": int(y[va].sum()), "pos_te": int(y[te].sum()),
        "test_pr_auc":  float(average_precision_score(y[te], p_te)) if y[te].sum()>0 else float("nan"),
        "test_roc_auc": float(roc_auc_score(y[te], p_te)) if y[te].sum()>0 else float("nan"),
        "test_p_top1":  eval_top(y[te], p_te, 0.01),
        "test_p_top5":  eval_top(y[te], p_te, 0.05),
        "test_p_top10": eval_top(y[te], p_te, 0.10),
        "test_base": float(y[te].mean()),
        "best_iter": model.best_iteration,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    print(f"[读取] {args.npz}")
    ds = load_dataset(args.npz)
    X = np.where(np.isnan(ds["X"]), 0.0, ds["X"]).astype(np.float32)
    y = ds["y"].astype(np.int32)
    dates = ds["date"]
    print(f"  X={X.shape}, y pos={y.sum()} ({y.mean()*100:.2f}%)")

    rows = []
    for fd in FOLDS:
        print(f"\n[折 {fd['name']}] train<={fd['train_end']} val<={fd['val_end']} test<={fd['test_end']}")
        r = run_fold(X, y, dates, fd)
        if r is None:
            print("  样本不足跳过"); continue
        print(f"  n_tr={r['n_tr']}(+{r['pos_tr']}) n_va={r['n_va']}(+{r['pos_va']}) "
              f"n_te={r['n_te']}(+{r['pos_te']})  best_iter={r['best_iter']}")
        print(f"  test: PR={r['test_pr_auc']:.4f} ROC={r['test_roc_auc']:.4f} "
              f"P@1%={r['test_p_top1']:.3f} P@5%={r['test_p_top5']:.3f} "
              f"base={r['test_base']:.4f}  lift@1%={r['test_p_top1']/max(r['test_base'],1e-6):.1f}x")
        rows.append(r)

    df = pd.DataFrame(rows)
    print(f"\n=== 汇总 (n_folds={len(rows)}) ===")
    for c in ["test_pr_auc","test_roc_auc","test_p_top1","test_p_top5","test_p_top10"]:
        print(f"  {c}: mean={df[c].mean():.4f}  std={df[c].std():.4f}  "
              f"values={[f'{v:.3f}' for v in df[c].tolist()]}")

    out = BASE_DIR / "output" / f"bottom_walkforward{args.tag}.md"
    lines = [f"# Walk-forward Validation (LightGBM)  [{args.npz}]", ""]
    lines += ["| Fold | train_end | n_tr | pos_tr | n_te | pos_te | PR-AUC | P@top1% | P@top5% | Lift |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['fold']} | {FOLDS[int(r['fold'][1])-1]['train_end']} | "
                     f"{r['n_tr']} | {r['pos_tr']} | {r['n_te']} | {r['pos_te']} | "
                     f"{r['test_pr_auc']:.4f} | {r['test_p_top1']:.3f} | "
                     f"{r['test_p_top5']:.3f} | {r['test_p_top1']/max(r['test_base'],1e-6):.1f}x |")
    lines += ["", f"**Summary**: PR-AUC {df.test_pr_auc.mean():.4f}±{df.test_pr_auc.std():.4f}, "
              f"P@top1% {df.test_p_top1.mean():.3f}±{df.test_p_top1.std():.3f}"]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
