#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D3 - train reverse LBC risk classifier.

Inputs:
  output/bottom_features_B_36m.npz
  output/reverse_lbc_labels_36m.npz

Outputs:
  output/reverse_lbc_model.pkl
  output/reverse_lbc_metrics.md
"""
import argparse
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BASE_DIR = Path(__file__).parent


def flatten(X):
    return X.reshape(X.shape[0], X.shape[1] * X.shape[2])


def flat_column_names(feature_names, t_len, win_left):
    cols = []
    for t in range(t_len):
        rel = t - win_left
        label = f"d{rel:+d}" if rel != 0 else "d+0"
        for fn in feature_names:
            cols.append(f"{label}__{fn}")
    return cols


def split_by_date(dates, train_end, val_end, valid):
    train = valid & (dates <= train_end)
    val = valid & (dates > train_end) & (dates <= val_end)
    test = valid & (dates > val_end)
    return np.where(train)[0], np.where(val)[0], np.where(test)[0]


def precision_at_pct(y, p, pct):
    if len(y) == 0:
        return float("nan")
    k = max(1, int(len(y) * pct))
    return float(y[np.argsort(-p)[:k]].mean())


def threshold_at_top_pct(p, pct):
    if len(p) == 0:
        return float("nan")
    k = max(1, int(len(p) * pct))
    return float(np.sort(p)[-k])


def eval_scores(y, p):
    if len(y) == 0:
        return {
            "n": 0, "pos": 0, "base": float("nan"), "pr_auc": float("nan"),
            "roc_auc": float("nan"), "p_top1": float("nan"), "p_top5": float("nan"),
        }
    return {
        "n": int(len(y)),
        "pos": int(y.sum()),
        "base": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)) if y.sum() > 0 else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "p_top1": precision_at_pct(y, p, 0.01),
        "p_top5": precision_at_pct(y, p, 0.05),
    }


def safe_pct(num, den):
    return float(num / den) if den else float("nan")


def evaluate_meta_candidate_slice(model, labels, dates, codes, valid, val_thresholds, args):
    meta_path = BASE_DIR / args.meta_features
    meta_model_path = BASE_DIR / args.meta_model
    if not meta_path.exists() or not meta_model_path.exists():
        return None, "missing meta_features or meta_model"

    meta = np.load(meta_path, allow_pickle=True)
    if len(meta["date"]) != len(labels) or not np.array_equal(meta["date"].astype(str), dates):
        return None, "meta_features are not row-aligned by date"
    if not np.array_equal(meta["code"].astype(str), codes):
        return None, "meta_features are not row-aligned by code"

    with open(meta_model_path, "rb") as f:
        meta_bundle = pickle.load(f)
    meta_p = meta_bundle["lgb"].predict(meta["X"].astype(np.float32))

    idx = np.where(valid & (dates > args.val_end))[0]
    if len(idx) == 0:
        return None, "no valid test rows"
    risk_p = model.predict(args.X_flat[idx])

    test_df = pd.DataFrame({
        "row": idx,
        "date": dates[idx],
        "y": labels[idx].astype(int),
        "meta_p": meta_p[idx],
        "risk_p": risk_p,
    })
    top_rows = (
        test_df.sort_values(["date", "meta_p"], ascending=[True, False])
        .groupby("date", sort=False)
        .head(args.meta_top_n)
        .copy()
    )
    out = {
        "n": int(len(top_rows)),
        "pos": int(top_rows["y"].sum()),
        "base": float(top_rows["y"].mean()) if len(top_rows) else float("nan"),
    }
    for name, thr in val_thresholds.items():
        killed = top_rows["risk_p"] >= thr
        risk = top_rows["y"] == 1
        nonrisk = ~risk
        out[f"{name}_threshold"] = float(thr)
        out[f"{name}_kill_rate"] = float(killed.mean()) if len(killed) else float("nan")
        out[f"{name}_risk_recall"] = safe_pct(int((killed & risk).sum()), int(risk.sum()))
        out[f"{name}_false_kill_rate"] = safe_pct(
            int((killed & nonrisk).sum()), int(nonrisk.sum())
        )
    return out, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="output/bottom_features_B_36m.npz")
    ap.add_argument("--labels", default="output/reverse_lbc_labels_36m.npz")
    ap.add_argument("--out-model", default="output/reverse_lbc_model.pkl")
    ap.add_argument("--out-report", default="output/reverse_lbc_metrics.md")
    ap.add_argument("--train-end", default="20241231")
    ap.add_argument("--val-end", default="20250630")
    ap.add_argument("--win-left", type=int, default=15)
    ap.add_argument("--num-boost-round", type=int, default=500)
    ap.add_argument("--meta-features", default="output/meta_features_36m.npz")
    ap.add_argument("--meta-model", default="output/meta_model.pkl")
    ap.add_argument("--meta-top-n", type=int, default=20)
    args = ap.parse_args()

    feat_path = BASE_DIR / args.features
    label_path = BASE_DIR / args.labels
    print(f"[load] {feat_path}")
    feat = np.load(feat_path, allow_pickle=True)
    print(f"[load] {label_path}")
    lab = np.load(label_path, allow_pickle=True)

    X = feat["X"].astype(np.float32, copy=False)
    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    y = lab["y"].astype(np.int8)
    valid = lab["valid"].astype(bool)
    dates = feat["date"].astype(str)
    codes = feat["code"].astype(str)
    if len(y) != len(X):
        raise ValueError(f"label/features row mismatch: {len(y)} vs {len(X)}")
    if "date" in lab and not np.array_equal(lab["date"].astype(str), dates):
        raise ValueError("label/features date arrays are not aligned")
    if "code" in lab and not np.array_equal(lab["code"].astype(str), codes):
        raise ValueError("label/features code arrays are not aligned")

    N, T, F = X.shape
    feature_names = list(feat["feature_names"].astype(str))
    col_names = flat_column_names(feature_names, T, args.win_left)
    Xf = flatten(X)
    args.X_flat = Xf

    itr, iva, ite = split_by_date(dates, args.train_end, args.val_end, valid)
    print(
        f"[split] train {len(itr):,}(+{int(y[itr].sum()):,}) "
        f"val {len(iva):,}(+{int(y[iva].sum()):,}) "
        f"test {len(ite):,}(+{int(y[ite].sum()):,})"
    )

    pos_weight = float((y[itr] == 0).sum() / max(int(y[itr].sum()), 1))
    dtrain = lgb.Dataset(Xf[itr], label=y[itr], feature_name=col_names)
    dval = lgb.Dataset(Xf[iva], label=y[iva], feature_name=col_names, reference=dtrain)
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 80,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "scale_pos_weight": pos_weight,
        "verbose": -1,
    }
    print("[train] LightGBM reverse-risk model")
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=args.num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(50)],
    )

    p_tr = model.predict(Xf[itr])
    p_va = model.predict(Xf[iva])
    p_te = model.predict(Xf[ite])
    m_tr = eval_scores(y[itr], p_tr)
    m_va = eval_scores(y[iva], p_va)
    m_te = eval_scores(y[ite], p_te)
    val_thresholds = {
        "top1": threshold_at_top_pct(p_va, 0.01),
        "top5": threshold_at_top_pct(p_va, 0.05),
    }

    fi = model.feature_importance(importance_type="gain")
    fi_df = pd.DataFrame({"col": col_names, "importance": fi})
    fi_df["time"] = fi_df["col"].str.split("__").str[0]
    fi_df["feat"] = fi_df["col"].str.split("__").str[1]
    feat_importance = fi_df.groupby("feat")["importance"].sum().sort_values(ascending=False)

    meta_slice, meta_error = evaluate_meta_candidate_slice(
        model, y, dates, codes, valid, val_thresholds, args
    )

    bundle = {
        "lgb": model,
        "feature_names": feature_names,
        "col_names": col_names,
        "win_left": args.win_left,
        "win_right": 0,
        "label_horizon": int(lab["horizon"]) if "horizon" in lab else 5,
        "label_threshold": float(lab["threshold"]) if "threshold" in lab else -0.10,
        "val_thresholds": val_thresholds,
        "source_features": str(feat_path),
        "source_labels": str(label_path),
    }
    out_model = BASE_DIR / args.out_model
    with open(out_model, "wb") as f:
        pickle.dump(bundle, f)

    out_report = BASE_DIR / args.out_report
    used_low = lab["used_low"].astype(bool) if "used_low" in lab else np.zeros_like(valid)
    low_valid = int((valid & used_low).sum())
    with open(out_report, "w", encoding="utf-8") as f:
        f.write("# Reverse LBC D3 Risk Classifier\n\n")
        f.write(f"- Features: `{args.features}` (`X={N}x{T}x{F}`)\n")
        f.write(f"- Labels: `{args.labels}`\n")
        f.write("- Target: `min(low[d+1..d+5]) / open[d+1] - 1 <= -0.10`\n")
        f.write(f"- Valid labels: {int(valid.sum()):,}/{N:,}; low-based: {low_valid:,}/{int(valid.sum()):,}\n")
        f.write(f"- Split: train <= {args.train_end}; val <= {args.val_end}; test > {args.val_end}\n")
        f.write(f"- Veto thresholds from validation scores: top1% >= {val_thresholds['top1']:.6f}; top5% >= {val_thresholds['top5']:.6f}\n\n")
        f.write("## Metrics\n\n")
        f.write("| Set | N | Pos | Base | PR-AUC | ROC-AUC | P@top1% | P@top5% |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for name, m in [("train", m_tr), ("val", m_va), ("test", m_te)]:
            f.write(
                f"| {name} | {m['n']:,} | {m['pos']:,} | {m['base']:.4f} | "
                f"{m['pr_auc']:.4f} | {m['roc_auc']:.4f} | "
                f"{m['p_top1']:.3f} | {m['p_top5']:.3f} |\n"
            )
        f.write("\n## D1 Meta Candidate Slice\n\n")
        if meta_slice is None:
            f.write(f"Not available: {meta_error}.\n")
        else:
            f.write(f"- Candidate definition: top {args.meta_top_n} rows per test date by existing `meta_model.pkl`.\n")
            f.write(f"- Rows: {meta_slice['n']:,}; risk positives: {meta_slice['pos']:,}; base risk: {meta_slice['base']:.4f}\n\n")
            f.write("| Veto | Threshold | Kill rate | Risk recall | False-kill rate |\n")
            f.write("|---|---:|---:|---:|---:|\n")
            for name in ["top1", "top5"]:
                f.write(
                    f"| val {name} | {meta_slice[f'{name}_threshold']:.6f} | "
                    f"{meta_slice[f'{name}_kill_rate']:.4f} | "
                    f"{meta_slice[f'{name}_risk_recall']:.4f} | "
                    f"{meta_slice[f'{name}_false_kill_rate']:.4f} |\n"
                )
        f.write("\n## Top Features\n\n")
        for feat_name, value in feat_importance.head(25).items():
            f.write(f"- {feat_name}: {value:.0f}\n")
        if low_valid < int(valid.sum()):
            f.write("\n## Label Limitation\n\n")
            f.write("Some labels used close-based fallback because local low data was unavailable.\n")
        else:
            f.write("\n## Label Limitation\n\n")
            f.write("All valid labels were built from intraday low data available in the local TDX daily bars.\n")

    print("\n[metrics]")
    for name, m in [("train", m_tr), ("val", m_va), ("test", m_te)]:
        print(
            f"  {name}: PR-AUC={m['pr_auc']:.4f} "
            f"P@top1%={m['p_top1']:.3f} P@top5%={m['p_top5']:.3f} base={m['base']:.4f}"
        )
    print(f"-> {out_model}")
    print(f"-> {out_report}")


if __name__ == "__main__":
    main()
