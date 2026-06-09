#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train V2 + V3 meta models on 5y (60m) features.

Output:
  output/meta_model_v2_60m.pkl
  output/meta_model_v3_60m.pkl
  output/meta_60m_metrics.md
"""
import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent

# Walk-forward splits for 5y data (2021-05 ~ 2026-03)
TRAIN_END = "20240630"   # ~3y train
VAL_END   = "20250630"   # 1y val
# test = >20250630 (~9 mo)


def eval_top(y, p, pct):
    k = max(1, int(len(p)*pct))
    return float(y[np.argsort(-p)[:k]].mean())


def train_lgb(X_tr, y_tr, X_va, y_va, feats, objective="binary", dt_tr=None, dt_va=None):
    """objective='binary'(原) 或 'lambdarank'(按日分组优化 Top20/日排序，已 A/B 验证胜出
    见 exp_lambdarank_ab.py / memory meta_lambdarank_wins)。lambdarank 需传 dt_tr/dt_va 日期分组。"""
    common = {"learning_rate":0.05,"num_leaves":7,"max_depth":4,
              "min_child_samples":50,"feature_fraction":0.9,
              "bagging_fraction":0.8,"bagging_freq":3,"verbose":-1}
    if objective == "lambdarank":
        otr = np.argsort(dt_tr, kind="stable"); ova = np.argsort(dt_va, kind="stable")
        gtr = np.unique(dt_tr[otr], return_counts=True)[1]
        gva = np.unique(dt_va[ova], return_counts=True)[1]
        d_tr = lgb.Dataset(X_tr[otr], label=y_tr[otr], group=gtr, feature_name=feats)
        d_va = lgb.Dataset(X_va[ova], label=y_va[ova], group=gva, feature_name=feats, reference=d_tr)
        params = {**common, "objective":"lambdarank","metric":"ndcg",
                  "ndcg_eval_at":[20],"label_gain":[0,1]}
    else:
        pw = (y_tr == 0).sum() / max(y_tr.sum(), 1)
        d_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=feats)
        d_va = lgb.Dataset(X_va, label=y_va, feature_name=feats, reference=d_tr)
        params = {**common, "objective":"binary","metric":"average_precision",
                  "scale_pos_weight":pw}
    return lgb.train(params, d_tr, num_boost_round=400,
                      valid_sets=[d_va], valid_names=["val"],
                      callbacks=[lgb.early_stopping(40, verbose=False)])


def evalset(model, X, y, name):
    p = model.predict(X)
    return {
        "split": name, "n": len(y), "pos": int(y.sum()),
        "pr": average_precision_score(y, p) if y.sum()>0 else np.nan,
        "roc": roc_auc_score(y, p) if y.sum()>0 else np.nan,
        "p_top1":  eval_top(y, p, 0.01),
        "p_top5":  eval_top(y, p, 0.05),
        "p_top10": eval_top(y, p, 0.10),
        "base": float(y.mean()),
    }


def train_one(npz_path, version, feature_subset_fn, out_pkl, out_md_lines, objective="binary"):
    print(f"\n=== {version} on {npz_path.name} ===")
    d = np.load(npz_path, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int32)
    dates = d["date"].astype(str)
    feat_all = list(d["feature_names"])
    print(f"  X={X.shape} y pos={int(y.sum())} feat={len(feat_all)}")

    feats, idx = feature_subset_fn(feat_all)
    Xs = X[:, idx]
    print(f"  using {len(feats)} feats: {feats}")

    itr = np.where(dates <= TRAIN_END)[0]
    iva = np.where((dates > TRAIN_END) & (dates <= VAL_END))[0]
    ite = np.where(dates > VAL_END)[0]
    print(f"  train {len(itr)}(+{int(y[itr].sum())})  "
          f"val {len(iva)}(+{int(y[iva].sum())})  test {len(ite)}(+{int(y[ite].sum())})")

    print(f"  objective={objective}")
    model = train_lgb(Xs[itr], y[itr], Xs[iva], y[iva], feats,
                      objective=objective, dt_tr=dates[itr], dt_va=dates[iva])
    rows = [evalset(model, Xs[ite], y[ite], "test"),
            evalset(model, Xs[iva], y[iva], "val"),
            evalset(model, Xs[itr], y[itr], "train")]

    out_md_lines.append(f"\n## {version}\n")
    out_md_lines.append(f"- 数据: {npz_path.name}, 维度: {len(feats)}\n")
    out_md_lines.append(f"- Train: {len(itr)}(+{int(y[itr].sum())})  "
                        f"Val: {len(iva)}(+{int(y[iva].sum())})  "
                        f"Test: {len(ite)}(+{int(y[ite].sum())})\n\n")
    out_md_lines.append("| split | n | pos | PR-AUC | ROC | P@1% | P@5% | P@10% | base | lift@1% |\n")
    out_md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in rows:
        lift = r["p_top1"] / max(r["base"], 1e-6)
        line = (f"| {r['split']} | {r['n']} | {r['pos']} | {r['pr']:.4f} | {r['roc']:.4f} | "
                f"{r['p_top1']:.3f} | {r['p_top5']:.3f} | {r['p_top10']:.3f} | "
                f"{r['base']:.4f} | {lift:.1f}x |\n")
        out_md_lines.append(line)
        print(f"  {r['split']:<5}  PR={r['pr']:.4f}  P@1%={r['p_top1']:.3f}  lift={lift:.1f}x")

    if version == "V2_60m":
        bundle = {"lgb": model, "feature_names": feats, "feature_idx_in_v2": idx, "objective": objective}
    else:
        bundle = {"lgb": model, "feature_names": feats, "feature_idx_in_v3": idx, "objective": objective}
    with open(out_pkl, "wb") as f:
        pickle.dump(bundle, f)
    print(f"  → {out_pkl}")


def v2_features(all_feats):
    target = ["lbc_prob","xg_hit_0d","db_hit_0d","cl_hit_0d","rs_hit_0d","n_hits_0d",
              "xg_hit_5d","db_hit_5d","cl_hit_5d","rs_hit_5d","n_hits_5d","mf_proxy"]
    target = [f for f in target if f in all_feats]
    idx = [all_feats.index(f) for f in target]
    return target, idx


def v3_features(all_feats):
    target = ["lbc_prob","xg_hit_0d","db_hit_0d","cl_hit_0d","rs_hit_0d","n_hits_0d",
              "xg_hit_5d","db_hit_5d","cl_hit_5d","rs_hit_5d","n_hits_5d",
              "sector_co_hits_5d","concept_max_density","real_mf_score"]
    target = [f for f in target if f in all_feats]
    idx = [all_feats.index(f) for f in target]
    return target, idx


def v3_no_rs_features(all_feats):
    """V3 去掉 rs_hit_0d / rs_hit_5d（RightSide 已淘汰，inference 永远 0，
    避免训练/推理分布不一致）。12 维。"""
    target = ["lbc_prob","xg_hit_0d","db_hit_0d","cl_hit_0d","n_hits_0d",
              "xg_hit_5d","db_hit_5d","cl_hit_5d","n_hits_5d",
              "sector_co_hits_5d","concept_max_density","real_mf_score"]
    target = [f for f in target if f in all_feats]
    idx = [all_feats.index(f) for f in target]
    return target, idx


def main():
    md = ["# 5y Meta Model Training Metrics\n"]
    md.append(f"- Train ≤ {TRAIN_END}, Val ≤ {VAL_END}, Test > {VAL_END}\n")

    train_one(BASE/"output"/"meta_features_v2_60m.npz", "V2_60m",
              v2_features, BASE/"output"/"meta_model_v2_60m.pkl", md)
    train_one(BASE/"output"/"meta_features_v3_60m.npz", "V3_60m",
              v3_features, BASE/"output"/"meta_model_v3_60m.pkl", md,
              objective="lambdarank")   # P0: 口径对齐 Top20/日排序 (A/B 验证胜出)
    train_one(BASE/"output"/"meta_features_v3_60m.npz", "V3_60m_no_rs",
              v3_no_rs_features, BASE/"output"/"meta_model_v3_60m_no_rs.pkl", md)

    out_md = BASE / "output" / "meta_60m_metrics.md"
    out_md.write_text("".join(md), encoding="utf-8")
    print(f"\n→ {out_md}")


if __name__ == "__main__":
    main()
