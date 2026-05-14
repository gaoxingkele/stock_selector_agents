#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D1 - Meta-learner 特征矩阵构建

策略：以 LBC 数据集（149万样本，3 年）为基底，
对每个 (date, code) 样本附加：
  - lbc_prob: LBC LGB-B 模型预测概率（连续）
  - xg_hit: XG-bull 触发标志（0/1）
  - db_hit: 双底前驱触发标志
  - cl_hit: Chanlun 向上一笔起点标志
  - rs_hit: 右侧交易触发标志
  - n_hits: 4 个非 LBC 方法命中数

label = LBC 原始 label（已为 11 日中心最低 + 20 日干净上涨）
"""
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent


def load_method_keys(parquet_fp, label_filter=None):
    """读 parquet 返回 (date, code) 集合"""
    if not parquet_fp.exists():
        print(f"  ! 缺 {parquet_fp}")
        return set()
    df = pd.read_parquet(parquet_fp)
    if label_filter is not None:
        df = df[df.label == label_filter]
    return set(zip(df["date"].astype(str), df["code"].astype(str).str.zfill(6)))


def main():
    print("[1/5] 加载 LBC 数据集 + 模型")
    d = np.load(BASE_DIR / "output" / "bottom_features_B_36m.npz", allow_pickle=True)
    X_lbc = d["X"].astype(np.float32)   # (N, 16, 36)
    y_lbc = d["y"].astype(np.int8)
    dates = d["date"].astype(str)
    codes = np.array([str(c).zfill(6) for c in d["code"]])
    feat_names = list(d["feature_names"])
    N = len(y_lbc)
    print(f"  LBC 样本: N={N}, pos={int(y_lbc.sum())} ({y_lbc.mean()*100:.2f}%)")

    with open(BASE_DIR / "output" / "bottom_baseline_model_B.pkl", "rb") as f:
        bundle = pickle.load(f)
    lbc_model = bundle["lgb"]

    print("[2/5] LBC 全样本预测（149万 × 576 维）")
    t0 = time.time()
    Xf = X_lbc.reshape(N, -1)
    Xf = np.where(np.isnan(Xf), 0.0, Xf)
    lbc_probs = lbc_model.predict(Xf, num_threads=4)
    print(f"  完成耗时 {time.time()-t0:.1f}s, p mean={lbc_probs.mean():.4f}, max={lbc_probs.max():.4f}")

    print("[3/5] 加载其他 4 个方法的触发集合")
    xg_set  = load_method_keys(BASE_DIR / "output" / "xg_bull_labels_60m.parquet")
    db_set  = load_method_keys(BASE_DIR / "output" / "double_bottom_labels_60m.parquet")
    cl_set  = load_method_keys(BASE_DIR / "output" / "chanlun_labels_60m.parquet")
    rs_set  = load_method_keys(BASE_DIR / "output" / "right_side_labels_60m.parquet")
    print(f"  XG-bull: {len(xg_set)}, 双底: {len(db_set)}, Chanlun: {len(cl_set)}, 右侧: {len(rs_set)}")

    print("[4/5] 对 LBC 样本逐一标记其他方法命中")
    t0 = time.time()
    xg_hit = np.zeros(N, dtype=np.int8)
    db_hit = np.zeros(N, dtype=np.int8)
    cl_hit = np.zeros(N, dtype=np.int8)
    rs_hit = np.zeros(N, dtype=np.int8)
    for i in range(N):
        key = (dates[i], codes[i])
        if key in xg_set:  xg_hit[i] = 1
        if key in db_set:  db_hit[i] = 1
        if key in cl_set:  cl_hit[i] = 1
        if key in rs_set:  rs_hit[i] = 1
        if (i+1) % 200000 == 0:
            print(f"  {i+1}/{N}  耗时 {time.time()-t0:.1f}s")
    n_hits = (xg_hit + db_hit + cl_hit + rs_hit).astype(np.int8)
    print(f"  命中分布: 0={int((n_hits==0).sum())}, 1={int((n_hits==1).sum())}, "
          f"2={int((n_hits==2).sum())}, ≥3={int((n_hits>=3).sum())}")
    print(f"  各方法命中数: XG={xg_hit.sum()}, DB={db_hit.sum()}, "
          f"CL={cl_hit.sum()}, RS={rs_hit.sum()}")

    # 在 LBC 正样本中，多方法命中分布
    pos_mask = y_lbc == 1
    print(f"\n  LBC 正样本中（n={int(pos_mask.sum())}）:")
    print(f"    XG 同时命中: {int(xg_hit[pos_mask].sum())} ({xg_hit[pos_mask].mean()*100:.1f}%)")
    print(f"    DB 同时命中: {int(db_hit[pos_mask].sum())} ({db_hit[pos_mask].mean()*100:.1f}%)")
    print(f"    CL 同时命中: {int(cl_hit[pos_mask].sum())} ({cl_hit[pos_mask].mean()*100:.1f}%)")
    print(f"    RS 同时命中: {int(rs_hit[pos_mask].sum())} ({rs_hit[pos_mask].mean()*100:.1f}%)")

    print("[5/5] 保存元特征矩阵")
    X_meta = np.column_stack([lbc_probs, xg_hit, db_hit, cl_hit, rs_hit, n_hits]).astype(np.float32)
    meta_feat_names = ["lbc_prob", "xg_hit", "db_hit", "cl_hit", "rs_hit", "n_hits"]
    out = BASE_DIR / "output" / "meta_features_36m.npz"
    np.savez_compressed(out,
        X=X_meta, y=y_lbc, code=codes, date=dates,
        feature_names=np.array(meta_feat_names))
    print(f"→ {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
