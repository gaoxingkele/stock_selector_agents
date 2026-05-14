#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D2.0 任务 A + B - 元学习器特征 V2

新增维度:
  A 时间宽容化: 在 ±5 日窗口内是否被其他方法命中（4 个 _5d binary + n_hits_5d）
  B 资金流代理 (V1): vol_ratio_5_20 × ret_5d 强度（来自 LBC 36 维）

输出 12 维特征:
  原 6 维: lbc_prob, xg_hit_0d, db_hit_0d, cl_hit_0d, rs_hit_0d, n_hits_0d
  新 5 维: xg_hit_5d, db_hit_5d, cl_hit_5d, rs_hit_5d, n_hits_5d
  新 1 维: mf_proxy
"""
import pickle
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent


def date_in_window(d_str, target_set_by_code, window=5):
    """
    target_set_by_code: dict[code] -> sorted list of dates
    给定 (d, code) 检查是否有 ±window 日内的命中
    """
    pass  # placeholder, we'll do batch differently


def main():
    print("[1/6] 加载 LBC 数据集 + 模型 + 特征")
    d = np.load(BASE_DIR / "output" / "bottom_features_B_60m.npz", allow_pickle=True)
    X_lbc = d["X"].astype(np.float32)
    y_lbc = d["y"].astype(np.int8)
    dates = d["date"].astype(str)
    codes = np.array([str(c).zfill(6) for c in d["code"]])
    feat_names = list(d["feature_names"])
    N = len(y_lbc)
    print(f"  LBC 样本: N={N}, pos={int(y_lbc.sum())}")

    with open(BASE_DIR / "output" / "bottom_baseline_model_B.pkl", "rb") as f:
        bundle = pickle.load(f)
    lbc_model = bundle["lgb"]

    print("[2/6] LBC 全样本预测")
    t0 = time.time()
    Xf = X_lbc.reshape(N, -1)
    Xf = np.where(np.isnan(Xf), 0.0, Xf)
    lbc_probs = lbc_model.predict(Xf, num_threads=4)
    print(f"  耗时 {time.time()-t0:.1f}s")

    print("[3/6] 提取 mf_proxy（vol_ratio_5_20 × ret_5d，d+0 时刻）")
    # X_lbc shape (N, 16, 36), 取最后一帧 (idx=15) = d+0
    last = X_lbc[:, -1, :]   # (N, 36)
    vol_idx = feat_names.index("vol_ratio_5_20")
    ret_idx = feat_names.index("ret_5d")
    mf_proxy = (last[:, vol_idx] * last[:, ret_idx]).astype(np.float32)
    mf_proxy = np.where(np.isnan(mf_proxy), 0.0, mf_proxy)
    print(f"  mf_proxy stats: mean={mf_proxy.mean():.4f}, std={mf_proxy.std():.4f}, "
          f"min={mf_proxy.min():.4f}, max={mf_proxy.max():.4f}")

    print("[4/6] 加载 4 个方法的触发集合 (按 code 分组日期)")
    method_dates = {}  # method_name -> dict[code] -> sorted np.array of date strings
    for name, fp_name in [
        ("xg", "xg_bull_labels_60m.parquet"),
        ("db", "double_bottom_labels_60m.parquet"),
        ("cl", "chanlun_labels_60m.parquet"),
        ("rs", "right_side_labels_60m.parquet"),
    ]:
        fp = BASE_DIR / "output" / fp_name
        if not fp.exists():
            method_dates[name] = {}
            continue
        df = pd.read_parquet(fp)
        df["code"] = df["code"].astype(str).str.zfill(6)
        df["date"] = df["date"].astype(str)
        d_by_code = {c: np.array(sorted(g["date"].unique()))
                     for c, g in df.groupby("code")}
        method_dates[name] = d_by_code
        print(f"  {name}: {len(df)} rows / {len(d_by_code)} codes")

    print("[5/6] 计算 0d binary 和 ±5d binary")
    t0 = time.time()
    xg_hit_0d = np.zeros(N, dtype=np.int8); xg_hit_5d = np.zeros(N, dtype=np.int8)
    db_hit_0d = np.zeros(N, dtype=np.int8); db_hit_5d = np.zeros(N, dtype=np.int8)
    cl_hit_0d = np.zeros(N, dtype=np.int8); cl_hit_5d = np.zeros(N, dtype=np.int8)
    rs_hit_0d = np.zeros(N, dtype=np.int8); rs_hit_5d = np.zeros(N, dtype=np.int8)

    # 把 dates 转成 datetime 数组（一次性）
    dt_lbc = pd.to_datetime(dates, format="%Y%m%d")

    # 预先把每个方法的 dates 转成 datetime
    method_dts = {}
    for name in ("xg", "db", "cl", "rs"):
        method_dts[name] = {c: pd.to_datetime(arr, format="%Y%m%d")
                              for c, arr in method_dates[name].items()}

    five_days = pd.Timedelta(days=8)  # 5 个交易日 ~= 7-8 自然日

    for i in range(N):
        c = codes[i]
        d_i = dt_lbc[i]
        for name, hit_0d_arr, hit_5d_arr in [
            ("xg", xg_hit_0d, xg_hit_5d),
            ("db", db_hit_0d, db_hit_5d),
            ("cl", cl_hit_0d, cl_hit_5d),
            ("rs", rs_hit_0d, rs_hit_5d),
        ]:
            arr_dt = method_dts[name].get(c)
            if arr_dt is None or len(arr_dt) == 0:
                continue
            # 0d
            if (arr_dt == d_i).any():
                hit_0d_arr[i] = 1
            # ±5d
            mask = (arr_dt >= d_i - five_days) & (arr_dt <= d_i + five_days)
            if mask.any():
                hit_5d_arr[i] = 1
        if (i+1) % 200000 == 0:
            print(f"  {i+1}/{N}  耗时 {time.time()-t0:.1f}s")

    n_hits_0d = (xg_hit_0d + db_hit_0d + cl_hit_0d + rs_hit_0d).astype(np.int8)
    n_hits_5d = (xg_hit_5d + db_hit_5d + cl_hit_5d + rs_hit_5d).astype(np.int8)

    print(f"\n  0d 命中分布: 0={int((n_hits_0d==0).sum())}, 1={int((n_hits_0d==1).sum())}, ≥2={int((n_hits_0d>=2).sum())}")
    print(f"  5d 命中分布: 0={int((n_hits_5d==0).sum())}, 1={int((n_hits_5d==1).sum())}, ≥2={int((n_hits_5d>=2).sum())}")

    # 在 LBC 正样本中各方法 5d 重合率
    pos = y_lbc == 1
    print(f"\n  LBC 正样本 (n={int(pos.sum())}) 中 ±5d 命中率:")
    for name, arr in [("xg", xg_hit_5d), ("db", db_hit_5d), ("cl", cl_hit_5d), ("rs", rs_hit_5d)]:
        rate = arr[pos].mean() * 100
        print(f"    {name}_5d: {int(arr[pos].sum())} ({rate:.1f}%)")

    print("[6/6] 保存 V2 元特征")
    X_meta = np.column_stack([
        lbc_probs,
        xg_hit_0d, db_hit_0d, cl_hit_0d, rs_hit_0d, n_hits_0d,
        xg_hit_5d, db_hit_5d, cl_hit_5d, rs_hit_5d, n_hits_5d,
        mf_proxy,
    ]).astype(np.float32)
    feat_names_v2 = [
        "lbc_prob",
        "xg_hit_0d", "db_hit_0d", "cl_hit_0d", "rs_hit_0d", "n_hits_0d",
        "xg_hit_5d", "db_hit_5d", "cl_hit_5d", "rs_hit_5d", "n_hits_5d",
        "mf_proxy",
    ]
    out = BASE_DIR / "output" / "meta_features_v2_60m.npz"
    np.savez_compressed(out,
        X=X_meta, y=y_lbc, code=codes, date=dates,
        feature_names=np.array(feat_names_v2))
    print(f"→ {out}  ({out.stat().st_size/1e6:.1f} MB), {len(feat_names_v2)} 维")


if __name__ == "__main__":
    main()
