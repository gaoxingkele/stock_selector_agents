#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline D1 - Meta-learner 实盘推理

对 cutoff 日全市场:
  1. 跑 LBC 推理（已有 predict_bottom_today 流程）
  2. 查其他 4 方法是否命中（lbc_history/signal_*_<cutoff>.csv）
  3. 构造 6 维 meta 特征
  4. Meta-learner 推理输出 Top-N
"""
import argparse
import os, sys, io
import pickle
from pathlib import Path

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
if sys.stdout.encoding != 'utf-8':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent


def load_method_codes(cutoff, method, head_n=None):
    fp_map = {
        "xg":  f"signal_xgbull_{cutoff}.csv",
        "db":  f"precursor_dblbtm_{cutoff}.csv",
        "cl":  f"precursor_chanlun_{cutoff}.csv",
        "rs":  f"signal_rightside_{cutoff}.csv",
    }
    fp = BASE_DIR / "output" / "lbc_history" / fp_map[method]
    if not fp.exists():
        return set()
    df = pd.read_csv(fp, dtype={"code": str})
    df["code"] = df["code"].str.zfill(6)
    if head_n is not None:
        df = df.head(head_n)
    return set(df["code"].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()

    print(f"[Meta D1] 推理 {args.cutoff}")

    # 加载 LBC 当日 Top-N （已包含 1900+ 池的 lbc_prob）
    lbc_fp = BASE_DIR / "output" / "lbc_history" / f"lbc_signal_{args.cutoff}.csv"
    if not lbc_fp.exists():
        print(f"  ❌ 无 {lbc_fp}，请先跑 predict_bottom_today.py --cutoff {args.cutoff}")
        return
    # 实际上 lbc_signal CSV 只有 Top 20. 我们需要全 1900+ 个的 lbc_prob.
    # → 改读 predict_bottom_today 应该有更全的输出. 但当前 lbc_signal_xxx.csv 只 Top 20.
    # 临时方案: 直接用 Top 20 + 4 方法 binary 做 meta 重排序
    lbc_df = pd.read_csv(lbc_fp, dtype={"code": str})
    lbc_df["code"] = lbc_df["code"].str.zfill(6)
    print(f"  LBC 候选: {len(lbc_df)}")

    # 加载其他方法 (注意 head 的限制要和训练一致 - 但实际我们用全候选不限 head)
    print(f"  加载其他方法触发集合")
    xg_set = load_method_codes(args.cutoff, "xg")  # 全部 (XG-bull 通常 < 50)
    db_set = load_method_codes(args.cutoff, "db")  # 全部 (双底前驱 ~500)
    cl_set = load_method_codes(args.cutoff, "cl")  # 全部 (CL ~800)
    rs_set = load_method_codes(args.cutoff, "rs")  # 全部 (右侧 ~800)
    print(f"    XG={len(xg_set)}, DB={len(db_set)}, CL={len(cl_set)}, RS={len(rs_set)}")

    # 加载 meta 模型
    with open(BASE_DIR / "output" / "meta_model.pkl", "rb") as f:
        meta = pickle.load(f)
    model = meta["lgb"]
    print(f"  Meta model loaded ({len(meta['feature_names'])} 维)")

    # 构造 6 维特征
    rows = []
    for _, r in lbc_df.iterrows():
        c = r["code"]
        xg = 1 if c in xg_set else 0
        db = 1 if c in db_set else 0
        cl = 1 if c in cl_set else 0
        rs = 1 if c in rs_set else 0
        n = xg + db + cl + rs
        feat = [float(r["p"]), xg, db, cl, rs, n]
        meta_p = float(model.predict(np.array(feat).reshape(1, -1))[0])
        rows.append({"code": c, "name": r.get("name", ""),
                     "rec_close": float(r["rec_close"]),
                     "lbc_p": float(r["p"]),
                     "xg": xg, "db": db, "cl": cl, "rs": rs, "n_hits": n,
                     "meta_p": meta_p})

    df = pd.DataFrame(rows).sort_values("meta_p", ascending=False)
    df.to_csv(BASE_DIR / "output" / "lbc_history" / f"meta_signal_{args.cutoff}.csv",
              index=False, encoding="utf-8-sig")

    print(f"\n=== Meta-learner Top {args.top_n} ===")
    print(df.head(args.top_n)[["code","name","rec_close","lbc_p","xg","db","cl","rs","n_hits","meta_p"]].to_string(index=False))

    print(f"\n→ 保存: output/lbc_history/meta_signal_{args.cutoff}.csv")
    print(f"\n=== Meta vs LBC 排序对比 ===")
    df_lbc_top = lbc_df.sort_values("p", ascending=False).head(args.top_n)
    df_meta_top = df.head(args.top_n)
    common = set(df_lbc_top["code"]) & set(df_meta_top["code"])
    print(f"  LBC Top {args.top_n} ∩ Meta Top {args.top_n}: {len(common)} 只")
    print(f"  Meta 新加入: {sorted(set(df_meta_top['code']) - set(df_lbc_top['code']))}")
    print(f"  Meta 移除:   {sorted(set(df_lbc_top['code']) - set(df_meta_top['code']))}")


if __name__ == "__main__":
    main()
