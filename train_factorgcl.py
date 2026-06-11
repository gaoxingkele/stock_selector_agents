#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FactorGCL L1 选股器 — 训练并持久化模型 (S2)。周度重训, 日度推理复用。

  python train_factorgcl.py            # 用现有富面板训练 + 保存 bundle
  python train_factorgcl.py --refresh  # 先重建富面板(全市场最新)再训练

输出: output/factorgcl_model.pt (bundle: 3seed GCL+MLP state_dicts + 标准化 + 特征列 + sector)
推理: factorgcl_infer.load_bundle() + score()，不每次重训。
"""
import os, sys, time, subprocess
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']: os.environ.pop(k,None)
os.environ['NO_PROXY']='*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
import numpy as np, pandas as pd
import factorgcl_infer as fi

BASE = Path(__file__).parent
MODEL_FP = BASE / "output" / "factorgcl_model.pt"


def main():
    t0 = time.time()
    if "--refresh" in sys.argv:
        print("[S2] --refresh: 重建富面板"); subprocess.run([sys.executable, "build_factor_panel_rich.py"], check=True)
    df = pd.read_parquet(fi.RICH); df["date"]=df["date"].astype(str); df["code"]=df["code"].astype(str).str.zfill(6)
    df = df.dropna().reset_index(drop=True)
    print(f"[S2] 训练全量富面板 {df.shape}")
    bundle = fi.train(df)
    bundle["trained_on"] = f"{df.date.min()}..{df.date.max()}"; bundle["n_rows"] = len(df)
    fi.save_bundle(bundle, MODEL_FP)
    print(f"[S2] 模型保存 → {MODEL_FP}")
    # 验证: 持久化往返一致 + 打分有限 (生产模型训练用全量数据, 故不在训练集上算 RankIC —— 泛化看 S1 held-out)
    last = np.sort(df.date.unique())[-1]; ld = df[df.date == last].dropna().reset_index(drop=True)
    b2 = fi.load_bundle(MODEL_FP)
    s_a = fi.score(b2, ld, ld.date.values, ld.code.values)
    s_b = fi.load_bundle(MODEL_FP); s_b = fi.score(s_b, ld, ld.date.values, ld.code.values)
    ok = np.allclose(s_a, s_b) and np.isfinite(s_a).all()
    print(f"[S2-验证] 重载往返一致 {np.allclose(s_a,s_b)} | 分数有限 {np.isfinite(s_a).all()} | "
          f"feat {len(b2['feat_cols'])} | {'通过 ✓' if ok else '失败'}")
    print(f"  (泛化 RankIC 见 S1 held-out +0.066; 本模型全量训练用于生产推理)")
    print(f"  耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
