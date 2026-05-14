#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LBC 季度重训一键脚本

步骤:
  1. 重跑 label（以 --cutoff 为 end_date）
  2. 重跑 B 版特征矩阵
  3. 训 LGB-B（skip LR）
  4. 备份旧模型到 output/archive/<timestamp>/

用法:
  python lbc_retrain.py                  # 用今天
  python lbc_retrain.py --cutoff 2026-06-30
"""
import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).parent
ARCHIVE = BASE_DIR / "output" / "archive"


def run(cmd):
    print(f"\n▶ {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=str(BASE_DIR),
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(f"  ❌ 失败 rc={r.returncode}")
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default=None,
                    help="重训截止日 YYYY-MM-DD 或 YYYYMMDD；默认今天")
    ap.add_argument("--months", type=int, default=36)
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    arc = ARCHIVE / ts
    arc.mkdir(parents=True, exist_ok=True)

    # 备份当前模型和特征
    for p in [
        "output/bottom_baseline_model_B.pkl",
        "output/bottom_features_B_36m.npz",
        "output/bottom_labels_36m.parquet",
    ]:
        src = BASE_DIR / p
        if src.exists():
            shutil.copy2(src, arc / src.name)
    print(f"[archive] → {arc}")

    py = sys.executable
    # 1. Label（使用 build_bottom_labels.py，--months 控制回看长度）
    run([py, "build_bottom_labels.py", "--months", str(args.months)])
    # 2. B 版特征
    run([py, "build_feature_matrix.py",
         "--win-left", "15", "--win-right", "0",
         "--out", "output/bottom_features_B_36m.npz"])
    # 3. 训模型
    run([py, "train_bottom_baseline.py",
         "--npz", "output/bottom_features_B_36m.npz",
         "--tag", "_B", "--skip-lr"])
    # 4. walk-forward 验证
    run([py, "train_bottom_walkforward.py",
         "--npz", "output/bottom_features_B_36m.npz", "--tag", "_B_retrain"])

    print(f"\n[完成] 重训时间戳 {ts}")
    print(f"备份位置: {arc}")
    print(f"新 walk-forward 报告: output/bottom_walkforward_B_retrain.md")


if __name__ == "__main__":
    main()
