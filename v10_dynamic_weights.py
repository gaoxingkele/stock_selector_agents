#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1b 生产化：从全市场面板算 v10 动态因子权重(最近滚动 RankICIR)，写 v10_dynamic_weights.json。

设计(防 look-ahead)：用 build_v10_factor_panel.py 产的全市场面板，取【最近 roll 个有前向收益的
信号日】算各分量 RankICIR(clip≥0)，归一分配 0.90 给 tail/wvma/dv/dd，qsv6 固定 0.10。
面板信号日已截到 today-6(前向 T+5 完整)，故权重只反映已知收益的近期 regime，无未来泄漏。

周期性运行(重建面板后)刷新权重。factor_lib.get_v10_weights() 在 config.v10_dynamic_weight 开启时读它。
用法: python v10_dynamic_weights.py [--roll 40]
"""
import sys, json, argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
PANEL = BASE / "output" / "v10_factor_panel_fullmkt.parquet"
OUT = BASE / "output" / "v10_dynamic_weights.json"
COMP4 = ["tail_n", "wvma_s", "dv_n", "dd_n"]   # 动态分配 0.90 的 4 分量
QSV6_W = 0.10


def daily_ic(df, col):
    out = {}
    for d, g in df.groupby("date"):
        g = g.dropna(subset=[col, "ret5"])
        if len(g) < 20 or g[col].std() < 1e-9: continue
        c, _ = spearmanr(g[col], g["ret5"])
        if np.isfinite(c): out[d] = float(c)
    return out


def compute_weights(roll=40):
    if not PANEL.exists():
        raise FileNotFoundError(f"缺面板 {PANEL}，先跑 build_v10_factor_panel.py")
    df = pd.read_parquet(PANEL)
    df["date"] = df["date"].astype(str)
    dates = sorted(df.date.unique())
    win = dates[-roll:]                       # 最近 roll 个信号日(均有前向收益)
    sub = df[df.date.isin(win)]
    icir = {}
    for c in COMP4:
        ic = list(daily_ic(sub, c).values())
        icir[c] = max(0.0, np.mean(ic) / np.std(ic)) if len(ic) >= 5 and np.std(ic) > 1e-9 else 0.0
    tot = sum(icir.values())
    if tot < 1e-9:
        # 全失效 → 回退固定相对比例
        base = {"tail_n":0.45,"wvma_s":0.25,"dv_n":0.15,"dd_n":0.05}
        wj = {c: base[c]/sum(base.values()) for c in COMP4}
    else:
        wj = {c: icir[c] / tot for c in COMP4}
    weights = {c: round(0.90 * wj[c], 4) for c in COMP4}
    weights["qsv6"] = QSV6_W
    rec = {"computed": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "roll": roll, "window": f"{win[0]}..{win[-1]}",
           "rolling_rankicir": {c: round(icir[c], 3) for c in COMP4},
           "weights": weights}
    OUT.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--roll", type=int, default=60)
    rec = compute_weights(ap.parse_args().roll)
    print(f"窗口 {rec['window']} | 滚动 RankICIR {rec['rolling_rankicir']}")
    print(f"动态权重: {rec['weights']}")
    print(f"(固定基准: tail0.45/wvma0.25/dv0.15/qsv6 0.10/dd0.05)")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
