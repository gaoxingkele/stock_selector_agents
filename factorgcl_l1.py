#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FactorGCL L1 第三路候选注入 (S4)。

读 output/factorgcl_scores_all.parquet (predict_factorgcl_scores.py 产), 按 as_of 日取
Top factorgcl_l1_toppct 的股, 并入 L1 merged 候选(source=factorgcl)。
data_engine.L1_quant_filter / historical_backtest 在 gated(config.factorgcl_l1_enabled)下调用。

打分映射: FactorGCL 池内 rank → quant_score_v10 区间 [50,100], 使其经 Phase3 综合分
竞争(top 最强→100, top池底→50), 不直接碾压双轮。flag 默认关, 文件缺失/异常静默跳过。
"""
import os
from pathlib import Path
import pandas as pd

_BASE = Path(__file__).parent
# 分数表路径可经 env 覆盖(A/B 用 OOS-clean 分数避免 look-ahead)
_SCORES_FP = Path(os.environ.get("FACTORGCL_SCORES_FP", _BASE / "output" / "factorgcl_scores_all.parquet"))
_cache = None


def _load():
    global _cache
    if _cache is None:
        if not _SCORES_FP.exists():
            _cache = pd.DataFrame(columns=["date", "code", "factorgcl_score"])
        else:
            df = pd.read_parquet(_SCORES_FP)
            df["date"] = df["date"].astype(str); df["code"] = df["code"].astype(str).str.zfill(6)
            _cache = df
    return _cache


def inject_factorgcl_candidates(merged: dict, cfg, as_of: str = None,
                                 universe_codes=None, verbose: bool = False) -> int:
    """把当日 FactorGCL Top N% 并入 merged(就地)。返回新增候选数。flag 由调用方判定。"""
    df = _load()
    if df.empty:
        if verbose: print("  [FactorGCL L1] 分数表缺失, 跳过")
        return 0
    day = df[df.date == as_of] if (as_of and (df.date == as_of).any()) else df[df.date == df.date.max()]
    if universe_codes is not None:
        uset = set(str(c).zfill(6) for c in universe_codes)
        day = day[day.code.isin(uset)]
    if len(day) == 0:
        return 0
    toppct = float(getattr(cfg, "factorgcl_l1_toppct", 0.05))
    n_top = max(1, int(len(day) * toppct))
    top = day.nlargest(n_top, "factorgcl_score").sort_values("factorgcl_score", ascending=False).reset_index(drop=True)
    added = 0
    for rk, r in top.iterrows():
        code = str(r["code"]).zfill(6)
        qs = 50.0 + 50.0 * (1 - rk / max(len(top) - 1, 1))   # 池内 rank → [50,100]
        if code in merged:
            merged[code]["factorgcl_score"] = float(r["factorgcl_score"])
            merged[code]["factorgcl_hit"] = True
        else:
            merged[code] = {"code": code, "source": "factorgcl",
                            "factorgcl_score": float(r["factorgcl_score"]), "factorgcl_hit": True,
                            "quant_score": qs, "quant_score_v8": qs, "quant_score_v10": qs,
                            "pattern_score": 0, "pattern_exclude": False,
                            "pattern_tags": [], "pattern_list": [], "rps20": 0, "rps60": 0}
            added += 1
    if verbose:
        print(f"  [FactorGCL L1] {day.date.iloc[0]} 池 {len(day)} → Top{n_top}({toppct:.0%}), 新增 {added} 只候选")
    return added
