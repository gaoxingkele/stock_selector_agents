#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
前向裁决：对本会话(2026-06-09)存下的预测产物，用实现收益算 T+N RankIC。

覆盖：
  P1a  output/ensemble_vs_debate/ens_vs_debate_*.json
       → 对候选算 entry_date 起 T+5/T+10 实现收益(qfq)，比 ensemble_rank vs debate_rank
         谁与真实收益的 RankIC 更高 —— 裁决"辩论 vs 直接投票"。
  P2a  output/llm_news_factors/*.json (若含 entry_date 与多股 net_score)
       → net_score vs T+5 RankIC。

设计为可被 /schedule 定时 agent 直接 `python forward_eval.py` 调用并读结果。
入场后交易日不足则该 horizon 标 N/A，可随日重跑。
"""
import os, sys, json, glob
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import tushare as ts
from config import load_config

BASE = Path(__file__).parent
cfg = load_config(); ts.set_token(cfg.tushare_token); pro = ts.pro_api()
HOR = [5, 10]


def _ts_code(code):
    code = str(code).zfill(6)
    if code.startswith(("43","83","87","88","82","920")): return code+".BJ"
    if code.startswith(("6","9")): return code+".SH"
    return code+".SZ"


def fwd_return(code, entry_date, n):
    """entry_date 起前向 n 个交易日的 qfq 收益%。不足返回 None。"""
    try:
        df = ts.pro_bar(ts_code=_ts_code(code), adj="qfq", freq="D",
                        start_date=entry_date, end_date="20260901")
    except Exception:
        return None
    if df is None or len(df) < 2: return None
    df = df.sort_values("trade_date").reset_index(drop=True)
    base = df[df.trade_date >= entry_date]
    if len(base) < 1: return None
    entry = float(base.iloc[0]["close"])
    fwd = base[base.trade_date > entry_date].reset_index(drop=True)
    if len(fwd) < n: return None
    return (float(fwd.iloc[n-1]["close"]) - entry) / entry * 100


def eval_ens_vs_debate(fp, lines):
    rec = json.loads(Path(fp).read_text(encoding="utf-8"))
    entry = rec["entry_date"]; cands = rec["candidates"]
    ens, deb = rec["ensemble_score"], rec["debate_score"]
    lines.append(f"\n## P1a 辩论 vs ensemble  (入场 {entry}, 文件 {Path(fp).name})")
    for n in HOR:
        rets = {c: fwd_return(c, entry, n) for c in cands}
        codes = [c for c in cands if rets[c] is not None]
        if len(codes) < 5:
            lines.append(f"- T+{n}: 交易日不足({len(codes)}/{len(cands)} 就绪)，N/A"); continue
        r = [rets[c] for c in codes]
        ic_e,_ = spearmanr([ens[c] for c in codes], r)
        ic_d,_ = spearmanr([deb[c] for c in codes], r)
        winner = "辩论" if ic_d > ic_e else ("投票" if ic_e > ic_d else "平")
        lines.append(f"- T+{n}: ensemble RankIC {ic_e:+.3f} | debate RankIC {ic_d:+.3f} "
                     f"| **{winner}更准** (Δ{ic_d-ic_e:+.3f}); 实现收益均值 {np.mean(r):+.1f}%")
        # 命中：两侧 Top3 实际收益
        for tag, sc in [("ensemble", ens), ("debate", deb)]:
            top3 = sorted(codes, key=lambda c:-sc[c])[:3]
            lines.append(f"    {tag} Top3 实现 T+{n}: " +
                         ", ".join(f"{cands[c]} {rets[c]:+.1f}%" for c in top3))


def eval_news_factor(fp, lines):
    rec = json.loads(Path(fp).read_text(encoding="utf-8"))
    rows = rec if isinstance(rec, list) else [rec]
    dated = [r for r in rows if r.get("entry_date") and r.get("net_score") is not None]
    if len(dated) < 5:
        lines.append(f"\n## P2a 新闻因子 ({Path(fp).name}): 缺入场日或样本<5，跳过(需带日期的批量run)")
        return
    lines.append(f"\n## P2a 新闻因子 net_score vs T+5 ({Path(fp).name})")
    for n in HOR:
        codes = [r for r in dated if fwd_return(r["code"], r["entry_date"], n) is not None]
        if len(codes) < 5: lines.append(f"- T+{n}: 不足"); continue
        ns = [r["net_score"] for r in codes]
        rr = [fwd_return(r["code"], r["entry_date"], n) for r in codes]
        ic,_ = spearmanr(ns, rr)
        lines.append(f"- T+{n}: net_score RankIC {ic:+.3f} (n={len(codes)})")


def main():
    lines = [f"# 前向裁决报告  (运行于 {pd.Timestamp.now():%Y-%m-%d})", ""]
    p1a = sorted(glob.glob(str(BASE/"output"/"ensemble_vs_debate"/"ens_vs_debate_*.json")))
    p2a = sorted(glob.glob(str(BASE/"output"/"llm_news_factors"/"*.json")))
    if not p1a and not p2a:
        lines.append("无存档预测产物。")
    for fp in p1a: eval_ens_vs_debate(fp, lines)
    for fp in p2a: eval_news_factor(fp, lines)
    out = "\n".join(lines)
    print(out)
    (BASE/"output"/"forward_eval_report.md").write_text(out, encoding="utf-8")
    print(f"\n报告 → {BASE/'output'/'forward_eval_report.md'}")


if __name__ == "__main__":
    main()
