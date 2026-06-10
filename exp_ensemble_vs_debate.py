#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1a — 链路A 辩论 vs 简单 ensemble 对照 harness (ICML 2024 Smit et al. 警示落地)

学界证据：默认多智能体辩论(MAD)不可靠地胜过 self-consistency/ensembling。
本 harness 检验链路A 的"E1-E7 辩论"是否真比"同面板直接投票"强：
  run_debate 内建对照 —— round1=各模型独立(=ensemble 基线)，final=辩论后(=debate)。
同面板/同数据/同提示，唯一差别是辩论是否发生。

口径：给面板 N 只候选(名称+5/20日收益+最新新闻标题)做 T+5 上行排序。
  ensemble_rank = round1 各模型排名的 Borda 聚合
  debate_rank   = final  各模型排名的 Borda 聚合
本会话出"分歧度"(两聚合是否不同) + 存候选(含入场日)供前向 RankIC 裁决。

用法: python exp_ensemble_vs_debate.py [--models deepseek,glm,doubao,qwen]
"""
import os, sys, json, re, argparse
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import akshare as ak
from config import load_config
from llm_client import LLMClient
from data_engine import DataEngine
import gap_fill_tushare

BASE = Path(__file__).parent
OUT = BASE / "output" / "ensemble_vs_debate"

CANDIDATES = {
    "600519":"贵州茅台","300750":"宁德时代","002460":"赣锋锂业","600036":"招商银行",
    "000858":"五粮液","002594":"比亚迪","601318":"中国平安","300059":"东方财富",
}

# 题材/小盘篮(模型更易分歧)，--basket theme 启用
THEME_BASKET = {
    "688256":"寒武纪","300383":"光环新网","002896":"中大力德","300624":"万兴科技",
    "688041":"海光信息","301389":"隆扬电子","002664":"信质集团","300476":"胜宏科技",
}


def enrich(de, code):
    try:
        d = de._tdx.daily(symbol=code)
        c = d["close"].astype(float).values
        r5  = (c[-1]/c[-6]-1)*100 if len(c) > 6 else 0
        r20 = (c[-1]/c[-21]-1)*100 if len(c) > 21 else 0
    except Exception:
        r5 = r20 = 0
    title = ""
    try:
        nf = ak.stock_news_em(symbol=code)
        if nf is not None and len(nf):
            title = str(nf.iloc[0].get("新闻标题", nf.iloc[0,1]))[:50]
    except Exception:
        pass
    return {"r5": round(r5,1), "r20": round(r20,1), "news": title}


def build_context(ctx):
    lines = []
    for code, name in CANDIDATES.items():
        e = ctx[code]
        lines.append(f"{code} {name}: 近5日{e['r5']:+.1f}% 近20日{e['r20']:+.1f}% | 新闻:{e['news'] or '无'}")
    return "\n".join(lines)


def make_prompt_fn(ctx_text):
    def fn(provider):
        return [
            {"role":"system","content":"你是A股短线分析师。只输出 JSON。"},
            {"role":"user","content":
             f"对下列股票按【未来5日上行潜力】从高到低排序：\n\n{ctx_text}\n\n"
             f'只输出 JSON：{{"ranking":["代码1","代码2",...]}}，含全部 {len(CANDIDATES)} 只。'}]
    return fn


def summarize_fn(results):
    parts = []
    for prov, resp in results.items():
        rk = parse_ranking(resp)
        parts.append(f"[{prov}] 排序: {rk}")
    return "其他分析师的排序如下，请审视后给出你最终的排序（可坚持也可修正）：\n" + "\n".join(parts)


def parse_ranking(resp):
    obj = _json(resp)
    if obj and isinstance(obj.get("ranking"), list):
        return [str(x).zfill(6) for x in obj["ranking"] if str(x).zfill(6) in CANDIDATES]
    return []


def _json(txt):
    if not txt: return None
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None


def borda(rankings, codes):
    """各模型排名 → Borda 分(排第1得 n-1)，返回 code→平均Borda。"""
    n = len(codes); acc = {c: [] for c in codes}
    for rk in rankings:
        rk = [c for c in rk if c in codes]
        for pos, c in enumerate(rk):
            acc[c].append(n - 1 - pos)
    return {c: (np.mean(v) if v else 0.0) for c, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="deepseek,glm,doubao,qwen")
    ap.add_argument("--basket", choices=["blue","theme"], default="blue",
                    help="blue=蓝筹(默认) / theme=题材小盘(模型更易分歧)")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",")]
    if args.basket == "theme":
        global CANDIDATES
        CANDIDATES = THEME_BASKET
    print(f"[P1a] 篮子={args.basket} ({len(CANDIDATES)} 只)")

    cfg = load_config()
    de = DataEngine(cfg); gap_fill_tushare.patch_engine(de, verbose=False)
    llm = LLMClient(cfg)
    today = datetime.now().strftime("%Y%m%d")

    print(f"[P1a] 富集 {len(CANDIDATES)} 候选上下文...")
    ctx = {code: enrich(de, code) for code in CANDIDATES}
    ctx_text = build_context(ctx)
    print(ctx_text)

    print(f"\n[P1a] run_debate (models={models}, rounds=1)...")
    res = llm.run_debate(make_prompt_fn(ctx_text), summarize_fn,
                         models=models, rounds=1, verbose=True)
    r1 = {p: parse_ranking(t) for p, t in res.get("round1", {}).items()}
    rf = {p: parse_ranking(t) for p, t in res.get("final", {}).items()}
    r1 = {p: v for p, v in r1.items() if v}
    rf = {p: v for p, v in rf.items() if v}
    print(f"\n  round1(ensemble) 有效模型 {list(r1)}; final(debate) 有效 {list(rf)}")

    codes = list(CANDIDATES)
    ens = borda(list(r1.values()), codes)
    deb = borda(list(rf.values()), codes)
    ens_rank = sorted(codes, key=lambda c: -ens[c])
    deb_rank = sorted(codes, key=lambda c: -deb[c])

    rho, _ = spearmanr([ens[c] for c in codes], [deb[c] for c in codes])
    topk = 3
    overlap = len(set(ens_rank[:topk]) & set(deb_rank[:topk]))

    print(f"\n=== ensemble(round1) vs debate(final) ===")
    print(f"{'股票':<14}{'ensemble分':>10}{'debate分':>10}{'变化':>8}")
    for c in sorted(codes, key=lambda c:-deb[c]):
        print(f"{c} {CANDIDATES[c]:<8}{ens[c]:>9.2f}{deb[c]:>10.2f}{deb[c]-ens[c]:>+8.2f}")
    print(f"\n两聚合 Spearman={rho:.3f} | Top{topk} 重合 {overlap}/{topk}")
    print(f"ensemble Top3: {[CANDIDATES[c] for c in ens_rank[:3]]}")
    print(f"debate   Top3: {[CANDIDATES[c] for c in deb_rank[:3]]}")
    if rho > 0.95:
        print("→ 辩论几乎未改变聚合排序：在此样本上辩论相对 ensemble 增量≈0（呼应 ICML2024）")

    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"entry_date": today, "basket": args.basket, "candidates": CANDIDATES, "context": ctx,
           "ensemble_rank": ens_rank, "debate_rank": deb_rank,
           "ensemble_score": ens, "debate_score": deb,
           "spearman": float(rho), "top3_overlap": overlap, "models": models,
           "n_valid_round1": len(r1), "n_valid_final": len(rf),
           "note": "前向裁决：以 entry_date 起 T+5 收益算两排序的 RankIC，对比谁更准"}
    fp = OUT / f"ens_vs_debate_{args.basket}_{today}.json"
    fp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ 已存 {fp} (供前向 T+5 裁决)")
    if len(r1) < 2:
        print(f"  ⚠️ 有效模型仅 {len(r1)} 个，辩论对照退化，结果无效，请检查 Provider")


if __name__ == "__main__":
    main()
