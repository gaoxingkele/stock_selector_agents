#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2a — LLMFactor (ACL Findings'24) 思路落地：个股新闻 → SKGP 两段式提示 → 可解释因子。

借鉴 LLMFactor 的 Sequential Knowledge-Guided Prompting：
  Stage 1: 先让 LLM 填空式陈述该股近期的背景知识(在做什么/行业位置/催化剂)
  Stage 2: 基于背景，抽取 top-k 个"价格驱动因子"并给方向(利多/利空)与置信
相比纯情绪打分，产出可读、可审计的因子，供链路A 看图/辩论环节或量化层消费。

数据源：akshare stock_news_em(个股新闻，近端)。LLM：项目 LLMClient(便宜 Provider 即可)。
输出：每股 {factors:[{factor,direction,strength,evidence}], net_score:-1..1, summary}。

用法:
  python llm_news_factor.py --codes 300750,600519 --provider deepseek
  python llm_news_factor.py --codes 300750 --n-news 8 --provider glm
"""
import os, sys, json, argparse, re
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
import pandas as pd
import akshare as ak
from config import load_config
from llm_client import LLMClient

BASE = Path(__file__).parent
OUT_DIR = BASE / "output" / "llm_news_factors"


def fetch_news(code: str, n: int = 8):
    """akshare 个股新闻，取最近 n 条标题+内容摘要。返回 list[dict] 或 []。"""
    try:
        df = ak.stock_news_em(symbol=code)
    except Exception as e:
        print(f"  [news] {code} 拉取失败: {str(e)[:60]}")
        return []
    if df is None or len(df) == 0:
        return []
    col_title = "新闻标题" if "新闻标题" in df.columns else df.columns[1]
    col_body  = "新闻内容" if "新闻内容" in df.columns else None
    col_time  = "发布时间" if "发布时间" in df.columns else None
    out = []
    for _, r in df.head(n).iterrows():
        out.append({
            "title": str(r[col_title])[:80],
            "body": (str(r[col_body])[:300] if col_body else ""),
            "time": (str(r[col_time]) if col_time else ""),
        })
    return out


SKGP_SYS = "你是严谨的A股基本面分析师。只依据给定新闻，不编造；无明确驱动则如实给 neutral。务必只输出 JSON。"

def build_prompt(code, name, news):
    news_txt = "\n".join(f"{i+1}. [{x['time']}] {x['title']}｜{x['body']}" for i, x in enumerate(news))
    # SKGP Stage1(背景知识填空) + Stage2(抽因子) 合并为单次结构化提示
    return f"""股票：{name}({code})

近期新闻：
{news_txt}

请分两步：
【第一步·背景知识】用一句话填空陈述：该公司近期核心动态是____，所处行业景气____，潜在催化/风险是____。
【第二步·抽取价格驱动因子】基于上面背景，抽取最多 3 个"会驱动股价"的因子，每个给：
  - factor: 因子名(简短，如"算力订单放量"/"减持公告"/"行业政策利好")
  - direction: bullish | bearish | neutral
  - strength: 0~1 (该因子对短期股价的驱动强度)
  - evidence: 引用哪条新闻(序号)

只输出如下 JSON（net_score = 综合方向分, -1利空 ~ +1利多）：
{{"background":"...", "factors":[{{"factor":"...","direction":"bullish","strength":0.7,"evidence":"1"}}], "net_score":0.5, "summary":"一句话结论"}}"""


def parse_json(txt):
    if not txt: return None
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if not m: return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def extract_factor(llm, provider, code, name, news):
    if not news:
        return {"code": code, "name": name, "net_score": 0.0, "factors": [],
                "summary": "无近期新闻", "n_news": 0}
    msgs = [{"role": "system", "content": SKGP_SYS},
            {"role": "user", "content": build_prompt(code, name, news)}]
    resp = llm.call(provider, msgs, temperature=0.2, max_tokens=1024)
    obj = parse_json(resp)
    if obj is None:
        return {"code": code, "name": name, "net_score": 0.0, "factors": [],
                "summary": "解析失败", "n_news": len(news), "raw": (resp or "")[:200]}
    obj.update({"code": code, "name": name, "n_news": len(news)})
    return obj


def maybe_enrich_profiles(stock_profiles: dict, name_map: dict, verbose: bool = True):
    """链路A 接入点：若 config.news_factor_enabled，给每个画像串追加一行 LLM 新闻因子。
    自包含(自读 flag + 自建 LLMClient)，main.py 仅需 import+调用，flag 默认关不影响生产。
    就地修改并返回 stock_profiles。"""
    cfg = load_config()
    if not getattr(cfg, "news_factor_enabled", False):
        return stock_profiles
    provider = getattr(cfg, "news_factor_provider", "deepseek")
    llm = LLMClient(cfg)
    n = 0
    for code in list(stock_profiles.keys()):
        try:
            news = fetch_news(code, 6)
            res = extract_factor(llm, provider, code, name_map.get(code, code), news)
            ns = res.get("net_score", 0.0)
            facs = "; ".join(f"{f.get('factor')}({f.get('direction')})"
                             for f in res.get("factors", [])[:3])
            stock_profiles[code] += f"\n【LLM新闻因子】net={ns:+.2f} {facs or res.get('summary','')}"
            n += 1
        except Exception:
            pass
    if verbose:
        print(f"  [P2a] LLM 新闻因子已追加到 {n}/{len(stock_profiles)} 只画像 (provider={provider})")
    return stock_profiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", required=True, help="逗号分隔 6 位代码")
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--n-news", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config()
    if args.provider not in cfg.providers:
        avail = list(cfg.providers.keys())
        print(f"[警告] provider {args.provider!r} 未配置，可用: {avail}")
        args.provider = avail[0] if avail else None
    llm = LLMClient(cfg)
    print(f"[P2a LLMFactor] provider={args.provider}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for code in [c.strip().zfill(6) for c in args.codes.split(",")]:
        news = fetch_news(code, args.n_news)
        res = extract_factor(llm, args.provider, code, code, news)
        rows.append(res)
        print(f"\n=== {code} (news {res.get('n_news')}) net_score={res.get('net_score')} ===")
        print(f"  背景: {res.get('background','-')}")
        for f in res.get("factors", []):
            print(f"  · {f.get('factor')} [{f.get('direction')}] 强度{f.get('strength')} 据#{f.get('evidence')}")
        print(f"  结论: {res.get('summary','-')}")

    fp = OUT_DIR / "llm_news_factors_demo.json"
    fp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {fp}")


if __name__ == "__main__":
    main()
