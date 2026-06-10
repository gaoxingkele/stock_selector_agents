#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P3 — FinCon (NeurIPS'24) 反思层落地：episodic 自省 → 信念更新 → 概念化口头强化(CVR)。

FinCon 机制：风控组件按结果(episode)发起自我批判，更新"系统性投资信念"，
将概念化信念作为口头强化【选择性回灌】到需更新的 agent 节点。
本模块给链路A 加"反思→信念库→注入未来提示"闭环：
  1. 输入：过去推荐 + 实现收益(win/loss)
  2. LLM 自省：哪类信号/情境赢了/输了，该更新什么信念
  3. 持久化结构化信念(output/agent_beliefs.json)
  4. inject_beliefs(prompt)：把当前信念作为口头强化前置注入未来 agent 提示

用法:
  python llm_reflection.py --demo --provider deepseek      # 用真实近端收益跑一次反思
  (库内 inject_beliefs() 供链路A 调用)
"""
import os, sys, json, re, argparse
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

from pathlib import Path
from datetime import datetime
from config import load_config
from llm_client import LLMClient

BASE = Path(__file__).parent
BELIEFS_FP = BASE / "output" / "agent_beliefs.json"
MAX_BELIEFS = 12   # 信念库上限(口头强化要精简，否则稀释提示)

REFLECT_SYS = "你是A股投资复盘官。基于推荐结果做冷静自省，提炼可迁移的投资信念。只输出 JSON。"


def _json(txt):
    if not txt: return None
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None


def load_beliefs():
    if BELIEFS_FP.exists():
        try: return json.loads(BELIEFS_FP.read_text(encoding="utf-8"))
        except Exception: pass
    return {"beliefs": [], "history": []}


def reflect(llm, provider, episodes):
    """episodes: list[{code,name,signal,ret5}]. → 更新信念库。"""
    store = load_beliefs()
    prior = store["beliefs"]
    ep_txt = "\n".join(
        f"- {e['name']}({e['code']}) 信号={e['signal']} 实现T+5={e['ret5']:+.1f}% "
        f"[{'赢' if e['ret5']>0 else '输'}]" for e in episodes)
    prior_txt = "\n".join(f"- {b['belief']} (置信{b['confidence']})" for b in prior) or "（暂无）"
    msgs = [{"role":"system","content":REFLECT_SYS},
            {"role":"user","content":
             f"已有投资信念：\n{prior_txt}\n\n本期推荐结果：\n{ep_txt}\n\n"
             "请自省：哪类信号/情境赢了或输了？据此【新增或修正】最多 3 条可迁移信念"
             "(每条要具体、可指导下次选股，含 applies_to=适用情境)。\n"
             '只输出 JSON：{"reflection":"一句复盘","updates":[{"belief":"...",'
             '"confidence":0.7,"applies_to":"...","direction":"reinforce|revise|new"}]}'}]
    resp = llm.call(provider, msgs, temperature=0.3, max_tokens=1024)
    obj = _json(resp)
    if not obj:
        print("  [反思] 解析失败"); return store
    updates = obj.get("updates", [])
    # CVR：新信念合入库，按置信排序保留 Top MAX_BELIEFS
    merged = prior + [{"belief":u["belief"], "confidence":u.get("confidence",0.6),
                       "applies_to":u.get("applies_to",""), "ts":datetime.now().strftime("%Y%m%d")}
                      for u in updates if u.get("belief")]
    merged = sorted(merged, key=lambda b:-b.get("confidence",0))[:MAX_BELIEFS]
    store["beliefs"] = merged
    store["history"].append({"ts":datetime.now().strftime("%Y%m%d%H%M"),
                             "reflection":obj.get("reflection",""), "n_episodes":len(episodes)})
    BELIEFS_FP.parent.mkdir(parents=True, exist_ok=True)
    BELIEFS_FP.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [反思] {obj.get('reflection','')}")
    for u in updates:
        print(f"    [{u.get('direction','new')}] {u.get('belief')} (适用:{u.get('applies_to','')})")
    return store


def inject_beliefs(prompt: str, max_n: int = 6) -> str:
    """口头强化：把当前 Top 信念前置注入 agent 提示。链路A 调用此函数。"""
    store = load_beliefs()
    bs = store.get("beliefs", [])[:max_n]
    if not bs:
        return prompt
    head = "【历史复盘信念(供参考，非硬规则)】\n" + \
           "\n".join(f"- {b['belief']}（{b.get('applies_to','')}）" for b in bs)
    return head + "\n\n" + prompt


def maybe_inject_beliefs(prompt: str, max_n: int = 6) -> str:
    """链路A 接入点：若 config.reflection_enabled，把历史复盘信念注入提示；否则原样返回。
    自包含、异常安全，供 stock_agents 包装 SYSTEM_PROMPT。"""
    try:
        if not getattr(load_config(), "reflection_enabled", False):
            return prompt
        return inject_beliefs(prompt, max_n)
    except Exception:
        return prompt


def _demo(provider):
    """用 P1a 候选股的真实近端 T+5 收益做一次反思 demo。"""
    from data_engine import DataEngine
    import gap_fill_tushare
    de = DataEngine(load_config()); gap_fill_tushare.patch_engine(de, verbose=False)
    cands = {"600519":("贵州茅台","均值回归"),"300750":("宁德时代","新闻催化"),
             "002460":("赣锋锂业","题材-储能"),"600036":("招商银行","低波红利"),
             "002594":("比亚迪","趋势动量"),"300059":("东方财富","β放大")}
    eps = []
    for code,(name,sig) in cands.items():
        try:
            c = de._tdx.daily(symbol=code)["close"].astype(float).values
            ret5 = (c[-1]/c[-6]-1)*100 if len(c)>6 else 0.0
        except Exception:
            ret5 = 0.0
        eps.append({"code":code,"name":name,"signal":sig,"ret5":round(ret5,1)})
    print("[P3 反思 demo] 本期 episode(真实近5日收益作结果代理)：")
    for e in eps: print(f"  {e['name']} {e['signal']} T+5={e['ret5']:+.1f}%")
    llm = LLMClient(load_config())
    print(f"\n[P3] 自省中 (provider={provider})...")
    reflect(llm, provider, eps)
    # 演示注入
    print("\n[P3] inject_beliefs 注入演示：")
    print(inject_beliefs("请从候选中挑选 T+5 最优的 3 只。")[:400])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--provider", default="deepseek")
    args = ap.parse_args()
    if args.demo:
        _demo(args.provider)
    else:
        print("用法: python llm_reflection.py --demo [--provider deepseek]")
        print("库函数: reflect(llm,provider,episodes) / inject_beliefs(prompt)")


if __name__ == "__main__":
    main()
