#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
full-pipeline 集成回测 A/B：FactorGCL 第三路对【最终 L2 选股】的端到端增量。

区别于 S6(exp_factorgcl_l1_ab.py, 仅比 Top5% 候选质量)：本脚本跑完整管线
(L1 双轮 + 第三路合并 + L2 缠论确认 + Top 排序)，比 baseline vs treatment 的
【最终 L2 picks】T+3/T+5/T+20。同一引擎/同一 OOS 日集, 仅 env FACTORGCL_L1 切换。

防 look-ahead: FACTORGCL_SCORES_FP=factorgcl_scores_oos.parquet(train≤cut 模型),
只跑 OOS 区(>cut 20260327, 44 日)。第三路注入用 as_of=cutoff(point-in-time)。
"""
import os, sys
for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
from pathlib import Path
BASE = Path(__file__).parent
# 必须在 import factorgcl_l1(由 historical_backtest 懒加载)之前设, 用 OOS-clean 分数表
os.environ['FACTORGCL_SCORES_FP'] = str(BASE / 'output' / 'factorgcl_scores_oos.parquet')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)

import numpy as np
import pandas as pd
import historical_backtest as H

PERIODS = [3, 5, 10, 20]


def _perf_stats(perf, period):
    """从 measure_performance_tdx 结果取某周期 ret 均值/胜率。返回 (mean_ret, win, n)。"""
    if not perf or not perf.get('stocks'):
        return None, None, 0
    rets = [s.get(f'return_t{period}') for s in perf['stocks']]
    rets = [r for r in rets if r is not None]
    if not rets:
        return None, None, 0
    return float(np.mean(rets)), float(np.mean([r > 0 for r in rets]) * 100), len(rets)


def main():
    sc = pd.read_parquet(BASE / 'output' / 'factorgcl_scores_oos.parquet')
    days = np.sort(sc.date.astype(str).unique())
    cut = days[int(len(days) * 0.7)]
    oos = [d for d in days if d > cut]
    print(f"full-pipeline A/B: cut={cut}, OOS {len(oos)}日 {oos[0]}..{oos[-1]}")

    bt = H.HistoricalBacktest(months=3, verbose=False, factor_set='v10')
    bt._init_engine()
    # 本地 TDX 仅到 20260422; 用 tushare gap(..20260611) 透明补上, 否则 cutoff>0422 的选股
    # 与 T+5 评估都吃陈旧数据(原始 backtest 隐患)。补后 OOS 全 44 日的 T+5 才成熟可比。
    import gap_fill_tushare
    gap_fill_tushare.patch_engine(bt._de, verbose=False)
    bt._cache._data.clear()
    bt._cache._loaded = False          # 否则 preload 早退(loaded 守卫), 缓存空→选不出股
    bt._cache.preload(bt._codes, verbose=False)
    print("  [gap] TDX 已补至 tushare 近端, 重载缓存完成")

    recs = []  # 每日 (date, base_perf_l2, treat_perf_l2, n_fg_in_l2, base_l2n, treat_l2n)
    for i, d in enumerate(oos):
        os.environ.pop('FACTORGCL_L1', None)               # baseline
        rb = bt.evaluate(bt.run_date(d))
        os.environ['FACTORGCL_L1'] = '1'                   # treatment
        rt = bt.evaluate(bt.run_date(d))
        os.environ.pop('FACTORGCL_L1', None)
        # treatment 最终 L2 里来自第三路的只数
        n_fg = sum(1 for c in rt['l2_codes']
                   if rt['l1_details'].get(c, {}).get('source') == 'factorgcl')
        recs.append((d, rb.get('perf_l2'), rt.get('perf_l2'),
                     n_fg, rb['l2_count'], rt['l2_count']))
        print(f"  [{i+1}/{len(oos)}] {d} L2 base={rb['l2_count']} treat={rt['l2_count']} "
              f"(第三路入选 {n_fg})")

    # 聚合：逐日均值再跨日平均(等权日)
    out = ["# full-pipeline 集成回测 A/B — FactorGCL 第三路对最终 L2 选股",
           "",
           f"cut={cut}, OOS {len(oos)}日 ({oos[0]}..{oos[-1]}), 最终 L2 picks, 同引擎/同日集/OOS-clean 分数。",
           ""]
    base_l2n = np.mean([r[4] for r in recs])
    treat_l2n = np.mean([r[5] for r in recs])
    fg_in = np.mean([r[3] for r in recs])
    n_changed = sum(1 for r in recs if r[4] != r[5] or r[3] > 0)
    out += [f"L2 规模: base 均 {base_l2n:.1f} → treat 均 {treat_l2n:.1f}; "
            f"第三路入选最终 L2 均 {fg_in:.2f}/日; {n_changed}/{len(oos)} 日选股有变化.",
            "",
            "| 周期 | 成熟日 | baseline ret | baseline 胜率 | treatment ret | treatment 胜率 | Δret | Δ胜率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]

    def _avg(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None

    for p in PERIODS:
        bvals = [_perf_stats(r[1], p) for r in recs]
        tvals = [_perf_stats(r[2], p) for r in recs]
        n_mature = sum(1 for v in bvals if v[0] is not None)
        br, bw = _avg([v[0] for v in bvals]), _avg([v[1] for v in bvals])
        tr, tw = _avg([v[0] for v in tvals]), _avg([v[1] for v in tvals])
        if br is None or tr is None:
            out.append(f"| T+{p} | {n_mature} | — | — | — | — | (未成熟) | — |")
            print(f"T+{p}: 成熟日 {n_mature}, 数据不足")
            continue
        out.append(f"| T+{p} | {n_mature} | {br:+.3f}% | {bw:.1f}% | {tr:+.3f}% | {tw:.1f}% | "
                   f"{tr-br:+.3f}% | {tw-bw:+.1f}pp |")
        print(f"T+{p}: 成熟{n_mature}日 base {br:+.3f}%/{bw:.1f}%  treat {tr:+.3f}%/{tw:.1f}%  "
              f"Δ{tr-br:+.3f}%/{tw-bw:+.1f}pp")

    out += ["", "> 解读: 第三路对最终选股的端到端增量(经 L1合并+L2确认+排序稀释后), "
            "区别于 S6 候选层 +0.97%。"]
    fp = BASE / 'output' / 'factorgcl_l1_fullpipe_ab.md'
    fp.write_text("\n".join(out) + "\n", encoding='utf-8')
    print(f"\n→ {fp}")


if __name__ == '__main__':
    main()
