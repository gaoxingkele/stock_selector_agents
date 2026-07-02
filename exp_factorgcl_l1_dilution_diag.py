#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proposal B 诊断：FactorGCL 第三路 alpha 在 full-pipeline 中【漏在哪一步】。

候选层 Top5% T+5 +1.20%，但终选只剩 ~1.23 只/日、T+5 增量稀释到 +0.14%。
本脚本非侵入地重建存活漏斗(treatment-only, FACTORGCL_L1=1)：

  Top5% 池(~250)  →  L1 存活(source=factorgcl)  →  L2 存活(source=factorgcl)
       n_top              N1 (Phase3 综合排序后)        N2 (缠论确认+Top30 后)

- A→B 掉得多 → 漏在 L1 Phase3 综合排序(第三路 quant_score[50,100] 竞争不过双轮)
- B→C 掉得多 → 漏在 L2 缠论确认/Top30
只读 run_date 暴露的 l1_codes/l1_details(source)/l2_codes，不改生产、不评绩效。

防 look-ahead 与 A/B 一致：OOS-clean 分数表 + as_of=cutoff + gap_fill 补 TDX。
"""
import os, sys
for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
from pathlib import Path
BASE = Path(__file__).parent
# 必须在 import factorgcl_l1(historical_backtest 懒加载)之前设 OOS-clean 分数表
os.environ['FACTORGCL_SCORES_FP'] = str(BASE / 'output' / 'factorgcl_scores_oos.parquet')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)

import numpy as np
import pandas as pd
import historical_backtest as H


def main():
    sc = pd.read_parquet(BASE / 'output' / 'factorgcl_scores_oos.parquet')
    sc['date'] = sc['date'].astype(str); sc['code'] = sc['code'].astype(str).str.zfill(6)
    days = np.sort(sc.date.unique())
    cut = days[int(len(days) * 0.7)]
    oos = [d for d in days if d > cut]
    print(f"稀释诊断: cut={cut}, OOS {len(oos)}日 {oos[0]}..{oos[-1]} (treatment-only)")

    bt = H.HistoricalBacktest(months=3, verbose=False, factor_set='v10')
    bt._init_engine()
    import gap_fill_tushare
    gap_fill_tushare.patch_engine(bt._de, verbose=False)
    bt._cache._data.clear(); bt._cache._loaded = False
    bt._cache.preload(bt._codes, verbose=False)
    print("  [gap] TDX 已补至 tushare 近端, 重载缓存完成")

    uset = set(str(c).zfill(6) for c in bt._codes)
    recs = []  # (date, n_top, N1, N2, l1_count, l2_count, fg_qs_in_l1[list], l1_qs_min)
    for i, d in enumerate(oos):
        # Top5% 池规模(universe 内)
        day = sc[(sc.date == d) & (sc.code.isin(uset))]
        n_top = max(1, int(len(day) * 0.05)) if len(day) else 0

        os.environ['FACTORGCL_L1'] = '1'
        r = bt.run_date(d)
        os.environ.pop('FACTORGCL_L1', None)

        det = r['l1_details']
        fg_l1 = [c for c in r['l1_codes'] if det.get(c, {}).get('source') == 'factorgcl']
        fg_l2 = [c for c in r['l2_codes'] if det.get(c, {}).get('source') == 'factorgcl']
        fg_qs = [det[c].get('quant_score') for c in fg_l1 if det[c].get('quant_score') is not None]
        l1_qs = [det[c].get('quant_score') for c in r['l1_codes'] if det.get(c, {}).get('quant_score') is not None]
        l1_qs_min = float(np.min(l1_qs)) if l1_qs else None

        # 拆分 L2 漏点: 复刻 l2_score_and_rank 的下跌硬过滤(行1117-1123, exact)对 fg_l1 计数,
        # 区分「死于下跌硬过滤」vs「过滤后死于 Top-N 排序」。
        killed_downtrend = 0
        for c in fg_l1:
            b = bt._cache.get_bars(c, d, days=12)
            if b is None or len(b) < 6:
                continue
            cc = 'close' if 'close' in b.columns else ('收盘' if '收盘' in b.columns else None)
            if cc is None:
                continue
            cv = b[cc].astype(float).values
            drops = sum(1 for k in range(-5, 0) if cv[k] < cv[k - 1])
            day_crash = len(cv) >= 2 and cv[-2] > 0 and (cv[-1] - cv[-2]) / cv[-2] < -0.07
            if drops >= 5 or day_crash:
                killed_downtrend += 1
        # 过滤后死于 Top-N 排序的 = 进L1 - 死于下跌过滤 - 进终选
        killed_topn = max(0, len(fg_l1) - killed_downtrend - len(fg_l2))

        recs.append((d, n_top, len(fg_l1), len(fg_l2), r['l1_count'], r['l2_count'],
                     fg_qs, l1_qs_min, killed_downtrend, killed_topn))
        print(f"  [{i+1}/{len(oos)}] {d} 池{n_top} → L1存活{len(fg_l1)} "
              f"(下跌过滤毙{killed_downtrend}/Top-N毙{killed_topn}) → L2存活{len(fg_l2)}  "
              f"(L1={r['l1_count']} L2={r['l2_count']})")

    n_top_m = np.mean([r[1] for r in recs])
    N1_m = np.mean([r[2] for r in recs])
    N2_m = np.mean([r[3] for r in recs])
    l1c_m = np.mean([r[4] for r in recs])
    l2c_m = np.mean([r[5] for r in recs])
    all_fg_qs = [q for r in recs for q in r[6]]
    l1qsmin_m = np.mean([r[7] for r in recs if r[7] is not None]) if any(r[7] is not None for r in recs) else None
    kdt_m = np.mean([r[8] for r in recs])      # 死于下跌硬过滤
    ktn_m = np.mean([r[9] for r in recs])      # 死于 Top-N 排序

    surv_AB = N1_m / n_top_m * 100 if n_top_m else 0
    surv_BC = N2_m / N1_m * 100 if N1_m else 0
    # B→C 总损失里, 下跌过滤 vs Top-N 各占比
    lost_BC = max(N1_m - N2_m, 1e-9)
    out = [
        "# FactorGCL 第三路 稀释诊断 — alpha 漏在哪一步",
        "",
        f"cut={cut}, OOS {len(oos)}日 ({oos[0]}..{oos[-1]}), treatment-only, OOS-clean 分数, gap-fill TDX.",
        "",
        "## 存活漏斗 (均值/日)",
        "",
        "| 阶段 | 只数/日 | 相对上一阶段存活率 |",
        "|---|---:|---:|",
        f"| A. Top5% 池 | {n_top_m:.1f} | — |",
        f"| B. L1 存活(source=factorgcl) | {N1_m:.2f} | {surv_AB:.1f}% |",
        f"| C. L2 终选存活 | {N2_m:.2f} | {surv_BC:.1f}% |",
        "",
        f"L1 终候选均 {l1c_m:.1f}/日, L2 终选均 {l2c_m:.1f}/日.",
        "",
        "## B→C 损失拆分 (L2 哪个子步杀的)",
        "",
        f"进 L1 的第三路均 {N1_m:.2f}/日, 其中:",
        f"- **死于「连续5日下跌/当日暴跌>7%」硬过滤**: {kdt_m:.2f}/日 ({kdt_m/lost_BC*100:.0f}% of B→C 损失)",
        f"- **死于 Top-N 综合分排序**(pattern_score=0 丢 0.30 权重 + 无 dual +5): {ktn_m:.2f}/日 ({ktn_m/lost_BC*100:.0f}%)",
        f"- 进终选: {N2_m:.2f}/日",
        "",
        "## 第三路在 L1 的竞争力",
        "",
        f"- 进入 L1 的第三路候选 quant_score: "
        + (f"均 {np.mean(all_fg_qs):.1f} / 中位 {np.median(all_fg_qs):.1f} / "
           f"[{np.min(all_fg_qs):.0f}, {np.max(all_fg_qs):.0f}] (n={len(all_fg_qs)})"
           if all_fg_qs else "无(L1 阶段已全被排序挤出)"),
        f"- L1 终候选 quant_score 下限(进榜门槛)均 {l1qsmin_m:.1f}" if l1qsmin_m is not None else "- L1 门槛 N/A",
        "",
        "## 定位 (回测 L2 = l2_score_and_rank, 无缠论; 缠论函数 _run_chan_analysis 定义但从不调用)",
        "",
        f"- A→B 存活 {surv_AB:.1f}%: " + ("**L1 Phase3 综合排序挤出多数**"
                                          if surv_AB < 5 else "L1 放行较多"),
        f"- B→C 存活 {surv_BC:.1f}%: 主杀手 = "
        + ("**下跌硬过滤**(超卖型撞枪口)" if kdt_m > ktn_m else "**Top-N 综合分排序**(pattern_score=0 致命)"),
    ]
    fp = BASE / 'output' / 'factorgcl_l1_dilution_diag.md'
    fp.write_text("\n".join(out) + "\n", encoding='utf-8')
    print("\n".join(out[3:]))
    print(f"\n→ {fp}")


if __name__ == '__main__':
    main()
