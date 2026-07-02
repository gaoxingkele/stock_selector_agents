#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
L1 footprint A/B：FactorGCL pattern 代理救回 + L1 footprint 上限收口。

L2 配额 A/B 已证失败(挤占根在 L1, 双轮在 L1 就被 pattern 代理挤光, L2 救不回)。
本脚本把限制下沉到 L1 输出: factorgcl 在 L1 Top-N 最多占 k 只, 双轮填满其余→活着进 L2,
自然成混合组合。验证'混合'能否同时赢 base 和纯 factorgcl(B_noquota)。

格子 (全 fixed 权重):
  base          fg0                       —— 现状
  B_noquota     fg1 proxy1                —— 救回但 L1/L2 全被 factorgcl 占(参照)
  BL3           fg1 proxy1 L1footprint3   —— factorgcl 在 L1 最多 3 只
  BL4           fg1 proxy1 L1footprint4   —— 最多 4 只

切换: fg→FACTORGCL_L1; proxy→FACTORGCL_PATTERN_PROXY; L1上限→FACTORGCL_L1_FOOTPRINT.
比最终 L2 picks T+3/5/10/20, 同引擎/OOS-clean/gap-fill。
"""
import os, sys
for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
from pathlib import Path
BASE = Path(__file__).parent
os.environ['FACTORGCL_SCORES_FP'] = str(BASE / 'output' / 'factorgcl_scores_oos.parquet')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)

import numpy as np
import pandas as pd
import historical_backtest as H
import factor_lib

PERIODS = [3, 5, 10, 20]
FIX_W = dict(factor_lib._FIXED_V10_W)

CELLS = [
    ("base",      dict(fg=False, proxy=False, fp=0)),
    ("B_noquota", dict(fg=True,  proxy=True,  fp=0)),
    ("BL3",       dict(fg=True,  proxy=True,  fp=3)),
    ("BL4",       dict(fg=True,  proxy=True,  fp=4)),
]


def configure(cfg):
    factor_lib._v10_w_cache = FIX_W
    if cfg['fg']:
        os.environ['FACTORGCL_L1'] = '1'
    else:
        os.environ.pop('FACTORGCL_L1', None)
    if cfg['proxy']:
        os.environ['FACTORGCL_PATTERN_PROXY'] = '1'
    else:
        os.environ.pop('FACTORGCL_PATTERN_PROXY', None)
    if cfg['fp'] > 0:
        os.environ['FACTORGCL_L1_FOOTPRINT'] = str(cfg['fp'])
    else:
        os.environ.pop('FACTORGCL_L1_FOOTPRINT', None)


def _clear_env():
    for k in ('FACTORGCL_L1', 'FACTORGCL_PATTERN_PROXY', 'FACTORGCL_L1_FOOTPRINT'):
        os.environ.pop(k, None)


def _perf_stats(perf, period):
    if not perf or not perf.get('stocks'):
        return None, None
    rets = [s.get(f'return_t{period}') for s in perf['stocks']]
    rets = [r for r in rets if r is not None]
    if not rets:
        return None, None
    return float(np.mean(rets)), float(np.mean([r > 0 for r in rets]) * 100)


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def main():
    sc = pd.read_parquet(BASE / 'output' / 'factorgcl_scores_oos.parquet')
    days = np.sort(sc.date.astype(str).unique())
    cut = days[int(len(days) * 0.7)]
    oos = [d for d in days if d > cut]
    print(f"L1 footprint A/B: cut={cut}, OOS {len(oos)}日 {oos[0]}..{oos[-1]}")

    bt = H.HistoricalBacktest(months=3, verbose=False, factor_set='v10')
    bt._init_engine()
    import gap_fill_tushare
    gap_fill_tushare.patch_engine(bt._de, verbose=False)
    bt._cache._data.clear(); bt._cache._loaded = False
    bt._cache.preload(bt._codes, verbose=False)
    print("  [gap] TDX 已补至 tushare 近端, 重载缓存完成")

    recs = []
    for i, d in enumerate(oos):
        row = {}
        for name, cfg in CELLS:
            configure(cfg)
            r = bt.evaluate(bt.run_date(d))
            n_fg_l1 = sum(1 for c in r['l1_codes']
                          if r['l1_details'].get(c, {}).get('source') == 'factorgcl')
            n_fg_l2 = sum(1 for c in r['l2_codes']
                          if r['l1_details'].get(c, {}).get('source') == 'factorgcl')
            row[name] = (r.get('perf_l2'), r['l1_count'], r['l2_count'], n_fg_l1, n_fg_l2)
        recs.append((d, row))
        msg = " | ".join(f"{nm}:L2={row[nm][2]}(fgL1={row[nm][3]},fgL2={row[nm][4]})" for nm, _ in CELLS)
        print(f"  [{i+1}/{len(oos)}] {d}  {msg}")
    _clear_env()

    out = ["# L1 footprint A/B — FactorGCL pattern 代理救回 + L1 footprint 上限",
           "",
           f"cut={cut}, OOS {len(oos)}日 ({oos[0]}..{oos[-1]}), 最终 L2 picks, 同引擎/OOS-clean/gap-fill.",
           "",
           "base=现状 | B_noquota=救回但 factorgcl 全占 | BL3=L1 factorgcl≤3 | BL4=≤4",
           "",
           "## 选股规模",
           "",
           "| 格子 | L1均/日 | L2均/日 | factorgcl入L1 | factorgcl入终选 |",
           "|---|---:|---:|---:|---:|"]
    for nm, _ in CELLS:
        l1n = np.mean([r[1][nm][1] for r in recs])
        l2n = np.mean([r[1][nm][2] for r in recs])
        fg1 = np.mean([r[1][nm][3] for r in recs])
        fg2 = np.mean([r[1][nm][4] for r in recs])
        out.append(f"| {nm} | {l1n:.1f} | {l2n:.1f} | {fg1:.1f} | {fg2:.2f} |")
    out += ["", "## 终选 T+N 收益 / 胜率", "",
            "| 周期 | " + " | ".join(f"{nm}" for nm, _ in CELLS) + " |",
            "|---|" + "---:|" * len(CELLS)]
    agg = {}
    for p in PERIODS:
        cells_str = []
        for nm, _ in CELLS:
            vals = [_perf_stats(r[1][nm][0], p) for r in recs]
            rr, ww = _avg([v[0] for v in vals]), _avg([v[1] for v in vals])
            agg[(nm, p)] = (rr, ww)
            cells_str.append(f"{rr:+.2f}%/{ww:.0f}%" if rr is not None else "—")
        out.append(f"| T+{p} | " + " | ".join(cells_str) + " |")

    out += ["", "## 关键 Δ", "",
            "| 周期 | BL3−base | BL4−base | B_noquota−base | BL3−B_noquota | BL4−B_noquota |",
            "|---|---:|---:|---:|---:|---:|"]
    for p in PERIODS:
        b = agg[("base", p)][0]; bn = agg[("B_noquota", p)][0]
        def dv(nm, ref):
            v = agg[(nm, p)][0]
            return f"{v - ref:+.2f}%" if (v is not None and ref is not None) else "—"
        out.append(f"| T+{p} | {dv('BL3', b)} | {dv('BL4', b)} | {dv('B_noquota', b)} | "
                   f"{dv('BL3', bn)} | {dv('BL4', bn)} |")
    out += ["", "> 看点: BL3/BL4 是否同时赢 base(净增)和 B_noquota(混合优于纯factorgcl?); "
            "L2 是否回到 ~7 只混合(非缩水); 胜率回升; T+3/T+5 最成熟."]

    fp = BASE / 'output' / 'factorgcl_l1_footprint_ab.md'
    fp.write_text("\n".join(out) + "\n", encoding='utf-8')
    print("\n=== 关键 Δ vs base ===")
    for p in PERIODS:
        b = agg[("base", p)][0]
        if b is None:
            print(f"T+{p}: base 未成熟"); continue
        line = f"T+{p}: "
        for nm, _ in CELLS:
            v = agg[(nm, p)][0]
            line += f"{nm} {(v-b):+.2f}% | " if v is not None else f"{nm} — | "
        print(line)
    print(f"\n→ {fp}")


if __name__ == '__main__':
    main()
