#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配额 A/B：FactorGCL pattern 代理救回后用【终选配额上限】收口 100% 挤占。

五格 A/B 已证 B(proxy=qs) 收益救回成功(T+5 +0.73% vs base)但 factorgcl 占满终选(7.02/7.0)、
T+3 胜率 50→46%。本脚本测【配额上限】: factorgcl 在终选最多占 k 只, 其余留双轮(保分散度)。

格子 (全 fixed 权重; A 动态调权已证终选 alpha≈0, 不参与):
  base       fg0                  —— 现状
  B_noquota  fg1 proxy1 quota0    —— 救回但 100% 挤占(参照)
  Bq3        fg1 proxy1 quota3    —— factorgcl 最多 3/终选
  Bq4        fg1 proxy1 quota4    —— factorgcl 最多 4/终选

切换: fg→env FACTORGCL_L1; proxy→env FACTORGCL_PATTERN_PROXY; quota→env FACTORGCL_L2_QUOTA.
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
    ("base",      dict(fg=False, proxy=False, quota=0)),
    ("B_noquota", dict(fg=True,  proxy=True,  quota=0)),
    ("Bq3",       dict(fg=True,  proxy=True,  quota=3)),
    ("Bq4",       dict(fg=True,  proxy=True,  quota=4)),
]


def configure(cfg):
    factor_lib._v10_w_cache = FIX_W            # 固定权重(A 动态调权已排除)
    if cfg['fg']:
        os.environ['FACTORGCL_L1'] = '1'
    else:
        os.environ.pop('FACTORGCL_L1', None)
    if cfg['proxy']:
        os.environ['FACTORGCL_PATTERN_PROXY'] = '1'
    else:
        os.environ.pop('FACTORGCL_PATTERN_PROXY', None)
    if cfg['quota'] > 0:
        os.environ['FACTORGCL_L2_QUOTA'] = str(cfg['quota'])
    else:
        os.environ.pop('FACTORGCL_L2_QUOTA', None)


def _clear_env():
    for k in ('FACTORGCL_L1', 'FACTORGCL_PATTERN_PROXY', 'FACTORGCL_L2_QUOTA'):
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
    print(f"配额 A/B: cut={cut}, OOS {len(oos)}日 {oos[0]}..{oos[-1]}")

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
            n_fg = sum(1 for c in r['l2_codes']
                       if r['l1_details'].get(c, {}).get('source') == 'factorgcl')
            row[name] = (r.get('perf_l2'), r['l2_count'], n_fg)
        recs.append((d, row))
        msg = " | ".join(f"{nm}:L2={row[nm][1]}(fg{row[nm][2]})" for nm, _ in CELLS)
        print(f"  [{i+1}/{len(oos)}] {d}  {msg}")
    _clear_env()

    out = ["# 配额 A/B — FactorGCL pattern 代理救回 + 终选配额上限收口",
           "",
           f"cut={cut}, OOS {len(oos)}日 ({oos[0]}..{oos[-1]}), 最终 L2 picks, 同引擎/OOS-clean/gap-fill.",
           "",
           "base=现状 | B_noquota=救回但100%挤占 | Bq3=factorgcl≤3/终选 | Bq4=≤4/终选",
           "",
           "## 选股规模",
           "",
           "| 格子 | L2均/日 | 第三路入终选均/日 |",
           "|---|---:|---:|"]
    for nm, _ in CELLS:
        l2n = np.mean([r[1][nm][1] for r in recs])
        fgn = np.mean([r[1][nm][2] for r in recs])
        out.append(f"| {nm} | {l2n:.1f} | {fgn:.2f} |")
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
            "| 周期 | Bq3−base | Bq4−base | B_noquota−base | Bq3−B_noquota(配额代价) | Bq4−B_noquota |",
            "|---|---:|---:|---:|---:|---:|"]
    for p in PERIODS:
        b = agg[("base", p)][0]; bn = agg[("B_noquota", p)][0]
        def dv(nm, ref):
            v = agg[(nm, p)][0]
            return f"{v - ref:+.2f}%" if (v is not None and ref is not None) else "—"
        out.append(f"| T+{p} | {dv('Bq3', b)} | {dv('Bq4', b)} | {dv('B_noquota', b)} | "
                   f"{dv('Bq3', bn)} | {dv('Bq4', bn)} |")
    out += ["", "> 看点: Bq3/Bq4 vs base = 配额版净增; vs B_noquota = 配额牺牲多少收益换分散度; "
            "胜率回升程度; T+3/T+5 最成熟."]

    fp = BASE / 'output' / 'factorgcl_l1_quota_ab.md'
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
