#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四格(+no-proxy 参照 = 五格) full-pipeline A/B：动态调权(A) × FactorGCL 第三路救回(B)。

比【最终 L2 picks】T+3/5/10/20，同引擎/同 OOS 日集/OOS-clean 分数/gap-fill TDX。

格子 (dyn=v10动态调权, fg=FactorGCL第三路, proxy=pattern_score代理救回):
  base          dyn0 fg0          —— 现状基线
  A_dyn         dyn1 fg0          —— 仅动态调权
  B0_fg_noproxy dyn0 fg1 proxy0   —— FactorGCL 原样(pattern_score=0, 复现 +0.14%)
  B_fg_proxy    dyn0 fg1 proxy1   —— FactorGCL + pattern 代理救回(主治 85% 漏点)
  AB            dyn1 fg1 proxy1   —— 两者叠加

切换方式(不改生产/不动 config):
  dyn   → 直接设 factor_lib._v10_w_cache (固定 or v10_dynamic_weights.json)
  fg    → env FACTORGCL_L1
  proxy → env FACTORGCL_PATTERN_PROXY
"""
import os, sys, json
for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
from pathlib import Path
BASE = Path(__file__).parent
# 必须在 historical_backtest 懒加载 factorgcl_l1 之前设 OOS-clean 分数表
os.environ['FACTORGCL_SCORES_FP'] = str(BASE / 'output' / 'factorgcl_scores_oos.parquet')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)

import numpy as np
import pandas as pd
import historical_backtest as H
import factor_lib
import v10_dynamic_weights as vdw

PERIODS = [3, 5, 10, 20]
FIX_W = dict(factor_lib._FIXED_V10_W)


def compute_dyn_w_asof(cut_signal: str, roll: int = 60):
    """按 cut_signal 之前(信号日 ret5 已实现)的数据现算动态权重 —— 防 look-ahead。
    生产 json 的窗口与 OOS 测试期重叠会泄漏，故 A/B 必须 point-in-time 重算。"""
    df = pd.read_parquet(vdw.PANEL); df['date'] = df['date'].astype(str)
    df = df[df.date <= cut_signal]
    win = sorted(df.date.unique())[-roll:]
    sub = df[df.date.isin(win)]
    icir = {}
    for c in vdw.COMP4:
        ic = list(vdw.daily_ic(sub, c).values())
        icir[c] = max(0.0, np.mean(ic) / np.std(ic)) if len(ic) >= 5 and np.std(ic) > 1e-9 else 0.0
    tot = sum(icir.values())
    if tot < 1e-9:
        base = {"tail_n": 0.45, "wvma_s": 0.25, "dv_n": 0.15, "dd_n": 0.05}
        wj = {c: base[c] / sum(base.values()) for c in vdw.COMP4}
    else:
        wj = {c: icir[c] / tot for c in vdw.COMP4}
    W = {c: round(0.90 * wj[c], 4) for c in vdw.COMP4}
    W["qsv6"] = vdw.QSV6_W
    print(f"  [dyn] as-of≤{cut_signal} 现算权重(防泄漏): {W} | 窗口 {win[0]}..{win[-1]}")
    return {**FIX_W, **W}

DYN_W = None   # 在 main() 中按 cut point-in-time 现算

CELLS = [
    ("base",          dict(dyn=False, fg=False, proxy=False)),
    ("A_dyn",         dict(dyn=True,  fg=False, proxy=False)),
    ("B0_fg_noproxy", dict(dyn=False, fg=True,  proxy=False)),
    ("B_fg_proxy",    dict(dyn=False, fg=True,  proxy=True)),
    ("AB",            dict(dyn=True,  fg=True,  proxy=True)),
]


def configure(cfg):
    factor_lib._v10_w_cache = DYN_W if cfg['dyn'] else FIX_W
    if cfg['fg']:
        os.environ['FACTORGCL_L1'] = '1'
    else:
        os.environ.pop('FACTORGCL_L1', None)
    if cfg['proxy']:
        os.environ['FACTORGCL_PATTERN_PROXY'] = '1'
    else:
        os.environ.pop('FACTORGCL_PATTERN_PROXY', None)


def _perf_stats(perf, period):
    if not perf or not perf.get('stocks'):
        return None, None, 0
    rets = [s.get(f'return_t{period}') for s in perf['stocks']]
    rets = [r for r in rets if r is not None]
    if not rets:
        return None, None, 0
    return float(np.mean(rets)), float(np.mean([r > 0 for r in rets]) * 100), len(rets)


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def main():
    global DYN_W
    sc = pd.read_parquet(BASE / 'output' / 'factorgcl_scores_oos.parquet')
    days = np.sort(sc.date.astype(str).unique())
    cut = days[int(len(days) * 0.7)]
    oos = [d for d in days if d > cut]
    print(f"五格 full-pipeline A/B: cut={cut}, OOS {len(oos)}日 {oos[0]}..{oos[-1]}")
    # dyn 权重 point-in-time 现算(信号日 ret5 须在 cut 前实现, 留 ~9 自然日 buffer)防泄漏
    from datetime import datetime, timedelta
    cut_signal = (datetime.strptime(cut, "%Y%m%d") - timedelta(days=9)).strftime("%Y%m%d")
    DYN_W = compute_dyn_w_asof(cut_signal)

    bt = H.HistoricalBacktest(months=3, verbose=False, factor_set='v10')
    bt._init_engine()
    import gap_fill_tushare
    gap_fill_tushare.patch_engine(bt._de, verbose=False)
    bt._cache._data.clear(); bt._cache._loaded = False
    bt._cache.preload(bt._codes, verbose=False)
    print("  [gap] TDX 已补至 tushare 近端, 重载缓存完成")

    # recs[day][cell_name] = (perf_l2, l2_count, n_fg)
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
    # 清理 env
    os.environ.pop('FACTORGCL_L1', None); os.environ.pop('FACTORGCL_PATTERN_PROXY', None)

    # 聚合
    out = ["# 五格 full-pipeline A/B — 动态调权 × FactorGCL 第三路救回",
           "",
           f"cut={cut}, OOS {len(oos)}日 ({oos[0]}..{oos[-1]}), 最终 L2 picks, 同引擎/OOS-clean/gap-fill.",
           "",
           "格子: base=现状 | A_dyn=动态调权 | B0=FactorGCL原样(proxy0) | B=FactorGCL+pattern救回 | AB=叠加",
           ""]
    # 每格 L2 规模 / 第三路入选
    out.append("## 选股规模")
    out.append("")
    out.append("| 格子 | L2均/日 | 第三路入终选均/日 |")
    out.append("|---|---:|---:|")
    for nm, _ in CELLS:
        l2n = np.mean([r[1][nm][1] for r in recs])
        fgn = np.mean([r[1][nm][2] for r in recs])
        out.append(f"| {nm} | {l2n:.1f} | {fgn:.2f} |")
    out.append("")

    # 主表: 每格 × 周期
    out.append("## 终选 T+N 收益 / 胜率")
    out.append("")
    header = "| 周期 | 成熟日 | " + " | ".join(f"{nm} ret/胜率" for nm, _ in CELLS) + " |"
    out.append(header)
    out.append("|---|---:|" + "---:|" * len(CELLS))
    agg = {}  # (cell, period) -> (ret, win)
    for p in PERIODS:
        cells_str = []
        n_mature = 0
        for nm, _ in CELLS:
            vals = [_perf_stats(r[1][nm][0], p) for r in recs]
            nm_mature = sum(1 for v in vals if v[0] is not None)
            n_mature = max(n_mature, nm_mature)
            rr, ww = _avg([v[0] for v in vals]), _avg([v[1] for v in vals])
            agg[(nm, p)] = (rr, ww)
            cells_str.append(f"{rr:+.2f}%/{ww:.0f}%" if rr is not None else "—")
        out.append(f"| T+{p} | {n_mature} | " + " | ".join(cells_str) + " |")
    out.append("")

    # 关键 Δ (vs base, 及 proxy 救回增量 B - B0)
    out.append("## 关键 Δ (vs base; proxy 救回 = B − B0)")
    out.append("")
    out.append("| 周期 | A−base | B0−base(FactorGCL原样) | B−base(救回后) | **B−B0(proxy净增)** | AB−base |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for p in PERIODS:
        b = agg[("base", p)][0]
        def dv(nm):
            v = agg[(nm, p)][0]
            return f"{v - b:+.2f}%" if (v is not None and b is not None) else "—"
        bb0 = agg[("B_fg_proxy", p)][0]; b0 = agg[("B0_fg_noproxy", p)][0]
        proxy_inc = f"{bb0 - b0:+.2f}%" if (bb0 is not None and b0 is not None) else "—"
        out.append(f"| T+{p} | {dv('A_dyn')} | {dv('B0_fg_noproxy')} | {dv('B_fg_proxy')} | "
                   f"**{proxy_inc}** | {dv('AB')} |")
    out.append("")
    out.append("> 解读重点: B−B0 = pattern_score 代理救回的净增量(诊断主治项); "
               "T+3/T+5 数据最成熟(gap-fill 止于 20260611), T+10/T+20 部分未成熟.")

    fp = BASE / 'output' / 'factorgcl_l1_fourcell_ab.md'
    fp.write_text("\n".join(out) + "\n", encoding='utf-8')
    # 控制台简报
    print("\n=== 关键 Δ (vs base) ===")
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
