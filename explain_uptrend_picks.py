#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
解释选股清单的理由

读取 predict_today_<date>.parquet (命中列表) + 对应 1h 缓存，
为每只股票重新提取 MA5 上拐 bar 时刻的特征值，
按训练集分位数做自然语言转化输出。
"""
import os, sys, argparse
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import pandas as pd
import numpy as np
from pathlib import Path
from uptrend_signal import _compute_features_at_last_bar, FEATURE_COLS

OUT = Path("output/uptrend_samples")
HOURLY = OUT / "hourly"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', type=str, default='20260522')
    ap.add_argument('--top-n', type=int, default=30)
    return ap.parse_args()


def grade(val, low_thresh, high_thresh, low_label, mid_label, high_label):
    if pd.isna(val): return f"({low_label}/{mid_label}/{high_label} 数据缺)"
    if val < low_thresh: return low_label
    if val < high_thresh: return mid_label
    return high_label


def explain(feat: dict) -> list:
    """把特征值转成自然语言要点。返回字符串列表。"""
    pts = []

    # MA5 上拐强度
    ma5_s = feat.get('ma5_slope_5')
    if ma5_s is not None:
        if ma5_s > 1: pts.append(f"MA5 斜率 +{ma5_s:.1f}% / 5bar → **强势上拐启动**")
        elif ma5_s > 0: pts.append(f"MA5 斜率 +{ma5_s:.1f}% → 温和上拐")
        elif ma5_s > -2: pts.append(f"MA5 斜率 {ma5_s:.1f}% → 拐头初期（前期下行)")
        else: pts.append(f"MA5 斜率 {ma5_s:.1f}% → 深跌后反弹（高弹性）")

    # 前期涨幅
    ret5 = feat.get('ret_5b')
    if ret5 is not None:
        if ret5 > 5: pts.append(f"5bar 涨幅 +{ret5:.1f}% → 已有强 momentum")
        elif ret5 > 2: pts.append(f"5bar 涨幅 +{ret5:.1f}% → 启动期 momentum")
        elif ret5 > -2: pts.append(f"5bar 涨幅 {ret5:+.1f}% → 横盘转向")
        else: pts.append(f"5bar 涨幅 {ret5:.1f}% → 跌势中拐头")

    # 量能
    vr5 = feat.get('vol_ratio_5')
    if vr5 is not None:
        if vr5 > 2: pts.append(f"5bar 量比 {vr5:.2f}x → **显著放量**")
        elif vr5 > 1.3: pts.append(f"5bar 量比 {vr5:.2f}x → 量能放大")
        elif vr5 > 0.8: pts.append(f"5bar 量比 {vr5:.2f}x → 量能平稳")
        else: pts.append(f"5bar 量比 {vr5:.2f}x → 缩量")

    # 价格位置
    pos20 = feat.get('pos_20b')
    if pos20 is not None:
        if pos20 > 0.85: pts.append(f"20bar 位置 {pos20*100:.0f}% → 接近近期高位")
        elif pos20 > 0.5: pts.append(f"20bar 位置 {pos20*100:.0f}% → 中上位置")
        elif pos20 > 0.2: pts.append(f"20bar 位置 {pos20*100:.0f}% → 中下位置")
        else: pts.append(f"20bar 位置 {pos20*100:.0f}% → 接近近期低位（底部反弹）")

    # 距离 MA20
    dist20 = feat.get('dist_ma20')
    if dist20 is not None:
        if dist20 > 3: pts.append(f"距 MA20 +{dist20:.1f}% → 突破均线运行上方")
        elif dist20 > 0: pts.append(f"距 MA20 +{dist20:.1f}% → 站上均线")
        elif dist20 > -3: pts.append(f"距 MA20 {dist20:.1f}% → 贴近均线下方")
        else: pts.append(f"距 MA20 {dist20:.1f}% → 远低于均线")

    # ATR (波动)
    atr = feat.get('atr_pct')
    if atr is not None:
        if atr > 3: pts.append(f"ATR {atr:.1f}% → 高波动空间")
        elif atr > 1.5: pts.append(f"ATR {atr:.1f}% → 中等波动")
        else: pts.append(f"ATR {atr:.1f}% → 低波动")

    # KDJ J
    kj = feat.get('kdj_j')
    if kj is not None:
        if kj > 90: pts.append(f"KDJ J={kj:.0f} → 强超买（注意短期回调）")
        elif kj > 50: pts.append(f"KDJ J={kj:.0f} → 多头区")
        elif kj > 10: pts.append(f"KDJ J={kj:.0f} → 中性偏弱")
        else: pts.append(f"KDJ J={kj:.0f} → 超卖区拐头")

    # RSI
    rsi = feat.get('rsi14')
    if rsi is not None:
        if rsi > 70: pts.append(f"RSI {rsi:.0f} → 超买区")
        elif rsi > 50: pts.append(f"RSI {rsi:.0f} → 多头区")
        elif rsi > 30: pts.append(f"RSI {rsi:.0f} → 中性偏弱")
        else: pts.append(f"RSI {rsi:.0f} → 超卖区")

    # MACD HIST
    mh = feat.get('macd_hist')
    if mh is not None:
        if mh > 0: pts.append(f"MACD HIST +{mh:.3f} → 红柱（多头）")
        else: pts.append(f"MACD HIST {mh:.3f} → 绿柱（空头/拐头早期）")

    return pts


def main():
    args = parse_args()
    hit_fp = OUT / f"predict_today_{args.date}.parquet"
    if not hit_fp.exists():
        print(f"not found: {hit_fp}"); return
    hits = pd.read_parquet(hit_fp)
    print(f"loaded {len(hits)} hits")

    # 训练集特征分位数作参考（让用户知道阈值含义）
    train = pd.read_parquet(OUT / "features_train.parquet")
    train_pos = train[train.label == 1]
    print(f"\n训练集正样本（持续上涨段起点）特征分位数：")
    print(f"{'feature':<16} {'p25':>8} {'p50':>8} {'p75':>8}")
    for c in ['ma5_slope_5', 'ret_5b', 'vol_ratio_5', 'pos_20b', 'atr_pct', 'kdj_j', 'rsi14']:
        if c in train_pos.columns:
            q = train_pos[c].quantile([0.25, 0.5, 0.75])
            print(f"{c:<16} {q.iloc[0]:>8.2f} {q.iloc[1]:>8.2f} {q.iloc[2]:>8.2f}")

    # 为 top N 出解释
    print(f"\n{'='*70}\n选股理由（Top {args.top_n}, 按 prob 降序）\n{'='*70}\n")

    lines = [f"# 选股理由 — {args.date}\n",
             f"模型: M2 (210 trees, ROC-AUC 0.7687, Top 5% precision 6.81%)",
             f"阈值: prob ≥ 0.75\n",
             f"## 模型 Top-10 全局特征重要性",
             f"\n按训练集分位数衡量\n",
             f"1. ma5_slope_5 (MA5 短期斜率) — 强势上拐启动的核心信号",
             f"2. atr_pct (波动率) — 充足波动空间才有上涨势能",
             f"3. ret_3b/ret_5b (前期涨幅) — momentum 延续",
             f"4. vol_ratio_5 (量比) — 量价配合",
             f"5. kdj_d (KDJ D 线) — 趋势状态",
             f"\n注：模型基于过去 2 年 1h MA5 上拐持续涨段（≥15%涨幅 + ≥7bar + entry 回撤≥-3%）训练。",
             f"**警告**：段终点（涨完 15%）之后 5bar 内 86% 概率回撤；选中后建议短线持仓（5-10 个 1h bar 约 1-2 个交易日），并紧跟 MA5 下拐止盈。\n",
             f"---\n",
             f"## 命中清单 Top {args.top_n}\n"]

    for rank, (_, r) in enumerate(hits.head(args.top_n).iterrows(), 1):
        code = r['ts_code']
        name = r.get('name', '')
        industry = r.get('industry', '')
        market = r.get('market', '')
        close = r['close']
        prob = r['prob']
        pe = r.get('pe_ttm')
        mv = r.get('mv_yi')

        # 重新提取特征
        fp = HOURLY / f"{code.replace('.','_')}.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
        except Exception:
            continue
        feat = _compute_features_at_last_bar(df)
        if feat is None:
            continue

        title = f"### {rank}. {code} {name} ({industry}, {market})"
        meta_parts = [f"**prob {prob:.4f}**", f"close {close:.2f}"]
        if pd.notna(pe): meta_parts.append(f"PE_TTM {pe:.1f}")
        if pd.notna(mv): meta_parts.append(f"市值 {mv:.0f}亿")

        lines.append(title)
        lines.append("- " + " | ".join(meta_parts))
        for pt in explain(feat):
            lines.append(f"  - {pt}")
        lines.append("")

        # 打印到屏幕
        print(title)
        print("- " + " | ".join(meta_parts))
        for pt in explain(feat):
            print(f"  - {pt}")
        print()

    out_md = OUT / f"explain_picks_{args.date}.md"
    out_md.write_text('\n'.join(lines), encoding='utf-8')
    print(f"\n报告 → {out_md}")


if __name__ == '__main__':
    main()
