#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
徐昂古 XG 信号 + Step 0 单独回测

目标：在不跑完整 L1 双轮的前提下，验证 XG 信号本身的 alpha。

流程：
  1) 选定时间窗口（默认 6 个月），按周一/三/五取交易日
  2) 每个交易日：
     a) 用 Step 0 过滤（市值 30-500 亿、PE_TTM 0~60）→ 候选池
     b) 对池中每只股票（point-in-time，仅用 cutoff 当日及之前数据）
        计算 XG 信号 → 记录 hit
     c) 对 XG=True 的票，按 T+5/10/20/30/40 算未来收益（cutoff 收盘价 → T+N 收盘价）
  3) 汇总：
     · 命中分布（每日命中数、累计命中数）
     · 整体 win_rate / avg_return / median_return / sharpe
     · 跨期 portfolio sharpe（每日等权组合 → 时间序列）
     · 基准对比：同期 Step 0 候选池随机抽样的等权基线

输出：
  output/xang_backtest_<months>m.json     原始回测数据
  output/xang_backtest_<months>m.md       汇总报告
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

# 关代理 + DNS（继承 data_engine 的 patch）
import data_engine  # noqa: F401
from config import load_config
from fundamentals_cache import filter_universe
from xang_signal import compute_xg_from_df, compute_xg_series

BASE_DIR = Path(__file__).parent
EVAL_PERIODS = [5, 10, 20, 30, 40]


# ─────────────────────────────────────────────────────────────────
#  日历与交易日选择
# ─────────────────────────────────────────────────────────────────

def load_trading_days_from_tdx(de, ref_code: str = "600000") -> List[str]:
    """用一只蓝筹股的交易日历作为 A 股交易日列表"""
    df = de._tdx.daily(symbol=ref_code)
    if df is None or len(df) == 0:
        raise RuntimeError(f"无法读 {ref_code} 数据来构建交易日历")
    if "date" in df.columns:
        days = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").tolist()
    else:
        days = pd.to_datetime(df.index).strftime("%Y%m%d").tolist()
    return sorted(set(days))


def pick_backtest_dates(trading_days: List[str], months: int,
                        sample_weekday: bool = True) -> List[str]:
    """选最近 N 个月的回测日期：默认周一/三/五，给 T+40 留够 60 天观察期"""
    today = datetime.now()
    start = today - timedelta(days=months * 30)
    cutoff_buffer = today - timedelta(days=70)  # T+40 + buffer

    candidates = []
    for d in trading_days:
        dt = datetime.strptime(d, "%Y%m%d")
        if dt < start or dt > cutoff_buffer:
            continue
        if sample_weekday and dt.weekday() not in (0, 2, 4):
            continue
        candidates.append(d)
    return candidates


# ─────────────────────────────────────────────────────────────────
#  TDX 缓存（复用 historical_backtest.TdxCache）
# ─────────────────────────────────────────────────────────────────

class TdxCache:
    def __init__(self, de):
        self._de = de
        self._data: Dict[str, pd.DataFrame] = {}

    def preload(self, codes: List[str], verbose=True):
        t0 = time.time()
        for i, code in enumerate(codes):
            try:
                df = self._de._tdx.daily(symbol=code)
                if df is not None and len(df) > 0:
                    self._data[code] = df
            except Exception:
                pass
            if verbose and (i + 1) % 1000 == 0:
                print(f"  [缓存] {i+1}/{len(codes)}…", flush=True)
        print(f"  [缓存] {len(self._data)}/{len(codes)} 只加载，耗时 {time.time()-t0:.1f}s")

    def get_bars_upto(self, code: str, cutoff_date: str, days: int = 500):
        df = self._data.get(code)
        if df is None or len(df) == 0:
            return None
        if "date" in df.columns:
            ds = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
        else:
            ds = pd.Series(df.index).apply(lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
        mask = ds <= cutoff_date
        f = df[mask]
        if len(f) < 200:
            return None
        return f.tail(days)

    def close_at_or_after(self, code: str, target_date: str):
        """返回 >= target_date 的第一个交易日的收盘价"""
        df = self._data.get(code)
        if df is None or len(df) == 0:
            return None
        if "date" in df.columns:
            ds = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
        else:
            ds = pd.Series(df.index).apply(lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
        c_col = "close" if "close" in df.columns else ("收盘" if "收盘" in df.columns else None)
        if c_col is None:
            return None
        idx = np.searchsorted(ds, target_date, side="left")
        if idx >= len(ds):
            return None
        try:
            v = float(df[c_col].iloc[idx])
            return v if v > 0 else None
        except Exception:
            return None


def trading_day_offset(base_date: str, n_trading_days: int) -> str:
    dt = datetime.strptime(base_date, "%Y%m%d")
    natural = int(n_trading_days * 1.4) + 2
    return (dt + timedelta(days=natural)).strftime("%Y%m%d")


# ─────────────────────────────────────────────────────────────────
#  单日扫描
# ─────────────────────────────────────────────────────────────────

def precompute_xg_per_code(cache: TdxCache, codes: List[str], cfg) -> Dict[str, Dict]:
    """
    对每只股票一次性算完 XG 时序 + 每日 close。
    返回 dict[code] = {dates: np.array(YYYYMMDD str), close: np.array, xg: np.array(bool)}
    """
    print(f"\n[预算 XG] 一次性遍历 {len(codes)} 只股票计算 XG 时序...")
    out = {}
    t0 = time.time()
    skipped = 0
    for i, code in enumerate(codes):
        df = cache._data.get(code)
        if df is None or len(df) < 250:
            skipped += 1
            continue

        c_col = "close" if "close" in df.columns else ("收盘" if "收盘" in df.columns else None)
        h_col = "high"  if "high"  in df.columns else ("最高" if "最高" in df.columns else None)
        l_col = "low"   if "low"   in df.columns else ("最低" if "最低" in df.columns else None)
        v_col = ("volume" if "volume" in df.columns else
                 ("vol" if "vol" in df.columns else
                  ("成交量" if "成交量" in df.columns else None)))
        if not all([c_col, h_col, l_col, v_col]):
            skipped += 1
            continue

        if "date" in df.columns:
            dates = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
        else:
            dates = pd.Series(df.index).apply(
                lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values

        close = df[c_col].astype(float).values
        try:
            xg_res = compute_xg_series(
                close, df[h_col].astype(float).values,
                df[l_col].astype(float).values,
                df[v_col].astype(float).values,
                vol_ratio=cfg.xg_vol_ratio, bwl_max=cfg.xg_bwl_max,
            )
        except Exception:
            skipped += 1
            continue

        out[code] = {
            "dates": dates,
            "close": close,
            "xg":    xg_res["xg"],
            "bwl":   xg_res["bwl"],
            "swma_llv_bars": xg_res["swma_llv_bars"],
        }
        if (i + 1) % 1000 == 0:
            print(f"  [预算] {i+1}/{len(codes)}…", flush=True)
    print(f"[预算 XG] 完成 {len(out)} 只（跳过 {skipped} 只），耗时 {time.time()-t0:.1f}s")
    return out


def scan_one_date(precomputed: Dict[str, Dict], codes: List[str], date_str: str,
                  cfg) -> Dict:
    """
    单个 cutoff 日期：Step 0 过滤 → 查 XG 时序表 → 算未来收益
    """
    # Step 0
    res = filter_universe(codes, date_str,
                          mv_low=cfg.mv_low, mv_high=cfg.mv_high,
                          pe_max=cfg.pe_max, pe_field=cfg.pe_field)
    pool = res["kept"]

    hits = []
    baseline_returns = {p: [] for p in EVAL_PERIODS}

    for code in pool:
        rec = precomputed.get(code)
        if rec is None:
            continue
        dates = rec["dates"]
        idx = np.searchsorted(dates, date_str, side="right") - 1
        if idx < 200 or idx >= len(dates):
            continue
        # 必须 cutoff 当日确实有数据（避免停牌日错位）
        if dates[idx] != date_str and idx + 1 < len(dates) and dates[idx + 1] <= date_str:
            idx = idx + 1
        rec_close = float(rec["close"][idx])
        if rec_close <= 0:
            continue

        # 基线：池里所有股票（限量取样以加速）
        if len(baseline_returns[5]) < 300:
            for p in EVAL_PERIODS:
                tgt = trading_day_offset(date_str, p)
                fi = np.searchsorted(dates, tgt, side="left")
                if fi < len(dates):
                    fc = float(rec["close"][fi])
                    if fc > 0:
                        baseline_returns[p].append((fc - rec_close) / rec_close * 100)

        # XG hit at this date
        if not bool(rec["xg"][idx]):
            continue

        entry = {"code": code, "rec_close": rec_close,
                 "bwl": float(rec["bwl"][idx]) if not np.isnan(rec["bwl"][idx]) else None,
                 "swma_llv": float(rec["swma_llv_bars"][idx]) if not np.isnan(rec["swma_llv_bars"][idx]) else None}
        for p in EVAL_PERIODS:
            tgt = trading_day_offset(date_str, p)
            fi = np.searchsorted(dates, tgt, side="left")
            if fi < len(dates):
                fc = float(rec["close"][fi])
                if fc > 0:
                    entry[f"return_t{p}"] = round((fc - rec_close) / rec_close * 100, 2)
                else:
                    entry[f"return_t{p}"] = None
            else:
                entry[f"return_t{p}"] = None
        hits.append(entry)

    baseline_summary = {}
    for p in EVAL_PERIODS:
        rets = baseline_returns[p]
        if rets:
            wins = [r for r in rets if r > 0]
            baseline_summary[f"t{p}"] = {
                "n": len(rets),
                "win_rate": round(len(wins) / len(rets) * 100, 1),
                "avg_return": round(float(np.mean(rets)), 2),
            }

    return {
        "date": date_str,
        "total_pool": len(codes),
        "after_step0": len(pool),
        "xg_hits": hits,
        "baseline_summary": baseline_summary,
    }


# ─────────────────────────────────────────────────────────────────
#  汇总
# ─────────────────────────────────────────────────────────────────

def summarize(daily_results: List[Dict]) -> Dict:
    """聚合所有日期的命中，算整体 + 跨期 portfolio sharpe"""
    all_hits = []
    daily_portfolio = {p: [] for p in EVAL_PERIODS}  # 每日 portfolio 平均收益序列
    baseline_portfolio = {p: [] for p in EVAL_PERIODS}

    for day in daily_results:
        all_hits.extend(day["xg_hits"])
        # 每日 portfolio = 当日所有 XG=True 票的等权平均
        for p in EVAL_PERIODS:
            rets = [h.get(f"return_t{p}") for h in day["xg_hits"]
                    if h.get(f"return_t{p}") is not None]
            if rets:
                daily_portfolio[p].append(np.mean(rets))
            bs = day.get("baseline_summary", {}).get(f"t{p}")
            if bs and bs.get("n", 0) > 0:
                baseline_portfolio[p].append(bs["avg_return"])

    summary = {
        "n_dates": len(daily_results),
        "total_hits": len(all_hits),
        "avg_hits_per_day": round(len(all_hits) / max(len(daily_results), 1), 2),
        "by_period": {},
    }

    for p in EVAL_PERIODS:
        rets = [h.get(f"return_t{p}") for h in all_hits if h.get(f"return_t{p}") is not None]
        port = daily_portfolio[p]
        bench_port = baseline_portfolio[p]

        section = {"n_samples": len(rets)}
        if rets:
            wins = [r for r in rets if r > 0]
            section["win_rate"] = round(len(wins) / len(rets) * 100, 1)
            section["avg_return"] = round(float(np.mean(rets)), 2)
            section["median_return"] = round(float(np.median(rets)), 2)
            section["std_return"] = round(float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0, 2)
            section["max_gain"] = round(float(np.max(rets)), 2)
            section["max_loss"] = round(float(np.min(rets)), 2)
            # 截面 Sharpe-like：单期 mean/std（无年化）
            if section["std_return"] > 0:
                section["cross_sectional_sharpe"] = round(
                    section["avg_return"] / section["std_return"], 3)

        # 跨期 portfolio sharpe（每日 portfolio mean 作为时间序列）
        if len(port) >= 3:
            port_mean = float(np.mean(port))
            port_std = float(np.std(port, ddof=1))
            if port_std > 0:
                # 年化：每个回测样本对应 ~T+p 持仓周期，年化乘 sqrt(252/p)
                ann_factor = np.sqrt(252.0 / p)
                section["portfolio_avg"] = round(port_mean, 2)
                section["portfolio_std"] = round(port_std, 2)
                section["portfolio_sharpe_period"] = round(port_mean / port_std, 3)
                section["portfolio_sharpe_annualized"] = round(
                    port_mean / port_std * ann_factor, 3)

        # 基准对比
        if bench_port and len(bench_port) >= 3:
            b_mean = float(np.mean(bench_port))
            b_std = float(np.std(bench_port, ddof=1))
            section["baseline_portfolio_avg"] = round(b_mean, 2)
            if b_std > 0:
                section["baseline_sharpe_period"] = round(b_mean / b_std, 3)
            section["alpha_vs_baseline"] = round(
                section.get("portfolio_avg", 0) - b_mean, 2)

        summary["by_period"][f"t{p}"] = section

    return summary


def write_report(summary: Dict, daily: List[Dict], out_md: Path, months: int):
    lines = [
        f"# 徐昂古 XG 信号回测报告（{months} 个月）",
        "",
        f"- 回测日期数: **{summary['n_dates']}**",
        f"- 总命中数: **{summary['total_hits']}**",
        f"- 日均命中: **{summary['avg_hits_per_day']}** 只",
        "",
        "## XG 信号未来收益指标",
        "",
        "| 周期 | 命中数 | 胜率 | 平均收益 | 中位收益 | 标准差 | 最大涨 | 最大跌 | 截面 Sharpe |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in EVAL_PERIODS:
        s = summary["by_period"].get(f"t{p}", {})
        if not s:
            continue
        lines.append(
            f"| T+{p} | {s.get('n_samples',0)} | {s.get('win_rate','-'):>5}% | "
            f"{s.get('avg_return','-'):>+5}% | {s.get('median_return','-'):>+5}% | "
            f"{s.get('std_return','-'):>5}% | {s.get('max_gain','-'):>+5}% | "
            f"{s.get('max_loss','-'):>+5}% | {s.get('cross_sectional_sharpe','-')} |"
        )

    lines += [
        "",
        "## 跨期 Portfolio Sharpe（每日 XG 等权组合 → 时间序列）",
        "",
        "| 周期 | Portfolio 均值 | Portfolio 标准差 | 周期 Sharpe | 年化 Sharpe | 基准均值 | Alpha |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in EVAL_PERIODS:
        s = summary["by_period"].get(f"t{p}", {})
        lines.append(
            f"| T+{p} | {s.get('portfolio_avg','-')}% | {s.get('portfolio_std','-')}% | "
            f"{s.get('portfolio_sharpe_period','-')} | {s.get('portfolio_sharpe_annualized','-')} | "
            f"{s.get('baseline_portfolio_avg','-')}% | {s.get('alpha_vs_baseline','-'):>+5}% |"
        )

    lines += [
        "",
        "## 解读说明",
        "- **胜率**：未来 T+N 日相对推荐日收盘价收涨的样本占比",
        "- **截面 Sharpe**：单期内 mean/std（衡量横向离散度）",
        "- **跨期 Portfolio Sharpe**：把每日 XG 等权组合的 T+N 收益当作时序序列，年化 = period × √(252/N)",
        "- **基准**：每个回测日 Step 0 过滤后池子的等权抽样（取前 200 只）作为对照",
        "- **Alpha**：XG 组合 vs 基准组合的超额收益（百分点）",
    ]

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告写入: {out_md}")


# ─────────────────────────────────────────────────────────────────
#  主入口
# ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="徐昂古 XG 信号回测")
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--sample-weekday", action=argparse.BooleanOptionalAction,
                    default=True, help="只用周一/三/五（默认开启，--no-sample-weekday 覆盖整周）")
    ap.add_argument("--sample-codes", type=int, default=0,
                    help="股票池抽样上限（0=全市场）")
    args = ap.parse_args()

    cfg = load_config()
    from data_engine import DataEngine
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    # 股票池
    sl_path = BASE_DIR / "output" / "stock_list.json"
    all_codes = list(json.loads(sl_path.read_text(encoding="utf-8"))["data"].keys())
    # 排除北交所（920xxx）和小代码
    all_codes = [c for c in all_codes
                 if c.startswith(("60", "00", "30", "688")) and not c.startswith("920")]
    if args.sample_codes > 0:
        all_codes = all_codes[:args.sample_codes]
    print(f"[池] 股票数: {len(all_codes)}")

    # 交易日历
    trading_days = load_trading_days_from_tdx(de)
    dates = pick_backtest_dates(trading_days, args.months, args.sample_weekday)
    print(f"[日期] 选定 {len(dates)} 个交易日（{dates[0]} ~ {dates[-1]}）")

    # 预加载 TDX 缓存
    cache = TdxCache(de)
    cache.preload(all_codes, verbose=True)

    # 一次性预算每只股票的 XG 时序
    precomputed = precompute_xg_per_code(cache, all_codes, cfg)

    # 扫描
    daily = []
    t0 = time.time()
    for i, d in enumerate(dates):
        td = time.time()
        res = scan_one_date(precomputed, all_codes, d, cfg)
        elapsed = time.time() - td
        print(f"  [{i+1}/{len(dates)}] {d}: pool={res['after_step0']} hits={len(res['xg_hits'])} ({elapsed:.1f}s)")
        daily.append(res)

    total_t = time.time() - t0
    print(f"\n扫描完成，总耗时 {total_t/60:.1f} 分钟")

    # 汇总
    summary = summarize(daily)

    # 输出
    out_dir = BASE_DIR / "output"
    out_dir.mkdir(exist_ok=True)
    out_json = out_dir / f"xang_backtest_{args.months}m.json"
    out_md = out_dir / f"xang_backtest_{args.months}m.md"

    out_json.write_text(json.dumps({"summary": summary, "daily": daily},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"原始数据: {out_json}")
    write_report(summary, daily, out_md, args.months)

    # 控制台速览
    print("\n=== 汇总速览 ===")
    print(f"日期数: {summary['n_dates']}, 命中数: {summary['total_hits']}, 日均: {summary['avg_hits_per_day']}")
    for p in EVAL_PERIODS:
        s = summary["by_period"].get(f"t{p}", {})
        if s.get("n_samples"):
            print(f"  T+{p:>2}: 胜率={s.get('win_rate'):>5}% 均值={s.get('avg_return'):>+6}% "
                  f"σ={s.get('std_return'):>5}% PS={s.get('portfolio_sharpe_period','-')} "
                  f"PSA={s.get('portfolio_sharpe_annualized','-')} α={s.get('alpha_vs_baseline','-')}")


if __name__ == "__main__":
    main()
