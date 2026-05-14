#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LBC 实盘 / 历史单日推理 — Top-20 候选生成

用法:
  # 实盘（默认今天）
  python predict_bottom_today.py

  # 历史某一天的模型判断
  python predict_bottom_today.py --date 20240918

  # 调 Top-N 与冷却期
  python predict_bottom_today.py --top-n 30 --cooldown 5

输出:
  output/lbc_signal_<YYYYMMDD>.csv   Top-N 候选清单
  控制台表格打印

策略说明见 docs/features/local-bottom-classifier/proposal/strategy.md
"""
import argparse
import json
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import data_engine  # noqa: F401
from config import load_config
from data_engine import DataEngine
from fundamentals_cache import filter_universe
from build_feature_matrix import (BASE_FEATURE_NAMES,
                                  compute_feature_timeseries)

BASE_DIR = Path(__file__).parent
DEFAULT_MODEL = "output/bottom_baseline_model_B.pkl"

# 与训练保持一致
WIN_LEFT = 15   # B 版因果窗口 [d-15, d+0]
WIN_RIGHT = 0
T = WIN_LEFT + WIN_RIGHT + 1  # 16


def fetch_tushare_daily(target_date: str) -> Dict[str, Dict]:
    """拉 Tushare 某日全市场日线。返回 dict[6位代码] -> {open,high,low,close,vol}"""
    import os
    os.environ['http_proxy'] = ''
    os.environ['https_proxy'] = ''
    import tushare as ts
    from config import load_config
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()
    df = pro.daily(trade_date=target_date)
    if df is None or len(df) == 0:
        return {}
    out = {}
    for _, r in df.iterrows():
        code6 = str(r["ts_code"]).split(".")[0]
        out[code6] = {
            "date": r["trade_date"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low":  float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r["vol"]),
        }
    return out


def _merge_tushare_tail(ohlcv: dict, ts_bar: dict) -> dict:
    """把 Tushare 当日 bar 追加到 TDX 尾部（若 TDX 已有相同日则跳过）"""
    if ts_bar is None:
        return ohlcv
    d = ts_bar["date"]
    dates = ohlcv["dates"]
    if len(dates) > 0 and dates[-1] >= d:
        return ohlcv  # TDX 本身就有，无需补
    return {
        "dates":  np.append(dates, d),
        "open":   np.append(ohlcv["open"],  ts_bar["open"]),
        "high":   np.append(ohlcv["high"],  ts_bar["high"]),
        "low":    np.append(ohlcv["low"],   ts_bar["low"]),
        "close":  np.append(ohlcv["close"], ts_bar["close"]),
        "volume": np.append(ohlcv["volume"], ts_bar["volume"]),
    }

# 股票池参数（与 build_bottom_labels.py 对齐）
MV_LOW = 30e8
MV_HIGH = 1000e8
PE_MAX = 60.0
PE_FIELD = "pe_ttm"


def load_ohlcv(de, code):
    """拉 TDX 日线，返回 dict"""
    try:
        df = de._tdx.daily(symbol=code)
    except Exception:
        return None
    if df is None or len(df) < 200:
        return None
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
    else:
        dates = pd.Series(df.index).apply(
            lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
    cmap = {"open":"open","high":"high","low":"low","close":"close",
            "开盘":"open","最高":"high","最低":"low","收盘":"close",
            "volume":"volume","vol":"volume","成交量":"volume"}
    cols = {}
    for c in df.columns:
        if c in cmap:
            cols[cmap[c]] = df[c].astype(float).values
    if not {"open","high","low","close","volume"}.issubset(cols.keys()):
        return None
    return {"dates": dates, **cols}


def nearest_trading_day_on_or_before(trading_days: List[str], d: str) -> str:
    """返回 trading_days 中 ≤ d 的最大日期"""
    idx = np.searchsorted(trading_days, d, side="right") - 1
    return trading_days[idx] if idx >= 0 else None


def pick_window(ohlcv, cutoff_date):
    """从 ohlcv 切 [cutoff - WIN_LEFT, cutoff] 窗口；若数据不够或未覆盖到 cutoff 返回 None"""
    dates = ohlcv["dates"]
    idx = np.searchsorted(dates, cutoff_date, side="right") - 1
    if idx < 0 or idx >= len(dates):
        return None
    if dates[idx] != cutoff_date:
        return None  # 该票当日停牌或数据未更新
    if idx < WIN_LEFT:
        return None  # 历史数据不足
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="cutoff YYYYMMDD；默认今天")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--cooldown", type=int, default=5,
                    help="冷却期（交易日），历史 N 天内已输出过的票不再重复")
    ap.add_argument("--history-dir", default="output/lbc_history",
                    help="历史信号输出目录（用于冷却检查）")
    ap.add_argument("--max-codes", type=int, default=0,
                    help="调试用：只跑前 N 只")
    ap.add_argument("--no-cooldown", action="store_true",
                    help="关闭冷却期检查")
    ap.add_argument("--use-tushare", action="store_true",
                    help="用 Tushare 补齐 TDX 尾部缺失日数据（实盘最新日必须开）")
    args = ap.parse_args()

    # === 加载模型 ===
    model_path = BASE_DIR / args.model
    print(f"[模型] {model_path}")
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    lgb_model = bundle["lgb"]
    feat_names = bundle["feature_names"]
    col_names = bundle["col_names"]
    assert len(feat_names) == len(BASE_FEATURE_NAMES), \
        f"feature 数不匹配: model={len(feat_names)} expected={len(BASE_FEATURE_NAMES)}"

    # === 确定 cutoff 日期 ===
    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    # 交易日历：优先 Tushare（最新），回退 TDX
    trading_days = None
    if args.use_tushare:
        try:
            import os
            os.environ['http_proxy'] = ''
            os.environ['https_proxy'] = ''
            import tushare as ts
            ts.set_token(cfg.tushare_token)
            pro = ts.pro_api()
            now_str = datetime.now().strftime("%Y%m%d")
            cal = pro.trade_cal(start_date="20220101", end_date=now_str)
            cal = cal[cal.is_open == 1]
            trading_days = sorted(cal.cal_date.tolist())
            print(f"[日历] Tushare: {len(trading_days)} 交易日, 最新 {trading_days[-1]}")
        except Exception as e:
            print(f"[日历] Tushare 失败 ({e})，回退 TDX")
    if trading_days is None:
        sh_df = de._tdx.daily(symbol="600000")
        if "date" in sh_df.columns:
            trading_days = sorted(pd.to_datetime(sh_df["date"]).dt.strftime("%Y%m%d").unique())
        else:
            trading_days = sorted(pd.Series(sh_df.index).apply(
                lambda x: pd.to_datetime(x).strftime("%Y%m%d")).unique())
        print(f"[日历] TDX: 最新 {trading_days[-1]}")

    raw_date = args.date or datetime.now().strftime("%Y%m%d")
    cutoff = nearest_trading_day_on_or_before(trading_days, raw_date)
    if cutoff is None:
        print(f"  [ERR] 找不到 <= {raw_date} 的交易日"); return
    if cutoff != raw_date:
        print(f"  [WARN] 指定日期 {raw_date} 非交易日，回退到 {cutoff}")
    print(f"[日期] cutoff = {cutoff}")

    # === 全市场代码 ===
    sl_path = BASE_DIR / "output" / "stock_list.json"
    sl_data = json.loads(sl_path.read_text(encoding="utf-8"))["data"]
    all_codes = list(sl_data.keys())
    all_codes = [c for c in all_codes
                 if c.startswith(("60","00","30","688")) and not c.startswith("920")]
    # 排除 ST/退市警示
    n_before = len(all_codes)
    all_codes = [c for c in all_codes
                 if not any(flag in str(sl_data.get(c,{}).get("name",""))
                            for flag in ["ST","*ST","退"])]
    if len(all_codes) < n_before:
        print(f"[池] 剔除 ST/退市 {n_before - len(all_codes)} 只")
    if args.max_codes > 0:
        all_codes = all_codes[:args.max_codes]
    print(f"[池] 初始 {len(all_codes)} 只")

    # === Step 0: PIT 股票池过滤 ===
    t0 = time.time()
    res = filter_universe(all_codes, cutoff,
                          mv_low=MV_LOW, mv_high=MV_HIGH,
                          pe_max=PE_MAX, pe_field=PE_FIELD)
    pool = res["kept"]
    print(f"[Step 0] mv∈[{MV_LOW/1e8:.0f},{MV_HIGH/1e8:.0f}]亿 + PE<{PE_MAX} "
          f"→ {len(pool)} 只 ({time.time()-t0:.1f}s)")

    if len(pool) == 0:
        print("  [ERR] 股票池为空"); return

    # === 冷却期：扫描 history-dir 最近 N 天的 CSV，取并集 ===
    cooldown_codes = set()
    if not args.no_cooldown and args.cooldown > 0:
        hist_dir = BASE_DIR / args.history_dir
        if hist_dir.exists():
            cutoff_idx = trading_days.index(cutoff) if cutoff in trading_days else -1
            start_idx = max(0, cutoff_idx - args.cooldown)
            cool_days = trading_days[start_idx:cutoff_idx]  # 不含当日
            for d in cool_days:
                fp = hist_dir / f"lbc_signal_{d}.csv"
                if fp.exists():
                    try:
                        df = pd.read_csv(fp, dtype={"code": str})
                        cooldown_codes.update(df["code"].astype(str).str.zfill(6).tolist())
                    except Exception:
                        pass
        if cooldown_codes:
            print(f"[冷却] 近 {args.cooldown} 日已出过 {len(cooldown_codes)} 只，本次剔除")

    # === 可选：拉 Tushare 当日快照，补齐 TDX 尾部缺失 ===
    ts_snapshot = {}
    if args.use_tushare:
        print(f"\n[Tushare] 拉取 {cutoff} 当日全市场快照...")
        ts_snapshot = fetch_tushare_daily(cutoff)
        print(f"  拿到 {len(ts_snapshot)} 只 bar")

    # === 逐只算特征（只要当日窗口）===
    print(f"\n[特征] 对 {len(pool)} 只算 15 日因果窗")
    rows = []
    t0 = time.time()
    n_skip_data = 0
    n_skip_window = 0
    n_ts_patched = 0
    for i, code in enumerate(pool):
        if code in cooldown_codes:
            continue
        ohlcv = load_ohlcv(de, code)
        if ohlcv is None:
            n_skip_data += 1; continue
        # Tushare 补尾
        if ts_snapshot:
            ts_bar = ts_snapshot.get(code)
            if ts_bar is not None:
                before_len = len(ohlcv["dates"])
                ohlcv = _merge_tushare_tail(ohlcv, ts_bar)
                if len(ohlcv["dates"]) > before_len:
                    n_ts_patched += 1
        idx = pick_window(ohlcv, cutoff)
        if idx is None:
            n_skip_window += 1; continue

        feat_df = compute_feature_timeseries(
            ohlcv["open"], ohlcv["high"], ohlcv["low"],
            ohlcv["close"], ohlcv["volume"], extended=False)
        F = feat_df.values  # (n_total, F)
        window = F[idx - WIN_LEFT : idx + WIN_RIGHT + 1, :]  # (16, 36)
        if window.shape[0] != T:
            n_skip_window += 1; continue

        x_flat = window.astype(np.float32).flatten()  # (T*F,)
        x_flat = np.where(np.isnan(x_flat), 0.0, x_flat)
        rows.append({
            "code": code,
            "rec_close": float(ohlcv["close"][idx]),
            "x": x_flat,
        })

        if (i+1) % 200 == 0:
            print(f"  {i+1}/{len(pool)}  有效 {len(rows)}  耗时 {time.time()-t0:.1f}s")

    print(f"[特征] 完成 有效 {len(rows)}  跳过数据 {n_skip_data}  跳过窗口 {n_skip_window}  "
          f"Tushare 补尾 {n_ts_patched}  耗时 {time.time()-t0:.1f}s")
    if len(rows) == 0:
        print("  [ERR] 无有效样本"); return

    # === 推理 ===
    X = np.stack([r["x"] for r in rows], axis=0)
    print(f"\n[推理] X shape = {X.shape}")
    p = lgb_model.predict(X)
    print(f"  p mean={p.mean():.4f}  max={p.max():.4f}  median={np.median(p):.4f}")

    # === Top-N ===
    df = pd.DataFrame({"code":  [r["code"] for r in rows],
                       "rec_close": [r["rec_close"] for r in rows],
                       "p": p})
    df["rank"] = df["p"].rank(ascending=False, method="min").astype(int)
    df["pct"] = df["p"].rank(ascending=True, pct=True).round(4)
    df = df.sort_values("p", ascending=False).reset_index(drop=True)

    # 读股票名（如有 stock_list.json）
    try:
        sl_data = json.loads(sl_path.read_text(encoding="utf-8"))["data"]
        df["name"] = df["code"].map(lambda c: sl_data.get(c, {}).get("name", ""))
    except Exception:
        df["name"] = ""

    top = df.head(args.top_n).copy()
    print(f"\n=== Top-{args.top_n} ({cutoff}) ===")
    print(f"{'排名':>4} {'代码':>8} {'名称':<10} {'收盘':>8} {'概率':>8} {'全市场分位':>10}")
    for _, r in top.iterrows():
        name = str(r.get("name","") or "")[:8]
        print(f"{int(r['rank']):>4} {r['code']:>8} {name:<10} "
              f"{r['rec_close']:>8.2f} {r['p']:>8.4f} {r['pct']:>10.4f}")

    # === 保存 ===
    hist_dir = BASE_DIR / args.history_dir
    hist_dir.mkdir(parents=True, exist_ok=True)
    out_csv = hist_dir / f"lbc_signal_{cutoff}.csv"
    top.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n→ {out_csv}")

    # 摘要行方便后期归档对比
    summary_line = (
        f"{cutoff},{len(pool)},{len(rows)},"
        f"{p.mean():.4f},{p.max():.4f},{top['p'].min():.4f}\n"
    )
    sum_fp = hist_dir / "_summary.csv"
    if not sum_fp.exists():
        sum_fp.write_text("cutoff,pool_n,valid_n,p_mean,p_max,topN_p_min\n", encoding="utf-8")
    with open(sum_fp, "a", encoding="utf-8") as f:
        f.write(summary_line)


if __name__ == "__main__":
    main()
