#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T+1 跟踪 - akshare 版（用 stock_zh_a_hist 替代 Tushare daily）
"""
import argparse
import os, sys, time
from pathlib import Path

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
if sys.stdout.encoding != 'utf-8':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass

import numpy as np
import pandas as pd
import akshare as ak
import tushare as ts
from datetime import datetime
from config import load_config
from track_picks_daily import load_picks

BASE_DIR = Path(__file__).parent
TRACK_DIR = BASE_DIR / "output" / "tracking"
TRACK_DIR.mkdir(parents=True, exist_ok=True)


def fetch_ak_daily(code, start, end):
    for retry in range(3):
        try:
            time.sleep(0.5)
            df = ak.stock_zh_a_hist(symbol=code, period='daily',
                                     start_date=start, end_date=end, adjust='qfq')
            if df is None or len(df) == 0: return None
            df = df.rename(columns={"日期":"date","开盘":"open","收盘":"close",
                                     "最高":"high","最低":"low","成交量":"vol",
                                     "涨跌幅":"pct_chg"})
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d")
            return df
        except Exception:
            time.sleep(2)
    return None


def fetch_ts_moneyflow(pro, code, start, end):
    tsc = code + ('.SH' if code.startswith(('60','68')) else '.SZ')
    for retry in range(3):
        try:
            time.sleep(0.3)
            df = pro.moneyflow(ts_code=tsc, start_date=start, end_date=end)
            if df is None: return None
            df["main_net"] = (df.buy_lg_amount + df.buy_elg_amount
                              - df.sell_lg_amount - df.sell_elg_amount)
            return df[["trade_date","main_net","net_mf_amount"]].rename(
                columns={"trade_date":"date","net_mf_amount":"total_net"})
        except Exception:
            time.sleep(2)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--as-of", required=True)
    args = ap.parse_args()

    cfg = load_config()
    ts.set_token(cfg.tushare_token); pro = ts.pro_api()

    print(f"[加载] picks cutoff={args.cutoff}")
    picks = load_picks(args.cutoff)
    print(f"  {len(picks)} 去重")

    print(f"[拉] akshare daily + tushare moneyflow [{args.cutoff}~{args.as_of}]")
    price_rows = []
    mf_rows = []
    for i, r in enumerate(picks.itertuples()):
        c = r.code
        # 价格 (akshare)
        df = fetch_ak_daily(c, args.cutoff, args.as_of)
        if df is not None:
            for _, row in df.iterrows():
                price_rows.append({"code": c, "date": row["date"],
                                    "open": row["open"], "high": row["high"],
                                    "low": row["low"], "close": row["close"],
                                    "vol": row["vol"], "pct_chg": row["pct_chg"]})
        # 资金流 (tushare; 04-27 当日可能暂无)
        mf = fetch_ts_moneyflow(pro, c, args.cutoff, args.as_of)
        if mf is not None:
            for _, row in mf.iterrows():
                mf_rows.append({"code": c, "date": row["date"],
                                 "main_net": float(row["main_net"]),
                                 "total_net": float(row["total_net"])})
        if (i+1) % 20 == 0:
            print(f"  {i+1}/{len(picks)}  价格行 {len(price_rows)}, 资金行 {len(mf_rows)}")

    prices = pd.DataFrame(price_rows)
    mf = pd.DataFrame(mf_rows)
    prices = prices[prices["date"] > args.cutoff].reset_index(drop=True)
    mf = mf[mf["date"] > args.cutoff].reset_index(drop=True)
    print(f"\n[拉取完成] 价格 {len(prices)} 行, 资金 {len(mf)} 行")

    # 计算每只票的指标
    rows = []
    for _, p in picks.iterrows():
        code = p["code"]
        sub_p = prices[prices["code"] == code].sort_values("date")
        if len(sub_p) == 0:
            rows.append({**p.to_dict(), "status": "NO_DATA"})
            continue
        entry_open = sub_p.iloc[0]["open"]
        last_close = sub_p.iloc[-1]["close"]
        max_high = sub_p["high"].max()
        min_low = sub_p["low"].min()
        ret = (last_close - entry_open) / entry_open * 100
        max_g = (max_high - entry_open) / entry_open * 100
        max_dd = (min_low - entry_open) / entry_open * 100
        if max_dd < -5:                    status = "STOP_LOSS"
        elif max_g >= 5:                    status = "STRONG_UP"
        elif max_dd >= -5 and max_g >= 3:   status = "HARD_HIT"
        elif ret > 0:                       status = "SOFT_HIT"
        else:                                status = "FLAT_DOWN"

        sub_m = mf[mf["code"] == code]
        sum_main = float(sub_m["main_net"].sum()) if len(sub_m) > 0 else 0

        daily_returns = ",".join([f"{(r['close']-entry_open)/entry_open*100:+.2f}"
                                    for _, r in sub_p.iterrows()])

        rows.append({
            **p.to_dict(),
            "entry_date": sub_p.iloc[0]["date"],
            "entry_open": round(entry_open, 3),
            "n_days_tracked": len(sub_p),
            "last_close": round(last_close, 3),
            "ret_close_pct": round(ret, 2),
            "max_gain_pct": round(max_g, 2),
            "max_dd_pct": round(max_dd, 2),
            "daily_returns": daily_returns,
            "main_inflow_sum": round(sum_main, 0),
            "status": status,
        })
    df = pd.DataFrame(rows)
    out = TRACK_DIR / f"tracking_{args.cutoff}_asof_{args.as_of}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n→ {out}")

    # 摘要
    print(f"\n=== 状态分布 ===")
    print(df["status"].value_counts().to_string())

    valid = df[df["status"] != "NO_DATA"]
    print(f"\n=== T+1 整体（有效 {len(valid)} 只）===")
    print(f"  T+N 收益均值: {valid.ret_close_pct.mean():+.2f}%")
    print(f"  T+N 收益中位: {valid.ret_close_pct.median():+.2f}%")
    print(f"  最大涨幅 (max_gain): {valid.max_gain_pct.max():+.2f}%")
    print(f"  最大回撤 (max_dd): {valid.max_dd_pct.min():+.2f}%")

    # 四方法对比
    print(f"\n=== 各方法 T+1 表现 ===")
    for m in ["LBC","XG-bull","DB_precursor","CL_precursor","RightSide"]:
        sub = valid[valid["methods"].str.contains(m, na=False)]
        if len(sub) == 0: continue
        n = len(sub)
        hit = (sub["status"].isin(["STRONG_UP","HARD_HIT","SOFT_HIT"])).sum()
        ret = sub.ret_close_pct.mean()
        print(f"  {m}: n={n}, 胜率(收正)={hit/n*100:.0f}%, T+1 均收益 {ret:+.2f}%")

    # 多方法共振股
    multi = valid[valid["n_methods"] >= 2]
    print(f"\n=== 多方法共振 ({len(multi)} 只) ===")
    if len(multi) > 0:
        print(multi[["code","name","methods","ret_close_pct","max_gain_pct","max_dd_pct","status"]].to_string(index=False))

    # Top 5 / Bottom 5
    print(f"\n=== Top 5 涨幅 ===")
    print(valid.nlargest(5, "ret_close_pct")[["code","name","methods","ret_close_pct","status"]].to_string(index=False))
    print(f"\n=== Bottom 5 跌幅 ===")
    print(valid.nsmallest(5, "ret_close_pct")[["code","name","methods","ret_close_pct","status"]].to_string(index=False))

    # 资金流 alpha
    have_mf = valid[valid["main_inflow_sum"].abs() > 0]
    if len(have_mf) >= 4:
        pos = have_mf[have_mf.main_inflow_sum > 0]
        neg = have_mf[have_mf.main_inflow_sum < 0]
        if len(pos) > 0 and len(neg) > 0:
            print(f"\n=== 主力资金 alpha (n={len(have_mf)} 只有资金流) ===")
            print(f"  净流入组 (n={len(pos)}): T+1 均 {pos.ret_close_pct.mean():+.2f}%")
            print(f"  净流出组 (n={len(neg)}): T+1 均 {neg.ret_close_pct.mean():+.2f}%")
            print(f"  Alpha: {pos.ret_close_pct.mean()-neg.ret_close_pct.mean():+.2f}pp")
    else:
        print(f"\n=== 主力资金 ===")
        print(f"  04-27 主力资金数据未刷新（Tushare 延迟），N={len(have_mf)}")


if __name__ == "__main__":
    main()
