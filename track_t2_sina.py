#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T+2 实时跟踪 (用 Sina 实时行情, 在 Tushare daily 未发布时使用)

读取 cutoff=20260424 的 93 只票, 用 Sina 接口拉今日 (20260428) 实时收盘,
和 T+1 (20260427) 做对比, 输出状态变迁分析。
"""
import os
import sys
from pathlib import Path
import time

import pandas as pd
import requests

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

for k in ["HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy","ALL_PROXY","all_proxy"]:
    os.environ.pop(k, None)

BASE = Path(__file__).parent
TRACK_CSV = BASE / "output" / "tracking" / "tracking_20260424_asof_20260428.csv"

HEADERS = {"Referer": "https://finance.sina.com.cn/"}


def code_to_sina(code):
    if code.startswith(("60","68","51","58","11","13")): return "sh" + code
    return "sz" + code


def fetch_sina_batch(codes, batch=50):
    out = {}
    for i in range(0, len(codes), batch):
        chunk = codes[i:i+batch]
        sina_list = ",".join(code_to_sina(c) for c in chunk)
        try:
            r = requests.get(f"https://hq.sinajs.cn/list={sina_list}",
                              headers=HEADERS, timeout=15)
            for line in r.text.strip().split(";"):
                line = line.strip()
                if not line or "=" not in line: continue
                key, val = line.split("=", 1)
                code = key.split("_")[-1].strip()[2:]  # remove sh/sz
                fields = val.strip('"').split(",")
                if len(fields) < 33: continue
                # name, open, prev_close, current, high, low, ...
                out[code] = {
                    "name": fields[0],
                    "open":  float(fields[1]) if fields[1] else 0,
                    "prev_close": float(fields[2]) if fields[2] else 0,
                    "close": float(fields[3]) if fields[3] else 0,
                    "high":  float(fields[4]) if fields[4] else 0,
                    "low":   float(fields[5]) if fields[5] else 0,
                    "vol":   float(fields[8]) if fields[8] else 0,
                    "amount":float(fields[9]) if fields[9] else 0,
                }
        except Exception as e:
            print(f"  batch {i} fail: {e}")
        time.sleep(0.3)
    return out


def main():
    df = pd.read_csv(TRACK_CSV, dtype={"code": str})
    df["code"] = df["code"].str.zfill(6)
    print(f"[加载] T+1 跟踪 {len(df)} 只")

    # T+1 状态映射
    t1_status = df.set_index("code")["status"].to_dict()
    t1_ret = df.set_index("code")["ret_close_pct"].to_dict()
    t1_main = df.set_index("code")["main_inflow_sum"].to_dict()
    entry_open = df.set_index("code")["entry_open"].to_dict()

    print(f"[Sina] 拉 {len(df)} 只今日 (20260428) 实时...")
    quotes = fetch_sina_batch(df["code"].tolist(), batch=40)
    print(f"  成功获取 {len(quotes)} 只")

    rows = []
    for _, r in df.iterrows():
        code = r["code"]
        eo = float(entry_open.get(code, 0))
        q = quotes.get(code)
        if q is None or q["close"] == 0:
            rows.append({**r.to_dict(), "t2_close": None, "t2_ret_close": None,
                          "t2_intraday_high": None, "t2_dd_low": None,
                          "t2_status": "NO_DATA"})
            continue

        t2_close = q["close"]
        t2_high = q["high"]
        t2_low = q["low"]
        t2_ret = (t2_close - eo) / eo * 100 if eo > 0 else 0
        t2_max_gain = (t2_high - eo) / eo * 100 if eo > 0 else 0
        t2_dd = (t2_low - eo) / eo * 100 if eo > 0 else 0

        # 状态判定 (用 entry_open 的 T+1 + T+2 累计)
        t1_max_gain = float(r.get("max_gain_pct") or 0)
        t1_max_dd = float(r.get("max_dd_pct") or 0)
        cum_max_gain = max(t1_max_gain, t2_max_gain)
        cum_max_dd = min(t1_max_dd, t2_dd)

        if cum_max_dd <= -5.0:
            status = "STOP_LOSS"
        elif cum_max_gain >= 5.0:
            status = "STRONG_UP"
        elif cum_max_gain >= 3.0:
            status = "HARD_HIT"
        elif t2_ret > 0:
            status = "SOFT_HIT"
        else:
            status = "FLAT_DOWN"

        rows.append({**r.to_dict(),
                      "t2_close": t2_close,
                      "t2_ret_close": round(t2_ret, 2),  # 累计 T+2 vs entry_open
                      "t2_max_gain": round(cum_max_gain, 2),
                      "t2_dd_low": round(cum_max_dd, 2),
                      "t2_intraday_change": round((t2_close - q["prev_close"])/q["prev_close"]*100, 2),
                      "t2_status": status})

    out_df = pd.DataFrame(rows)
    out_csv = BASE / "output" / "tracking" / "tracking_20260424_t2_sina.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n→ {out_csv}")

    # === 状态分布对比 ===
    print(f"\n=== T+1 → T+2 状态分布 ===")
    print(f"  T+1: {dict(out_df.status.value_counts())}")
    print(f"  T+2: {dict(out_df.t2_status.value_counts())}")

    print(f"\n=== T+2 累计收益 ===")
    valid = out_df[out_df.t2_status != "NO_DATA"]
    print(f"  ret_close_pct (T+2 vs entry_open): mean={valid.t2_ret_close.mean():+.2f}% "
          f"med={valid.t2_ret_close.median():+.2f}%")
    print(f"  max_gain (累计): mean={valid.t2_max_gain.mean():+.2f}%")
    print(f"  dd_low (累计): mean={valid.t2_dd_low.mean():+.2f}%")
    print(f"  当日涨跌 (今日 vs 昨收): mean={valid.t2_intraday_change.mean():+.2f}%")

    # === 状态变迁 ===
    print(f"\n=== 状态变迁 ===")
    trans = pd.crosstab(out_df.status, out_df.t2_status)
    print(trans.to_string())

    # === 四方法 T+2 表现 ===
    print(f"\n=== 五方法 T+2 累计 ===")
    out_df["primary_method"] = out_df["methods"].str.split(",").str[0].str.strip()
    valid = out_df[out_df.t2_status != "NO_DATA"].copy()
    grp = valid.groupby("primary_method").agg(
        n=("code", "count"),
        win=("t2_ret_close", lambda x: (x > 0).mean() * 100),
        ret=("t2_ret_close", "mean"),
        gain=("t2_max_gain", "mean"),
        dd=("t2_dd_low", "mean"),
    ).reset_index()
    print(grp.to_string(index=False))


if __name__ == "__main__":
    main()
