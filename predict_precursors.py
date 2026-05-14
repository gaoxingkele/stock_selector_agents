#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"前驱形态"预测器 — 找出走势最接近形成 双底 / Chanlun 向上笔 的票

双底 Precursor:
  - 过去 [d-30, d-11] 已有"老低 L_old"（插针 + 放量）
  - [d-5, d] 内出现新低 L_new，且 L_new > L_old
  - 尚缺: 底分型 + 两连阳反包（这是未来 1-3 日要形成的）
  - 评分: completeness_score ∈ [0, 1]

Chanlun Precursor:
  - 跑 CChan，最后一笔 bi 是向下的（仍在回调）
  - close 接近该 down-bi 的最低点
  - proximity = 1 - (close - bi_low) / (bi_high - bi_low)
  - proximity 越高越可能即将向上反转

输出:
  output/lbc_history/precursor_dblbtm_<cutoff>.csv
  output/lbc_history/precursor_chanlun_<cutoff>.csv
"""
import argparse
import os, sys, io
import time
from pathlib import Path

for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except Exception:
    pass

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "chan"))

import data_engine  # noqa
from config import load_config
from data_engine import DataEngine
from fundamentals_cache import filter_universe

from Chan import CChan
from ChanConfig import CChanConfig
from Common.CEnum import KL_TYPE, DATA_FIELD
from Common.CTime import CTime
from KLine.KLine_Unit import CKLine_Unit

BASE_DIR = Path(__file__).parent
MV_LOW = 30e8; MV_HIGH = 1000e8; PE_MAX = 60.0; PE_FIELD = "pe_ttm"


def fetch_tushare_snapshot(cutoff: str):
    import tushare as ts
    cfg = load_config()
    ts.set_token(cfg.tushare_token); pro = ts.pro_api()
    df = pro.daily(trade_date=cutoff)
    if df is None or len(df) == 0:
        return {}
    out = {}
    for _, r in df.iterrows():
        c6 = str(r["ts_code"]).split(".")[0]
        out[c6] = {"date": r["trade_date"],
                   "open": float(r["open"]), "high": float(r["high"]),
                   "low":  float(r["low"]),  "close": float(r["close"]),
                   "volume": float(r["vol"])}
    return out


def merge_tushare_tail(oh, bar):
    if bar is None: return oh
    if len(oh["dates"]) > 0 and oh["dates"][-1] >= bar["date"]:
        return oh
    return {
        "dates":  np.append(oh["dates"], bar["date"]),
        "open":   np.append(oh["open"],  bar["open"]),
        "high":   np.append(oh["high"],  bar["high"]),
        "low":    np.append(oh["low"],   bar["low"]),
        "close":  np.append(oh["close"], bar["close"]),
        "volume": np.append(oh["volume"], bar["volume"]),
    }


def load_ohlcv(de, code):
    try:
        df = de._tdx.daily(symbol=code)
    except Exception:
        return None
    if df is None or len(df) < 200: return None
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
    if not {"open","high","low","close"}.issubset(cols.keys()):
        return None
    if "volume" not in cols:
        cols["volume"] = np.ones(len(dates), dtype=float)
    return {"dates": dates, **cols}


# ────────────────────────────────────────────────────────────
#  双底前驱
# ────────────────────────────────────────────────────────────

def detect_dblbtm_precursor(oh, d_idx):
    """
    放宽后的双底前驱: 只查"老低存在 + 当前附近有新低 + 新低>老低"
    返回 dict 或 None
    """
    n = len(oh["close"])
    if d_idx < 30 or d_idx + 1 > n: return None
    o = oh["open"]; h = oh["high"]; lo = oh["low"]
    c = oh["close"]; v = oh["volume"]

    # 近 5 日最低位置
    recent_lows = lo[d_idx - 5 : d_idx + 1]
    L_new = float(recent_lows.min())
    L_new_idx_rel = int(np.argmin(recent_lows))  # 0~5
    L_new_idx = d_idx - 5 + L_new_idx_rel

    # 老低在 [d-30, d-11] 的最低
    far_lows = lo[d_idx - 30 : d_idx - 11 + 1]
    if len(far_lows) == 0: return None
    L_old_rel = int(np.argmin(far_lows))
    L_old_idx = d_idx - 30 + L_old_rel
    L_old = float(lo[L_old_idx])

    if L_new <= L_old: return None  # 次低没抬高
    if L_old_idx >= L_new_idx - 5: return None  # 时间必须分离

    # 老低插针 + 放量
    shadow = (o[L_old_idx] - lo[L_old_idx]) / max(o[L_old_idx], 1e-9)
    if shadow < 0.015:  # 放宽到 1.5%
        return None
    vol_start = max(0, L_old_idx - 20)
    vol_ma = float(np.mean(v[vol_start:L_old_idx])) if L_old_idx > vol_start else 1
    vol_ratio = v[L_old_idx] / max(vol_ma, 1e-9)
    if vol_ratio < 1.3:  # 放宽到 1.3×
        return None

    # completeness score
    score = 0
    missing = []
    # + 老低特征强度
    score += min(shadow / 0.03, 1.0) * 0.25
    score += min((vol_ratio - 1.3) / 1.0, 1.0) * 0.25
    # + 新低抬高幅度
    uplift = (L_new - L_old) / L_old
    score += min(uplift / 0.05, 1.0) * 0.20  # 5% 抬高给满分

    # 检查底分型雏形（最近 3 根 K 线）
    has_fractal = False
    if d_idx >= 2:
        if lo[d_idx-2] < lo[d_idx-1] and lo[d_idx-2] <= lo[d_idx]:
            has_fractal = True
            score += 0.15
        else:
            missing.append("底分型")
    # 检查两连阳反包
    has_two_bull = False
    if d_idx >= 1 and d_idx < n:
        if c[d_idx-1] > o[d_idx-1] and c[d_idx] > o[d_idx]:
            if c[d_idx] > h[d_idx-2] if d_idx>=2 else False:
                has_two_bull = True
                score += 0.15
            else:
                missing.append("反包")
        else:
            missing.append("两连阳")

    # 当前价格距新低的距离
    dist_to_low = (c[d_idx] - L_new) / max(L_new, 1e-9) * 100

    return {
        "score": round(score, 3),
        "L_old_idx": d_idx - L_old_idx,  # 老低离 d 多少天
        "L_new_idx": d_idx - L_new_idx,
        "L_old_low": round(L_old, 3),
        "L_new_low": round(L_new, 3),
        "uplift_pct": round(uplift * 100, 2),
        "shadow_pct": round(shadow * 100, 2),
        "vol_ratio": round(vol_ratio, 2),
        "has_fractal": has_fractal,
        "has_two_bull": has_two_bull,
        "missing": ",".join(missing) if missing else "",
        "dist_to_new_low_pct": round(dist_to_low, 2),
        "close": round(float(c[d_idx]), 3),
    }


# ────────────────────────────────────────────────────────────
#  Chanlun 前驱
# ────────────────────────────────────────────────────────────

def detect_chanlun_precursor(oh, cutoff):
    """
    跑 CChan，当前最后一笔若向下，close 距 bi_low 近 → 可能即将转向上一笔
    返回 dict 或 None
    """
    dates = oh["dates"]
    idx = np.searchsorted(dates, cutoff, side="left")
    if idx >= len(dates) or dates[idx] != cutoff:
        return None
    start_idx = max(0, idx - 500)
    klu_list = []
    for i in range(start_idx, idx + 1):
        d = dates[i]
        y, m, day = int(d[:4]), int(d[4:6]), int(d[6:8])
        klu_list.append(CKLine_Unit({
            DATA_FIELD.FIELD_TIME: CTime(y, m, day, 0, 0),
            DATA_FIELD.FIELD_OPEN: float(oh["open"][i]),
            DATA_FIELD.FIELD_HIGH: float(oh["high"][i]),
            DATA_FIELD.FIELD_LOW:  float(oh["low"][i]),
            DATA_FIELD.FIELD_CLOSE: float(oh["close"][i]),
        }))
    if len(klu_list) < 100:
        return None

    config = CChanConfig({
        "bi_strict": True, "trigger_step": True,
        "divergence_rate": float("inf"), "min_zs_cnt": 1,
        "bs_type": "1,1p,2,2s", "macd_algo": "peak",
        "zs_algo": "normal", "print_warning": False,
    })
    try:
        chan = CChan(code="x", config=config, lv_list=[KL_TYPE.K_DAY])
        for klu in klu_list:
            chan.trigger_load({KL_TYPE.K_DAY: [klu]})
    except Exception:
        return None

    kl = chan[0]
    if len(kl.bi_list) == 0:
        return None
    last_bi = list(kl.bi_list)[-1]
    if not last_bi.is_down():
        return None  # 最后一笔向上 → 不是"即将反转"

    bi_high = float(last_bi.get_begin_val())
    bi_low = float(last_bi.get_end_val())
    close = float(oh["close"][idx])

    # proximity: 越接近 bi_low 越高
    rng = bi_high - bi_low
    if rng <= 0: return None
    proximity = 1.0 - (close - bi_low) / rng  # 1 = 等于 bi_low, 0 = 等于 bi_high
    proximity = max(0, min(1, proximity))

    # 距 bi_low 的价距百分比
    dist_to_low = (close - bi_low) / bi_low * 100 if bi_low > 0 else 0

    # bi 已持续多少 K 线
    begin_klu = last_bi.begin_klc.lst[0]
    end_klu = last_bi.end_klc.lst[-1]
    t1, t2 = begin_klu.time, end_klu.time
    begin_str = f"{t1.year:04d}{t1.month:02d}{t1.day:02d}"
    end_str = f"{t2.year:04d}{t2.month:02d}{t2.day:02d}"
    begin_idx = np.searchsorted(dates, begin_str, side="left")
    end_idx = np.searchsorted(dates, end_str, side="left")
    bi_len = end_idx - begin_idx

    # 是否已触底（当日最低 == bi_low，或低 1%内）
    is_at_low = oh["low"][idx] <= bi_low * 1.01

    # 当前价对比 bi_low 的绝对距离百分比
    return {
        "proximity": round(proximity, 3),
        "dist_to_bi_low_pct": round(dist_to_low, 2),
        "bi_high": round(bi_high, 3),
        "bi_low": round(bi_low, 3),
        "bi_len_days": int(bi_len),
        "is_at_low": bool(is_at_low),
        "close": round(close, 3),
        "bi_start_date": begin_str,
        "bi_end_date": end_str,
    }


# ────────────────────────────────────────────────────────────
#  主
# ────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--out-dir", default="output/lbc_history")
    args = ap.parse_args()

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)

    import json
    sl_path = BASE_DIR / "output" / "stock_list.json"
    sl_data = json.loads(sl_path.read_text(encoding="utf-8"))["data"]
    all_codes = list(sl_data.keys())
    all_codes = [c for c in all_codes
                 if c.startswith(("60","00","30","688")) and not c.startswith("920")]
    all_codes = [c for c in all_codes
                 if not any(flag in str(sl_data.get(c,{}).get("name",""))
                            for flag in ["ST","*ST","退"])]

    res = filter_universe(all_codes, args.cutoff,
                          mv_low=MV_LOW, mv_high=MV_HIGH,
                          pe_max=PE_MAX, pe_field=PE_FIELD)
    pool = res["kept"]
    print(f"[Step 0] {len(pool)} 只")

    print(f"[Tushare] 拉取 {args.cutoff} 快照")
    ts_snap = fetch_tushare_snapshot(args.cutoff)

    print(f"\n[扫描]")
    db_rows, cl_rows = [], []
    t0 = time.time()
    n_done = 0
    for i, code in enumerate(pool):
        oh = load_ohlcv(de, code)
        if oh is None: continue
        bar = ts_snap.get(code)
        if bar is not None:
            oh = merge_tushare_tail(oh, bar)
        idx = np.searchsorted(oh["dates"], args.cutoff, side="left")
        if idx >= len(oh["dates"]) or oh["dates"][idx] != args.cutoff:
            continue

        # 双底前驱
        try:
            db = detect_dblbtm_precursor(oh, idx)
            if db is not None:
                db["code"] = code
                db_rows.append(db)
        except Exception:
            pass

        # Chanlun 前驱
        try:
            cl = detect_chanlun_precursor(oh, args.cutoff)
            if cl is not None:
                cl["code"] = code
                cl_rows.append(cl)
        except Exception:
            pass

        n_done += 1
        if n_done % 200 == 0:
            print(f"  {n_done}/{len(pool)}  DB={len(db_rows)} CL={len(cl_rows)}  "
                  f"耗时 {time.time()-t0:.1f}s")

    # 输出
    out_dir = BASE_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== 双底前驱 ({len(db_rows)}) Top {args.top_n} ===")
    if db_rows:
        df = pd.DataFrame(db_rows).sort_values("score", ascending=False).head(args.top_n)
        df["name"] = df["code"].map(lambda c: sl_data.get(c, {}).get("name", ""))
        out = out_dir / f"precursor_dblbtm_{args.cutoff}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(df[["code","name","close","score","uplift_pct","shadow_pct",
                  "vol_ratio","has_fractal","has_two_bull","missing",
                  "dist_to_new_low_pct"]].to_string(index=False))
        print(f"\n→ {out}")

    print(f"\n\n=== Chanlun 前驱 ({len(cl_rows)}) Top {args.top_n} ===")
    if cl_rows:
        df = pd.DataFrame(cl_rows).sort_values("proximity", ascending=False).head(args.top_n)
        df["name"] = df["code"].map(lambda c: sl_data.get(c, {}).get("name", ""))
        out = out_dir / f"precursor_chanlun_{args.cutoff}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(df[["code","name","close","proximity","dist_to_bi_low_pct",
                  "bi_low","bi_len_days","is_at_low","bi_start_date"]].to_string(index=False))
        print(f"\n→ {out}")


if __name__ == "__main__":
    main()
