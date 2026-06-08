#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第 4 种标签: Chanlun 向上一笔起点

对每只股票跑完整 CChan，提取符合以下条件的日期作为"候选日"：
  条件 A: 离开走势中枢(ZS)的向上一笔 的起点
          - 存在至少一个 ZS
          - 当前 bi 向上
          - bi.start_klu 在 ZS.end_klu 之后 且与 ZS.end 间隔 <= 3 根 bi
          - bi.begin_value > ZS.high （实质突破中枢）

  条件 B: 无走势中枢 但必须是 T1/T1P/T2/T2S 买点
          - 当前 bi 向上
          - bi 的起点被 BSPointList 标为 T1/T1P/T2/T2S

候选日 d = bi.start 对应的交易日。
为避免"已涨很多"，要求 d 距今 ≤ 3 个交易日（刚起步）。

标签前瞻:
  buy = open[d+1]
  close[d+5] / close[d+10] / close[d+20] 都 > buy
  min(low[d+1..d+20]) / buy >= 0.95

输出: output/chanlun_labels_60m.parquet
"""
import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# 加入 chan 到 path
sys.path.insert(0, str(Path(__file__).parent / "chan"))

import data_engine  # noqa
from config import load_config
from data_engine import DataEngine
from fundamentals_cache import filter_universe

# 隔一层再 import chan 相关
from Chan import CChan
from ChanConfig import CChanConfig
from Common.CEnum import KL_TYPE, AUTYPE, BSP_TYPE, DATA_FIELD
from Common.CTime import CTime
from KLine.KLine_Unit import CKLine_Unit

BASE_DIR = Path(__file__).parent

# 标签参数
WIN_FORWARD = 20
DD_LIMIT = -0.05
CHECKPOINTS = [5, 10, 20]
MAX_DAYS_AFTER_START = 3   # 起点距扫描日必须 <=3 天
MAX_BI_GAP_AFTER_ZS = 3    # 离开 ZS 后最多隔 3 个 bi

# 股票池
MV_LOW = 30e8
MV_HIGH = 1000e8
PE_MAX = 60.0
PE_FIELD = "pe_ttm"


def load_ohlcv(de, code):
    try:
        df = de._tdx.daily(symbol=code)
    except Exception:
        return None
    if df is None or len(df) < 300:
        return None
    if "date" in df.columns:
        ds = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").values
    else:
        ds = pd.Series(df.index).apply(lambda x: pd.to_datetime(x).strftime("%Y%m%d")).values
    cmap = {"open":"open","high":"high","low":"low","close":"close",
            "开盘":"open","最高":"high","最低":"low","收盘":"close",
            "volume":"volume","vol":"volume","成交量":"volume"}
    cols = {}
    for c in df.columns:
        if c in cmap:
            cols[cmap[c]] = df[c].astype(float).values
    need = {"open","high","low","close"}
    if not need.issubset(cols.keys()):
        return None
    if "volume" not in cols:
        cols["volume"] = np.ones(len(ds), dtype=float)  # 缠论不需要，填默认
    return {"dates": ds, **cols}


def build_klu_list(oh, date_start, date_end):
    """生成 CKLine_Unit 列表"""
    klu_list = []
    for i, d in enumerate(oh["dates"]):
        if d < date_start or d > date_end:
            continue
        y = int(d[:4]); m = int(d[4:6]); day = int(d[6:8])
        data_dict = {
            DATA_FIELD.FIELD_TIME:  CTime(y, m, day, 0, 0),
            DATA_FIELD.FIELD_OPEN:  float(oh["open"][i]),
            DATA_FIELD.FIELD_HIGH:  float(oh["high"][i]),
            DATA_FIELD.FIELD_LOW:   float(oh["low"][i]),
            DATA_FIELD.FIELD_CLOSE: float(oh["close"][i]),
        }
        klu_list.append(CKLine_Unit(data_dict))
    return klu_list


def extract_bi_start_dates(chan, config_target_types):
    """
    从 CChan 里抽取 "向上一笔起点" 候选日期。
    返回: list of dict { "start_date": "YYYYMMDD", "category": "A_leave_zs" or "B_t1t2",
                         "bsp_types": [...], "bi_idx": int }
    """
    kl_list = chan[0]            # 主级别
    bi_list = kl_list.bi_list
    zs_list = kl_list.zs_list
    bs_point_lst = kl_list.bs_point_lst

    # 1) 所有向上 bi 起点 → 日期
    up_bi_starts = []  # list of (bi_idx, bi, date_str)
    for bi in bi_list:
        if bi.is_down():
            continue
        start_klu = bi.begin_klc.lst[0]  # 起始 K 线
        t = start_klu.time
        dstr = f"{t.year:04d}{t.month:02d}{t.day:02d}"
        up_bi_starts.append((bi.idx, bi, dstr))

    # 2) 标记 A 类: 离开 ZS 的向上一笔
    a_candidates = {}  # bi_idx -> diagnostics
    if len(zs_list) > 0:
        # 取最后一个 ZS
        for zs in zs_list.zs_lst:
            zs_end_bi_idx = zs.end_bi.idx if zs.end_bi is not None else -1
            zs_high = float(zs.high)
            zs_low = float(zs.low)
            for (bi_idx, bi, dstr) in up_bi_starts:
                if bi_idx <= zs_end_bi_idx:
                    continue
                if bi_idx - zs_end_bi_idx > MAX_BI_GAP_AFTER_ZS:
                    continue
                # 实质突破 ZS 上沿
                if float(bi.get_end_val()) <= zs_high:
                    continue
                a_candidates[bi_idx] = {
                    "start_date": dstr,
                    "category": "A_leave_zs",
                    "zs_high": zs_high,
                    "zs_low": zs_low,
                    "bi_idx": bi_idx,
                }

    # 3) 标记 B 类: 无 ZS 但被标为 T1/T2
    b_candidates = {}
    target_set = {BSP_TYPE.T1, BSP_TYPE.T1P, BSP_TYPE.T2, BSP_TYPE.T2S}
    # bs_point_lst 用 bsp_store_flat_dict 访问 (bi_idx -> bsp)
    for bi_idx, bsp in bs_point_lst.bsp_store_flat_dict.items():
        if not bsp.is_buy:
            continue
        types_set = set(bsp.type)
        if not (types_set & target_set):
            continue
        rel_bi = bsp.bi if hasattr(bsp, 'bi') else None
        if rel_bi is None:
            continue
        if rel_bi.is_down():
            continue
        start_klu = rel_bi.begin_klc.lst[0]
        t = start_klu.time
        dstr = f"{t.year:04d}{t.month:02d}{t.day:02d}"
        if rel_bi.idx in a_candidates:
            a_candidates[rel_bi.idx]["bsp_types"] = [bt.value for bt in types_set if bt in target_set]
            continue
        b_candidates[rel_bi.idx] = {
            "start_date": dstr,
            "category": "B_t1t2_no_zs",
            "bsp_types": [bt.value for bt in types_set if bt in target_set],
            "bi_idx": rel_bi.idx,
        }

    # 合并
    all_cands = list(a_candidates.values()) + list(b_candidates.values())
    return all_cands


def evaluate_forward(oh, d_str):
    """从 d+1 开盘买入，20 日 label"""
    dates = oh["dates"]
    idx = np.searchsorted(dates, d_str, side="left")
    if idx >= len(dates) or dates[idx] != d_str:
        return None
    entry_idx = idx + 1
    if entry_idx + WIN_FORWARD >= len(dates):
        return None
    entry_open = float(oh["open"][entry_idx])
    if entry_open <= 0:
        return None
    fut_low = oh["low"][entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]
    fut_close = oh["close"][entry_idx + 1 : entry_idx + 1 + WIN_FORWARD]
    if len(fut_close) < WIN_FORWARD:
        return None
    max_dd = (fut_low.min() - entry_open) / entry_open
    cps = {}
    for nn in CHECKPOINTS:
        v = fut_close[nn - 1] if nn - 1 < len(fut_close) else fut_close[-1]
        cps[nn] = (v - entry_open) / entry_open
    all_above = all(cps[nn] > 0 for nn in CHECKPOINTS)
    dd_ok = max_dd >= DD_LIMIT
    label = int(all_above and dd_ok)
    return {
        "label": label,
        "entry_open": entry_open,
        "max_dd":    round(float(max_dd) * 100, 3),
        "r5_close":  round(float(cps[5]) * 100, 3),
        "r10_close": round(float(cps[10]) * 100, 3),
        "r20_close": round(float(cps[20]) * 100, 3),
    }


def process_code(code, oh, date_start, date_end, chan_config):
    """对单只股票跑 CChan, 抽向上一笔起点, 前瞻评估 label"""
    klu_list = build_klu_list(oh, date_start, date_end)
    if len(klu_list) < 100:
        return []

    # 构造 CChan
    try:
        chan = CChan(code=code, config=chan_config, lv_list=[KL_TYPE.K_DAY])
    except Exception:
        return []

    # 逐个喂 KLU
    try:
        for klu in klu_list:
            chan.trigger_load({KL_TYPE.K_DAY: [klu]})
    except Exception:
        return []

    # 抽候选
    cands = extract_bi_start_dates(chan, chan_config)

    # 前瞻评估
    rows = []
    today_str = datetime.now().strftime("%Y%m%d")
    for c in cands:
        dstr = c["start_date"]
        # 要求样本有至少 20 日前瞻（不是太新）
        ev = evaluate_forward(oh, dstr)
        if ev is None:
            continue
        row = {
            "date": dstr,
            "code": code,
            "category": c["category"],
            "bi_idx": c["bi_idx"],
            "bsp_types": ",".join(c.get("bsp_types", [])),
            **ev,
        }
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=60)
    ap.add_argument("--sample-codes", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    de = DataEngine(tushare_token=cfg.tushare_token, tdx_dir=cfg.tdx_dir)
    import gap_fill_tushare; gap_fill_tushare.patch_engine(de)  # TDX 卡 4/22，用 tushare 补到最新

    sl_path = BASE_DIR / "output" / "stock_list.json"
    all_codes = list(json.loads(sl_path.read_text(encoding="utf-8"))["data"].keys())
    all_codes = [c for c in all_codes
                 if c.startswith(("60","00","30","688")) and not c.startswith("920")]
    if args.sample_codes > 0:
        all_codes = all_codes[:args.sample_codes]
    print(f"[池] 候选股票: {len(all_codes)}")

    today = datetime.now()
    start = today - timedelta(days=args.months * 30)
    end_cutoff = today - timedelta(days=35)
    date_start = start.strftime("%Y%m%d")
    date_end = end_cutoff.strftime("%Y%m%d")
    print(f"[日期] CChan 扫描范围 {date_start} ~ {date_end}")

    # Chan 配置
    chan_config = CChanConfig({
        "bi_strict": True,
        "trigger_step": True,              # 必须开，因为用 trigger_load
        "skip_step": 0,
        "divergence_rate": float("inf"),
        "bsp2_follow_1": False,
        "bsp3_follow_1": False,
        "min_zs_cnt": 1,
        "bs1_peak": False,
        "macd_algo": "peak",
        "bs_type": '1,1p,2,2s',            # 只要 T1/T2（不要 T3）
        "print_warning": False,
        "zs_algo": "normal",
    })

    all_rows = []
    t0 = time.time()
    n_ok = 0; n_err = 0
    for i, code in enumerate(all_codes):
        oh = load_ohlcv(de, code)
        if oh is None:
            n_err += 1; continue
        try:
            rows = process_code(code, oh, date_start, date_end, chan_config)
            all_rows.extend(rows)
            n_ok += 1
        except Exception:
            n_err += 1; continue

        if (i+1) % 100 == 0 or i == len(all_codes) - 1:
            pos = sum(1 for r in all_rows if r["label"] == 1)
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(all_codes)}]  OK={n_ok}  ERR={n_err}  "
                  f"触发 {len(all_rows)}  正样本 {pos} ({pos/max(len(all_rows),1)*100:.1f}%)  "
                  f"耗时 {elapsed:.1f}s", flush=True)

    df = pd.DataFrame(all_rows)
    if len(df) == 0:
        print("未命中任何候选"); return
    # PIT 过滤
    print(f"\n[PIT 过滤] mv∈[30亿,1000亿] + PE<60 ...")
    kept_rows = []
    for d, g in df.groupby("date"):
        codes = g["code"].tolist()
        res = filter_universe(codes, d, mv_low=MV_LOW, mv_high=MV_HIGH,
                              pe_max=PE_MAX, pe_field=PE_FIELD)
        keep_set = set(res["kept"])
        g2 = g[g["code"].isin(keep_set)]
        kept_rows.append(g2)
    df = pd.concat(kept_rows, ignore_index=True)

    pos_rate = df["label"].mean() * 100
    print(f"\n[结果] Chanlun 候选: {len(df)}  正样本: {df.label.sum()} ({pos_rate:.2f}%)")

    out = BASE_DIR / "output" / f"chanlun_labels_{args.months}m.parquet"
    df.to_parquet(out, index=False)
    print(f"→ {out}")

    print(f"\n=== 分类别统计 ===")
    for cat, g in df.groupby("category"):
        pos = g["label"].sum()
        print(f"  {cat}: {len(g)}  正样本 {pos} ({pos/len(g)*100:.1f}%)")

    print(f"\n=== 按年分布 ===")
    df["year"] = df.date.str[:4]
    print(df.groupby("year").agg(n=("label","count"), pos=("label","sum")).to_string())


if __name__ == "__main__":
    main()
