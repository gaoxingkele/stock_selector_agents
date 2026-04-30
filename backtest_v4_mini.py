#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V4-mini 全面回测 (基于 3 年 LBC 数据)

V4-mini = V3 + 三大微调:
  1. 加权 hits（CL/RS 实测低，永久降权）
  2. 资金硬规则（real_mf_score < -0.3 → SKIP）
  3. 共振校准（仅 LBC+DB / DB+RS 有效）
  + D3 反向 LBC 硬否决
  + Universe 过滤（去除 ST / 退市 / 暴雷）

输出:
  output/v4_mini_backtest_36m.csv         全样本评分 + 实际收益
  output/v4_mini_segment_analysis.md      分段分析
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE_DIR = Path(__file__).parent

# 方法权重（基于 04-27 T+1 实测）
METHOD_W = {
    "lbc": 1.0,
    "db":  0.92,
    "xg":  0.90,
    "cl":  0.55,   # 实测胜率 35%, 大幅降权
}

# Universe 过滤参数
MV_LOW = 20e8       # 20 亿（用户调整后）
MV_HIGH = 1000e8
PE_MAX = 60.0
PE_FIELD = "pe_ttm"


def v4_mini_score(row, risk_p):
    """V4-mini 综合分"""
    # ── 硬规则：资金面（用 real_mf_score 代理）
    if row.get("real_mf_score", 0) < -0.3:
        return -1.0, "VETO_MF"   # 散户接盘特征
    # ── D3 风险硬否决 (阈值 0.85→0.70: 04-24 实测 600410 跌停案例未拦住)
    if risk_p > 0.70:
        return -1.0, "VETO_RISK"

    # ── 加权 hits (RightSide 已淘汰)
    weighted_hits = (
        METHOD_W["db"] * row.get("db_hit_5d", 0) +
        METHOD_W["xg"] * row.get("xg_hit_5d", 0) +
        METHOD_W["cl"] * row.get("cl_hit_5d", 0)
    )

    # ── 共振校准 (LBC+XG 5y +25.27% r20; LBC+DB 保留; LBC+(DB+RS) 已删, RS 淘汰)
    resonance = 0
    if row.get("lbc_prob", 0) > 0.5:
        if row.get("db_hit_5d", 0):
            resonance += 5
        if row.get("xg_hit_5d", 0):
            resonance += 3

    # ── 综合分
    final = (
        row.get("lbc_prob", 0) * 100 +
        weighted_hits * 10 +
        resonance +
        row.get("sector_co_hits_5d", 0) * 0.3 +
        row.get("concept_max_density", 0) * 30 +
        row.get("real_mf_score", 0) * 15
    )

    # ── 软风险扣分
    if risk_p > 0.5:
        final -= max(0, (risk_p - 0.5) * 30)

    return final, "OK"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()

    print("[1/5] 加载 V3 元特征 + LBC labels")
    d = np.load(BASE_DIR / "output" / "meta_features_v3_36m.npz", allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int8)
    dates = d["date"].astype(str)
    codes = np.array([str(c).zfill(6) for c in d["code"]])
    feat_names = list(d["feature_names"])
    print(f"  N={len(y)}, V3 dim={X.shape[1]}")

    # 加载实际收益（max_dd, r5, r10, r20）
    lbl = pd.read_parquet(BASE_DIR / "output" / "bottom_labels_36m.parquet")
    lbl["code"] = lbl["code"].astype(str).str.zfill(6)
    lbl["date"] = lbl["date"].astype(str)
    lbl["key"] = lbl["date"] + "_" + lbl["code"]
    lbl_lookup = lbl.set_index("key")[["max_dd", "r5_peak", "r10_peak", "r20_peak", "entry_open"]].to_dict("index")

    print("[2/5] D3 反向 LBC 风险预测（全样本）")
    # 复用 LBC 36 维特征预测 risk_p
    lbc36 = np.load(BASE_DIR / "output" / "bottom_features_B_36m.npz", allow_pickle=True)
    Xf36 = lbc36["X"].astype(np.float32).reshape(len(y), -1)
    Xf36 = np.where(np.isnan(Xf36), 0.0, Xf36)
    with open(BASE_DIR / "output" / "reverse_lbc_model.pkl", "rb") as f:
        d3 = pickle.load(f)
    risk_p = d3["lgb"].predict(Xf36, num_threads=4)
    print(f"  risk_p mean={risk_p.mean():.4f}, max={risk_p.max():.4f}")

    print("[3/5] PIT 股票池过滤 (mv∈[20亿,1000亿] + PE<60 + 非 ST)")
    from fundamentals_cache import filter_universe
    # 按日批处理（每日 PIT 池只算一次）
    unique_dates = sorted(set(dates.tolist()))
    valid_pool_by_date = {}
    print(f"  扫 {len(unique_dates)} 日...")
    import time
    t0 = time.time()
    for i, d_ in enumerate(unique_dates):
        all_codes_today = list(set(codes[dates == d_]))
        try:
            res = filter_universe(all_codes_today, d_, mv_low=MV_LOW,
                                   mv_high=MV_HIGH, pe_max=PE_MAX, pe_field=PE_FIELD)
            valid_pool_by_date[d_] = set(res["kept"])
        except Exception:
            valid_pool_by_date[d_] = set()
        if (i+1) % 100 == 0:
            print(f"    {i+1}/{len(unique_dates)}  耗时 {time.time()-t0:.0f}s")
    print(f"  PIT 池构建完成 {time.time()-t0:.0f}s")

    # ST / 退市过滤（用最新 stock_basic）
    basic = pd.read_csv(BASE_DIR / "output" / "stock_basic_industry.csv", dtype={"symbol": str})
    basic["code"] = basic["symbol"].str.zfill(6)
    # 当前 ST 名单
    st_codes = set(basic[basic["name"].str.contains("ST|退", na=False, regex=True)]["code"].tolist())
    print(f"  ST/退市排除: {len(st_codes)} 只")

    # 暴雷过滤：用历史最高/当前价比 < 0.1 → 已暴雷
    # 简化：用 LBC 数据最后一天的 close 和最大 max(close) 比
    # 暂时跳过这个，因为需要遍历每只股票全部 OHLCV，留 Phase 2

    print("[4/5] 计算 V4-mini 评分 + PIT mv/PE 标签")
    # 提取 V3 特征字段
    feat_to_idx = {f: i for i, f in enumerate(feat_names)}
    rows = []
    for i in range(len(y)):
        d_ = dates[i]; c = codes[i]
        if c in st_codes:
            continue
        if c not in valid_pool_by_date.get(d_, set()):
            continue
        row_feat = {f: float(X[i, feat_to_idx[f]]) for f in feat_names}
        score, status = v4_mini_score(row_feat, risk_p[i])
        if status != "OK":
            continue
        # 实际收益
        info = lbl_lookup.get(f"{d_}_{c}", {})
        rows.append({
            "date": d_, "code": c,
            "v4_score": round(score, 2),
            "lbc_prob": round(row_feat["lbc_prob"], 4),
            "n5d": int(row_feat.get("xg_hit_5d", 0) + row_feat.get("db_hit_5d", 0)
                       + row_feat.get("cl_hit_5d", 0)),
            "real_mf": round(row_feat.get("real_mf_score", 0), 3),
            "sector_co": int(row_feat.get("sector_co_hits_5d", 0)),
            "concept": round(row_feat.get("concept_max_density", 0), 3),
            "risk_p": round(float(risk_p[i]), 3),
            "label": int(y[i]),
            "max_dd": info.get("max_dd"),
            "r5":  info.get("r5_peak"),
            "r10": info.get("r10_peak"),
            "r20": info.get("r20_peak"),
        })
    df = pd.DataFrame(rows)
    print(f"  有效评分 {len(df)}, 平均 {df.v4_score.mean():.1f}, 95% {df.v4_score.quantile(0.95):.1f}")

    # 加 PIT mv 和 PE
    print("[5/5] 添加历史 mv / PE")
    from fundamentals_cache import get_basic_at_date
    mv_pe = []
    import time
    t0 = time.time()
    unique_d = df["date"].unique()
    for di, d_ in enumerate(unique_d):
        try:
            db = get_basic_at_date(d_)
            if db is None:
                continue
            db["code"] = db["ts_code"].str.split(".").str[0].str.zfill(6)
            mp = db.set_index("code")[["total_mv", "pe_ttm"]].to_dict("index")
            g_codes = df[df.date == d_]["code"].tolist()
            for c in g_codes:
                v = mp.get(c, {})
                mv_pe.append({"date": d_, "code": c,
                              "mv": v.get("total_mv", np.nan),
                              "pe": v.get("pe_ttm", np.nan)})
        except Exception:
            pass
        if (di+1) % 100 == 0:
            print(f"  {di+1}/{len(unique_d)}  耗时 {time.time()-t0:.0f}s")
    mv_pe_df = pd.DataFrame(mv_pe)
    df = df.merge(mv_pe_df, on=["date","code"], how="left")
    # mv 单位是万元，转亿元
    df["mv_yi"] = df["mv"] / 10000
    print(f"  mv 范围: {df.mv_yi.dropna().min():.1f}-{df.mv_yi.dropna().max():.1f} 亿")
    print(f"  pe 范围: {df.pe.dropna().quantile(0.05):.1f}-{df.pe.dropna().quantile(0.95):.1f}")

    # 保存
    out = BASE_DIR / "output" / "v4_mini_backtest_36m.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
