#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A/B 实验：元学习器训练目标 binary 分类 vs lambdarank 排序 (ListFold 思路)

动机：V3_60m 当前用 objective='binary' 训练，却按 Top20/日排序评估——目标与
评估口径错配。ListFold(Quant Finance'22) 证明同网络下排序损失优于逐点回归。
LightGBM 原生支持 lambdarank(按 query/日分组优化 NDCG)，几乎零成本对齐口径。

公平性：两臂同特征(v3_features 14维)/同切分(train≤2024-06,val≤2025-06)/同数据
(meta_features_v3_60m.npz，已补到2026-04-30)/同树参数，唯一区别是 objective。
A 臂严格复现 train_meta_60m.py::train_lgb。

口径：复用 oos_validate 的 Top20/日 pooled 命中 + lift + edge_vs_LBC。
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
TRAIN_END = "20240630"
VAL_END   = "20250630"

V3_FEATS = ["lbc_prob","xg_hit_0d","db_hit_0d","cl_hit_0d","rs_hit_0d","n_hits_0d",
            "xg_hit_5d","db_hit_5d","cl_hit_5d","rs_hit_5d","n_hits_5d",
            "sector_co_hits_5d","concept_max_density","real_mf_score"]


def _groups_sorted(dates_sub):
    """按 date 排序返回 (排序下标, 每组大小) —— lambdarank 要求按 query 连续。"""
    order = np.argsort(dates_sub, kind="stable")
    ds = dates_sub[order]
    _, counts = np.unique(ds, return_counts=True)
    return order, counts


def train_binary(Xtr, ytr, Xva, yva, feats):
    pw = (ytr == 0).sum() / max(ytr.sum(), 1)
    dtr = lgb.Dataset(Xtr, label=ytr, feature_name=feats)
    dva = lgb.Dataset(Xva, label=yva, feature_name=feats, reference=dtr)
    params = {"objective":"binary","metric":"average_precision",
              "learning_rate":0.05,"num_leaves":7,"max_depth":4,
              "min_child_samples":50,"feature_fraction":0.9,
              "bagging_fraction":0.8,"bagging_freq":3,
              "scale_pos_weight":pw,"verbose":-1}
    return lgb.train(params, dtr, num_boost_round=400,
                     valid_sets=[dva], valid_names=["val"],
                     callbacks=[lgb.early_stopping(40, verbose=False)])


def train_lambdarank(Xtr, ytr, dtr_dates, Xva, yva, dva_dates, feats):
    otr, gtr = _groups_sorted(dtr_dates)
    ova, gva = _groups_sorted(dva_dates)
    dtr = lgb.Dataset(Xtr[otr], label=ytr[otr], group=gtr, feature_name=feats)
    dva = lgb.Dataset(Xva[ova], label=yva[ova], group=gva, feature_name=feats, reference=dtr)
    params = {"objective":"lambdarank","metric":"ndcg","ndcg_eval_at":[20],
              "learning_rate":0.05,"num_leaves":7,"max_depth":4,
              "min_child_samples":50,"feature_fraction":0.9,
              "bagging_fraction":0.8,"bagging_freq":3,
              "label_gain":[0,1],"verbose":-1}
    return lgb.train(params, dtr, num_boost_round=400,
                     valid_sets=[dva], valid_names=["val"],
                     callbacks=[lgb.early_stopping(40, verbose=False)])


def top20_stats(df, score_col):
    """pooled Top20/日：命中率 + 平均 r20。"""
    d = df.dropna(subset=[score_col]).sort_values(["date", score_col], ascending=[True, False])
    d = d.assign(rk=d.groupby("date").cumcount()+1)
    top = d[d.rk <= 20]
    return top["label"].mean()*100, top["r20"].mean()


def period_row(df, label):
    base = df["label"].mean()*100
    a_hit, a_r20 = top20_stats(df, "p_A")
    b_hit, b_r20 = top20_stats(df, "p_B")
    l_hit, _     = top20_stats(df, "lbc_prob")
    return {"period":label, "days":df.date.nunique(), "base%":round(base,3),
            "A_bin%":round(a_hit,2), "B_rank%":round(b_hit,2), "Δhit":round(b_hit-a_hit,2),
            "A_lift":round(a_hit/base,1) if base>0 else np.nan,
            "B_lift":round(b_hit/base,1) if base>0 else np.nan,
            "LBC%":round(l_hit,2),
            "A_edge":round(a_hit-l_hit,2), "B_edge":round(b_hit-l_hit,2),
            "A_r20":round(a_r20,2), "B_r20":round(b_r20,2)}


def main():
    print("[1/4] 加载 meta_features_v3_60m + 回测基表")
    d = np.load(BASE/"output"/"meta_features_v3_60m.npz", allow_pickle=True)
    feat_all = list(d["feature_names"])
    idx = [feat_all.index(f) for f in V3_FEATS]
    X = d["X"].astype(np.float32)[:, idx]
    y = d["y"].astype(np.int32)
    dates = d["date"].astype(str)
    codes = np.array([str(c).zfill(6) for c in d["code"]])
    _du = np.unique(dates)
    print(f"  X={X.shape}, pos={int(y.sum())}, {_du[0]}..{_du[-1]}")

    itr = np.where(dates <= TRAIN_END)[0]
    iva = np.where((dates > TRAIN_END) & (dates <= VAL_END)) [0]
    print(f"  train {len(itr)}(+{int(y[itr].sum())})  val {len(iva)}(+{int(y[iva].sum())})")

    print("[2/4] 训练 A=binary（复现现状）")
    mA = train_binary(X[itr], y[itr], X[iva], y[iva], V3_FEATS)
    print("[3/4] 训练 B=lambdarank（按日分组）")
    mB = train_lambdarank(X[itr], y[itr], dates[itr], X[iva], y[iva], dates[iva], V3_FEATS)

    print("[4/4] 全样本打分 + 合并 r20 + 分期 Top20 对比")
    pred = pd.DataFrame({"code":codes, "date":dates, "label":y,
                         "lbc_prob":X[:, V3_FEATS.index("lbc_prob")],
                         "p_A":mA.predict(X), "p_B":mB.predict(X)})
    bt = pd.read_csv(BASE/"output"/"v4_mini_backtest_60m.csv", dtype={"code":str})
    bt["code"]=bt["code"].str.zfill(6); bt["date"]=bt["date"].astype(str)
    pred = pred.merge(bt[["date","code","r20"]], on=["date","code"], how="left")

    periods = [
        ("OOS-val 24-07~25-06", pred[(pred.date>TRAIN_END)&(pred.date<=VAL_END)]),
        ("OOS-test 25-07~25-12", pred[(pred.date>VAL_END)&(pred.date<="20251231")]),
        ("OOS 26-01~26-04", pred[pred.date>="20260101"]),
        ("OOS 全部 >24-06", pred[pred.date>TRAIN_END]),
    ]
    rows = [period_row(df, lab) for lab, df in periods if len(df)]
    # 最近 OOS 逐月
    rec = pred[pred.date>VAL_END].copy(); rec["ym"]=rec.date.str[:6]
    monthly = [period_row(g, f"  └ {ym}") for ym, g in rec.groupby("ym")]

    pd.set_option("display.unicode.east_asian_width", True)
    rep = pd.DataFrame(rows); mon = pd.DataFrame(monthly)
    print("\n=== A(binary) vs B(lambdarank) — Top20/日 ===")
    print(rep.to_string(index=False))
    print("\n=== OOS 逐月 ===")
    print(mon.to_string(index=False))

    out = BASE/"output"/"exp_lambdarank_ab.md"
    out.write_text("# 元学习器 binary vs lambdarank A/B\n\n"
                   "同特征(14)/同切分/同树参数，唯一区别 objective。Top20/日 pooled 口径。\n\n"
                   "## 分期\n\n"+rep.to_markdown(index=False)+
                   "\n\n## OOS 逐月\n\n"+mon.to_markdown(index=False)+"\n", encoding="utf-8")
    print(f"\n报告 → {out}")


if __name__ == "__main__":
    main()
