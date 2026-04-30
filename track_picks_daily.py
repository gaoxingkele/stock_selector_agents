#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四方法选股 - 每日 EOD 追踪脚本

用法:
  # T+1 追踪
  python track_picks_daily.py --cutoff 20260424 --as-of 20260427

  # T+3 追踪 + 生成最终报告
  python track_picks_daily.py --cutoff 20260424 --as-of 20260429 --generate-report
"""
import argparse
import os, sys, io
import time
from datetime import datetime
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

BASE_DIR = Path(__file__).parent
OUT_DIR = BASE_DIR / "output" / "lbc_history"
TRACKING_DIR = BASE_DIR / "output" / "tracking"
TRACKING_DIR.mkdir(parents=True, exist_ok=True)


def load_picks(cutoff: str):
    """读四方法选股清单，返回 DataFrame [code, name, method, p, rec_close, notes]"""
    all_picks = []

    # LBC Top 20
    fp = OUT_DIR / f"lbc_signal_{cutoff}.csv"
    if fp.exists():
        df = pd.read_csv(fp, dtype={"code": str})
        df["code"] = df["code"].str.zfill(6)
        df = df.head(20)
        for _, r in df.iterrows():
            all_picks.append({
                "code": r["code"], "name": r.get("name", ""), "method": "LBC",
                "p": float(r["p"]), "rec_close": float(r["rec_close"]),
                "notes": f"LBC rank {int(r['rank'])}"
            })

    # XG-bull
    fp = OUT_DIR / f"signal_xgbull_{cutoff}.csv"
    if fp.exists():
        df = pd.read_csv(fp, dtype={"code": str})
        df["code"] = df["code"].str.zfill(6)
        for _, r in df.iterrows():
            all_picks.append({
                "code": r["code"], "name": r.get("name", ""), "method": "XG-bull",
                "p": float(r["p"]), "rec_close": float(r["rec_close"]),
                "notes": "XG 信号触发"
            })

    # 双底前驱 (仅取 score ≥ 0.9 高分; 04-24 跟踪复盘 T+3: 高分 83% 胜 vs 低分 57%)
    fp = OUT_DIR / f"precursor_dblbtm_{cutoff}.csv"
    if fp.exists():
        df = pd.read_csv(fp, dtype={"code": str})
        df["code"] = df["code"].str.zfill(6)
        df = df[df["score"].astype(float) >= 0.9].head(20)
        for _, r in df.iterrows():
            all_picks.append({
                "code": r["code"], "name": r.get("name", ""), "method": "DB_precursor",
                "p": float(r["score"]), "rec_close": float(r["close"]),
                "notes": f"双底 {r['score']:.2f}，缺 {r.get('missing', '')}"
            })

    # Chanlun 前驱 (仅取笔长 ≤ 10 日短笔; 04-24 跟踪复盘 T+3: 短笔 67% 胜 vs 中笔 33%; 入场需 +2 日延迟确认)
    fp = OUT_DIR / f"precursor_chanlun_{cutoff}.csv"
    if fp.exists():
        df = pd.read_csv(fp, dtype={"code": str})
        df["code"] = df["code"].str.zfill(6)
        df = df[df["bi_len_days"].astype(int) <= 10].head(20)
        for _, r in df.iterrows():
            all_picks.append({
                "code": r["code"], "name": r.get("name", ""), "method": "CL_precursor",
                "p": float(r["proximity"]), "rec_close": float(r["close"]),
                "notes": f"下跌笔 {int(r['bi_len_days'])}日末端 (建议 +2 日延迟入场)"
            })

    # 右侧交易已淘汰 (5y 回测 α≈0, 04-24 跟踪复盘 T+3 胜率 35%, 日均 572 只候选淹没式信号)

    df = pd.DataFrame(all_picks)
    # 聚合多方法共振
    grp = df.groupby("code").agg(
        name=("name", "first"),
        methods=("method", lambda x: ",".join(sorted(set(x)))),
        n_methods=("method", "nunique"),
        max_p=("p", "max"),
        rec_close=("rec_close", "first"),
        notes=("notes", lambda x: " | ".join(x)),
    ).reset_index()
    return grp


def fetch_daily_range(codes, start_date, end_date):
    """拉 Tushare 价格数据 + moneyflow"""
    import tushare as ts
    from config import load_config
    cfg = load_config()
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api()

    def to_ts(c):
        return c + (".SH" if c.startswith(("60", "68")) else ".SZ")

    price_rows = []
    mf_rows = []
    print(f"[Tushare] 拉取 {len(codes)} 只 [{start_date}, {end_date}]...")
    for i, c in enumerate(codes):
        tsc = to_ts(c)
        retry = 0
        while retry < 3:
            try:
                df_p = pro.daily(ts_code=tsc, start_date=start_date, end_date=end_date)
                df_m = pro.moneyflow(ts_code=tsc, start_date=start_date, end_date=end_date)
                break
            except Exception:
                retry += 1; time.sleep(2)
        else:
            continue
        if df_p is not None and len(df_p) > 0:
            df_p = df_p.sort_values("trade_date")
            for _, r in df_p.iterrows():
                price_rows.append({
                    "code": c, "date": str(r["trade_date"]),
                    "open": float(r["open"]), "high": float(r["high"]),
                    "low": float(r["low"]), "close": float(r["close"]),
                    "vol": float(r["vol"]), "pct_chg": float(r["pct_chg"]),
                })
        if df_m is not None and len(df_m) > 0:
            for _, r in df_m.iterrows():
                main = ((r["buy_lg_amount"] + r["buy_elg_amount"])
                        - (r["sell_lg_amount"] + r["sell_elg_amount"]))
                mf_rows.append({
                    "code": c, "date": str(r["trade_date"]),
                    "main_net": round(float(main), 0),
                    "total_net": round(float(r["net_mf_amount"]), 0),
                })
        time.sleep(0.12)
        if (i+1) % 20 == 0:
            print(f"  {i+1}/{len(codes)}")
    return pd.DataFrame(price_rows), pd.DataFrame(mf_rows)


def compute_metrics(picks, prices, mf, cutoff, as_of):
    """计算每只票从 entry_open 到 as_of 的指标"""
    # entry_open = next trading day after cutoff 的 open
    # 假设 prices 已包含 cutoff+1 及以后的数据
    prices_sorted = prices.sort_values(["code", "date"])

    rows = []
    for _, p in picks.iterrows():
        code = p["code"]
        sub_p = prices_sorted[prices_sorted["code"] == code]
        if len(sub_p) == 0:
            rows.append({**p.to_dict(), "status": "NO_DATA"})
            continue
        entry_row = sub_p.iloc[0]
        entry_open = entry_row["open"]
        entry_date = entry_row["date"]

        # 取到 as_of
        sub_p = sub_p[sub_p["date"] <= as_of]
        n_days = len(sub_p)
        if n_days == 0:
            rows.append({**p.to_dict(), "status": "NO_DATA"})
            continue

        last_close = float(sub_p.iloc[-1]["close"])
        max_high = float(sub_p["high"].max())
        min_low = float(sub_p["low"].min())
        ret_close = (last_close - entry_open) / entry_open * 100
        max_gain = (max_high - entry_open) / entry_open * 100
        max_dd = (min_low - entry_open) / entry_open * 100

        # 硬标/软标
        dd_ok = max_dd >= -5
        gain_3 = max_gain >= 3
        hit_hard = dd_ok and gain_3
        hit_soft = ret_close > 0

        if max_dd < -5:
            status = "STOP_LOSS"
        elif max_gain >= 5 and max_gain >= 2 * abs(max_dd):
            status = "STRONG_UP"
        elif hit_hard:
            status = "HARD_HIT"
        elif hit_soft:
            status = "SOFT_HIT"
        else:
            status = "FLAT_DOWN"

        # 日度收益
        daily_returns = []
        for idx in range(len(sub_p)):
            dc = float(sub_p.iloc[idx]["close"])
            daily_returns.append(round((dc - entry_open) / entry_open * 100, 2))

        # 主力资金
        sub_m = mf[(mf["code"] == code) & (mf["date"] > cutoff) & (mf["date"] <= as_of)]
        sum_main = float(sub_m["main_net"].sum()) if len(sub_m) > 0 else 0

        rows.append({
            **p.to_dict(),
            "entry_date": entry_date, "entry_open": round(entry_open, 3),
            "n_days_tracked": n_days,
            "last_close": round(last_close, 3),
            "ret_close_pct": round(ret_close, 2),
            "max_gain_pct": round(max_gain, 2),
            "max_dd_pct": round(max_dd, 2),
            "daily_returns": ",".join([f"{x:+.2f}" for x in daily_returns]),
            "main_inflow_sum": round(sum_main, 0),
            "status": status,
        })
    return pd.DataFrame(rows)


def generate_report(metrics_df, cutoff, as_of):
    """生成 Markdown 汇总报告"""
    lines = [
        f"# 四方法选股跟踪复盘 — {cutoff} → {as_of}",
        "",
        f"**基准日**: {cutoff}  |  **追踪日**: {as_of}  |  **样本数**: {len(metrics_df)}",
        "",
        "## 一、方法层面对比",
        "",
        "| 方法 | 样本 | 硬标命中 | 软标命中 | 止损 | T+N 均值% | 峰值均值% | 均回撤% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ["LBC", "XG-bull", "DB_precursor", "CL_precursor"]:
        sub = metrics_df[metrics_df["methods"].str.contains(method, na=False)]
        if len(sub) == 0: continue
        n = len(sub)
        hard = int((sub["status"].isin(["HARD_HIT", "STRONG_UP"])).sum())
        soft = int((sub["status"].isin(["SOFT_HIT", "HARD_HIT", "STRONG_UP"])).sum())
        sl = int((sub["status"] == "STOP_LOSS").sum())
        ret_mean = sub["ret_close_pct"].mean()
        gain_mean = sub["max_gain_pct"].mean()
        dd_mean = sub["max_dd_pct"].mean()
        lines.append(
            f"| {method} | {n} | {hard} ({hard/n*100:.0f}%) | {soft} ({soft/n*100:.0f}%) | "
            f"{sl} | {ret_mean:+.2f} | {gain_mean:+.2f} | {dd_mean:+.2f} |"
        )

    lines += ["", "## 二、多方法共振股（n_methods ≥ 2）", ""]
    multi = metrics_df[metrics_df["n_methods"] >= 2].sort_values("n_methods", ascending=False)
    if len(multi) == 0:
        lines.append("无多方法共振股")
    else:
        lines += [
            "| 代码 | 名称 | 方法数 | 方法 | T+N收益 | 峰值 | 回撤 | 主力 | 状态 |",
            "|---|---|---:|---|---:|---:|---:|---:|---|",
        ]
        for _, r in multi.iterrows():
            lines.append(
                f"| {r['code']} | {r['name']} | {int(r['n_methods'])} | {r['methods']} | "
                f"{r.get('ret_close_pct', 0):+.2f}% | {r.get('max_gain_pct', 0):+.2f}% | "
                f"{r.get('max_dd_pct', 0):+.2f}% | {r.get('main_inflow_sum', 0):+.0f} | "
                f"{r.get('status', 'N/A')} |"
            )

    lines += ["", "## 三、全样本详细表现（按 T+N 收益降序）", ""]
    df_sort = metrics_df.sort_values("ret_close_pct", ascending=False)
    lines += [
        "| # | 代码 | 名称 | 方法 | T+N收益 | 峰值 | 回撤 | 主力万 | 状态 |",
        "|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(df_sort.itertuples(), 1):
        lines.append(
            f"| {i} | {r.code} | {r.name} | {r.methods} | "
            f"{getattr(r, 'ret_close_pct', 0):+.2f}% | {getattr(r, 'max_gain_pct', 0):+.2f}% | "
            f"{getattr(r, 'max_dd_pct', 0):+.2f}% | {getattr(r, 'main_inflow_sum', 0):+.0f} | "
            f"{getattr(r, 'status', 'N/A')} |"
        )

    lines += ["", "## 四、Top 5 表现最佳 / Top 5 最差", ""]
    lines.append("### 最佳")
    for i, r in enumerate(df_sort.head(5).itertuples(), 1):
        lines.append(f"{i}. **{r.code} {r.name}** [{r.methods}]: "
                     f"T+N {getattr(r, 'ret_close_pct', 0):+.2f}%, "
                     f"峰值 {getattr(r, 'max_gain_pct', 0):+.2f}%, "
                     f"主力 {getattr(r, 'main_inflow_sum', 0):+.0f}万")
    lines.append("")
    lines.append("### 最差")
    for i, r in enumerate(df_sort.tail(5).itertuples(), 1):
        lines.append(f"{i}. **{r.code} {r.name}** [{r.methods}]: "
                     f"T+N {getattr(r, 'ret_close_pct', 0):+.2f}%, "
                     f"回撤 {getattr(r, 'max_dd_pct', 0):+.2f}%, "
                     f"主力 {getattr(r, 'main_inflow_sum', 0):+.0f}万")

    lines += ["", "## 五、主力资金流预测力", ""]
    mf_pos = metrics_df[metrics_df["main_inflow_sum"] > 0]
    mf_neg = metrics_df[metrics_df["main_inflow_sum"] < 0]
    if len(mf_pos) > 0 and len(mf_neg) > 0:
        lines.append(f"- 主力净流入组（n={len(mf_pos)}）T+N 均值: {mf_pos['ret_close_pct'].mean():+.2f}%")
        lines.append(f"- 主力净流出组（n={len(mf_neg)}）T+N 均值: {mf_neg['ret_close_pct'].mean():+.2f}%")
        lines.append(f"- **资金流对收益的 alpha: {mf_pos['ret_close_pct'].mean() - mf_neg['ret_close_pct'].mean():+.2f}pp**")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True, help="基准日 20260424")
    ap.add_argument("--as-of", required=True, help="当前追踪日 20260427/28/29")
    ap.add_argument("--generate-report", action="store_true",
                    help="出 MD + 复制 docx 到百度网盘")
    args = ap.parse_args()

    print(f"[加载] 四方法选股 cutoff={args.cutoff}")
    picks = load_picks(args.cutoff)
    print(f"  去重后 {len(picks)} 只")

    # start_date = cutoff+1 日（Tushare 自动日历）
    print(f"[Tushare] 拉价格 + 资金流  [{args.cutoff}, {args.as_of}]")
    prices, mf = fetch_daily_range(picks["code"].tolist(), args.cutoff, args.as_of)
    # 过滤 > cutoff 的
    prices = prices[prices["date"] > args.cutoff].reset_index(drop=True)
    mf = mf[mf["date"] > args.cutoff].reset_index(drop=True)
    print(f"  价格行: {len(prices)}, 资金流行: {len(mf)}")

    metrics = compute_metrics(picks, prices, mf, args.cutoff, args.as_of)

    # 保存
    out_csv = TRACKING_DIR / f"tracking_{args.cutoff}_asof_{args.as_of}.csv"
    metrics.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"→ {out_csv}")

    # 控制台摘要
    print(f"\n=== 摘要 (as_of={args.as_of}) ===")
    status_counts = metrics["status"].value_counts().to_dict()
    print(f"状态分布: {status_counts}")
    print(f"T+N 收益均值: {metrics['ret_close_pct'].mean():+.2f}%")
    print(f"T+N 收益中位: {metrics['ret_close_pct'].median():+.2f}%")
    print(f"T+N 峰值均值: {metrics['max_gain_pct'].mean():+.2f}%")
    print(f"T+N 回撤均值: {metrics['max_dd_pct'].mean():+.2f}%")

    if args.generate_report:
        report = generate_report(metrics, args.cutoff, args.as_of)
        out_md = BASE_DIR / "docs" / "features" / "local-bottom-classifier" / "tracking" / f"review_{args.cutoff}_asof_{args.as_of}.md"
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(report, encoding="utf-8")
        print(f"\n→ 复盘报告: {out_md}")
        # 生成 Word
        try:
            from gen_lbc_report import write_docx
            # 简化起见，直接用 docx 把 md 写过去（当作文本）
            from docx import Document
            from docx.shared import Pt
            from docx.oxml.ns import qn
            doc = Document()
            style = doc.styles["Normal"]
            style.font.name = "微软雅黑"
            style._element.rPr.rFonts.set(qn('w:eastAsia'), "微软雅黑")
            style.font.size = Pt(10.5)
            for line in report.split("\n"):
                p = doc.add_paragraph(line)
            out_docx = BASE_DIR / "docs" / "features" / "local-bottom-classifier" / "tracking" / f"review_{args.cutoff}_asof_{args.as_of}.docx"
            doc.save(str(out_docx))
            print(f"→ Word: {out_docx}")

            # 拷到百度网盘
            import shutil
            bd_dir = Path("D:/BaiduSyncdisk/2026-04/斑节虾")
            if bd_dir.exists():
                bd_fp = bd_dir / f"四方法跟踪复盘_{args.cutoff}_asof_{args.as_of}.docx"
                shutil.copy2(out_docx, bd_fp)
                print(f"→ 已拷贝: {bd_fp}")
        except Exception as e:
            print(f"Word 生成失败: {e}")


if __name__ == "__main__":
    main()
