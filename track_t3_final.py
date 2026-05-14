#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T+3 最终复盘 (4-27 ~ 4-29 三日累计):
  · Tushare 含 T+1/T+2 数据 (4-27, 4-28)
  · Sina 实时补 T+3 (4-29)
  · 重新计算 3 日累计指标 + 状态判定
  · 输出 完整 MD + Word 复盘到本地 + 百度同步
"""
import os
import re
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import requests

if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

for k in ["HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy","ALL_PROXY","all_proxy"]:
    os.environ.pop(k, None)

BASE = Path(__file__).parent
T2_TUSHARE_CSV = BASE / "output" / "tracking" / "tracking_20260424_asof_20260429.csv"
OUT_CSV = BASE / "output" / "tracking" / "tracking_20260424_asof_20260429_full.csv"
OUT_MD = BASE / "docs" / "features" / "local-bottom-classifier" / "tracking" / "review_20260424_asof_20260429.md"
OUT_DOCX = BASE / "docs" / "features" / "local-bottom-classifier" / "tracking" / "review_20260424_asof_20260429.docx"
BD_DOCX = Path("D:/BaiduSyncdisk/2026-04/斑节虾/四方法跟踪复盘_20260424_asof_20260429.docx")

SINA_HEADERS = {"Referer": "https://finance.sina.com.cn/"}


def code_to_sina(code):
    if code.startswith(("60","68","51","58","11","13")): return "sh" + code
    return "sz" + code


def fetch_sina_batch(codes, batch=40):
    out = {}
    for i in range(0, len(codes), batch):
        chunk = codes[i:i+batch]
        sina_list = ",".join(code_to_sina(c) for c in chunk)
        try:
            r = requests.get(f"https://hq.sinajs.cn/list={sina_list}",
                              headers=SINA_HEADERS, timeout=15)
            for line in r.text.strip().split(";"):
                line = line.strip()
                if not line or "=" not in line: continue
                key, val = line.split("=", 1)
                code = key.split("_")[-1].strip()[2:]
                fields = val.strip('"').split(",")
                if len(fields) < 33: continue
                out[code] = {
                    "name": fields[0],
                    "open":  float(fields[1]) if fields[1] else 0,
                    "prev_close": float(fields[2]) if fields[2] else 0,
                    "close": float(fields[3]) if fields[3] else 0,
                    "high":  float(fields[4]) if fields[4] else 0,
                    "low":   float(fields[5]) if fields[5] else 0,
                }
        except Exception as e:
            print(f"  batch {i} fail: {e}")
        time.sleep(0.3)
    return out


def main():
    df = pd.read_csv(T2_TUSHARE_CSV, dtype={"code": str})
    df["code"] = df["code"].str.zfill(6)
    print(f"[加载] T+1/T+2 Tushare 跟踪 {len(df)} 只")

    print("[Sina] 拉 4-29 实时...")
    quotes = fetch_sina_batch(df["code"].tolist())
    print(f"  成功 {len(quotes)} 只")

    rows = []
    for _, r in df.iterrows():
        code = r["code"]
        eo = float(r["entry_open"]) if r["entry_open"] else 0
        q = quotes.get(code)

        # T+1/T+2 已有的 cumulative max_gain/dd
        cum_gain_12 = float(r.get("max_gain_pct") or 0)
        cum_dd_12 = float(r.get("max_dd_pct") or 0)

        # 解析现有 daily_returns
        dr_str = str(r.get("daily_returns") or "")
        dr_parts = [x.strip() for x in dr_str.split(",") if x.strip()]

        if q is None or q["close"] == 0 or eo <= 0:
            rows.append({**r.to_dict(), "t3_close": None,
                          "t3_intraday": None,
                          "ret3_close": r.get("ret_close_pct"),
                          "max_gain_3d": cum_gain_12,
                          "max_dd_3d": cum_dd_12,
                          "status_3d": r.get("status", "NO_DATA"),
                          "daily_returns_3d": dr_str})
            continue

        t3_close = q["close"]
        t3_high = q["high"]
        t3_low = q["low"]
        t3_ret_cum = (t3_close - eo) / eo * 100  # 3 日累计 vs entry_open
        t3_gain = (t3_high - eo) / eo * 100
        t3_dd = (t3_low - eo) / eo * 100
        t3_intraday = (t3_close - q["prev_close"]) / q["prev_close"] * 100

        cum_max_gain = max(cum_gain_12, t3_gain)
        cum_max_dd = min(cum_dd_12, t3_dd)

        # 状态判定
        if cum_max_dd <= -5.0:
            st = "STOP_LOSS"
        elif cum_max_gain >= 5.0:
            st = "STRONG_UP"
        elif cum_max_gain >= 3.0:
            st = "HARD_HIT"
        elif t3_ret_cum > 0:
            st = "SOFT_HIT"
        else:
            st = "FLAT_DOWN"

        rows.append({**r.to_dict(),
                      "t3_close": round(t3_close, 2),
                      "t3_intraday": round(t3_intraday, 2),
                      "ret3_close": round(t3_ret_cum, 2),
                      "max_gain_3d": round(cum_max_gain, 2),
                      "max_dd_3d": round(cum_max_dd, 2),
                      "status_3d": st,
                      "daily_returns_3d": f"{dr_str},{t3_intraday:+.2f}"})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n→ {OUT_CSV}")

    # === 控制台摘要 ===
    valid = out_df[out_df["status_3d"] != "NO_DATA"].copy()
    print(f"\n=== T+3 累计摘要 (n={len(valid)}) ===")
    print(f"  ret3_close: mean={valid.ret3_close.mean():+.2f}%  med={valid.ret3_close.median():+.2f}%")
    print(f"  max_gain_3d: mean={valid.max_gain_3d.mean():+.2f}%")
    print(f"  max_dd_3d: mean={valid.max_dd_3d.mean():+.2f}%")
    print(f"\n=== T+3 状态分布 ===")
    print(valid.status_3d.value_counts().to_dict())

    # === 方法对比 ===
    print(f"\n=== 五方法 T+3 累计 ===")
    valid["primary_method"] = valid["methods"].str.split(",").str[0].str.strip()
    method_stats = []
    for m in ["LBC","XG-bull","DB_precursor","CL_precursor","RightSide"]:
        sub = valid[valid["methods"].str.contains(m, na=False)]
        if len(sub) == 0: continue
        n = len(sub)
        hard = (sub["status_3d"].isin(["HARD_HIT","STRONG_UP"])).sum()
        soft = (sub["status_3d"].isin(["SOFT_HIT","HARD_HIT","STRONG_UP"])).sum()
        sl = (sub["status_3d"] == "STOP_LOSS").sum()
        method_stats.append({
            "method": m, "n": n,
            "hard_n": int(hard), "hard_pct": hard/n*100,
            "soft_n": int(soft), "soft_pct": soft/n*100,
            "stop": int(sl),
            "ret_mean": sub.ret3_close.mean(),
            "gain_mean": sub.max_gain_3d.mean(),
            "dd_mean": sub.max_dd_3d.mean(),
            "win_close": (sub.ret3_close > 0).mean()*100,
        })
    method_df = pd.DataFrame(method_stats)
    print(method_df.to_string(index=False))

    # === 共振股 ===
    multi = valid[valid["n_methods"] >= 2].sort_values("n_methods", ascending=False)
    print(f"\n=== 多方法共振股 (n_methods>=2): {len(multi)} ===")
    for _, r in multi.iterrows():
        print(f"  {r['code']} {r['name']:<10} {r['methods']:<25} ret3={r['ret3_close']:+.2f}% gain={r['max_gain_3d']:+.2f}% dd={r['max_dd_3d']:+.2f}% 状态={r['status_3d']}")

    # === 双底高分 ===
    print(f"\n=== 双底前驱分组 (score) ===")
    db = valid[valid["methods"].str.contains("DB_precursor", na=False)].copy()
    db["score"] = db["max_p"].astype(float)
    db_high = db[db.score >= 0.9]
    db_low = db[db.score < 0.9]
    if len(db_high) > 0:
        print(f"  高分 (≥0.9, n={len(db_high)}): win={(db_high.ret3_close>0).mean()*100:.0f}%  ret={db_high.ret3_close.mean():+.2f}%  gain={db_high.max_gain_3d.mean():+.2f}%")
    if len(db_low) > 0:
        print(f"  低分 (<0.9, n={len(db_low)}): win={(db_low.ret3_close>0).mean()*100:.0f}%  ret={db_low.ret3_close.mean():+.2f}%  gain={db_low.max_gain_3d.mean():+.2f}%")

    # === Chanlun 短笔 ===
    print(f"\n=== Chanlun proximity (笔长) 分组 ===")
    cl = valid[valid["methods"].str.contains("CL_precursor", na=False)].copy()
    def parse_bilen(notes):
        m = re.search(r"(\d+)\s*[日天]", str(notes))
        return int(m.group(1)) if m else 999
    cl["bilen"] = cl["notes"].apply(parse_bilen)
    cl_short = cl[cl.bilen <= 10]
    cl_mid = cl[(cl.bilen > 10) & (cl.bilen <= 30)]
    cl_long = cl[cl.bilen > 30]
    for label, sub in [("短笔(≤10日)",cl_short), ("中笔(11-30)",cl_mid), ("长笔(>30)",cl_long)]:
        if len(sub) > 0:
            print(f"  {label} n={len(sub)}: win={(sub.ret3_close>0).mean()*100:.0f}%  ret={sub.ret3_close.mean():+.2f}%  gain={sub.max_gain_3d.mean():+.2f}%")

    # === 主力资金 ===
    print(f"\n=== 主力资金 alpha (T+1/T+2 累计) ===")
    mf_pos = valid[valid["main_inflow_sum"] > 0]
    mf_neg = valid[valid["main_inflow_sum"] < 0]
    print(f"  净流入组 n={len(mf_pos)}: ret3 均 {mf_pos.ret3_close.mean():+.2f}%  gain {mf_pos.max_gain_3d.mean():+.2f}%")
    print(f"  净流出组 n={len(mf_neg)}: ret3 均 {mf_neg.ret3_close.mean():+.2f}%  gain {mf_neg.max_gain_3d.mean():+.2f}%")
    print(f"  α: {mf_pos.ret3_close.mean() - mf_neg.ret3_close.mean():+.2f}pp")

    # === Top/Bottom ===
    print(f"\n=== Top 10 涨 ===")
    for _, r in valid.sort_values("ret3_close", ascending=False).head(10).iterrows():
        print(f"  {r['code']} {r['name']:<10} {r['methods']:<14} ret3={r['ret3_close']:+.2f}%  daily=[{r['daily_returns_3d']}]  状态={r['status_3d']}")
    print(f"\n=== Bottom 10 跌 ===")
    for _, r in valid.sort_values("ret3_close", ascending=True).head(10).iterrows():
        print(f"  {r['code']} {r['name']:<10} {r['methods']:<14} ret3={r['ret3_close']:+.2f}%  daily=[{r['daily_returns_3d']}]  状态={r['status_3d']}")

    # === 生成 MD 报告 ===
    md = generate_md(valid, multi, method_df, db_high, db_low,
                      cl_short, cl_mid, cl_long, mf_pos, mf_neg)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"\n→ MD: {OUT_MD}")

    # === 生成 Word ===
    write_docx(md, OUT_DOCX)
    print(f"→ Word: {OUT_DOCX}")
    BD_DOCX.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_DOCX, BD_DOCX)
    print(f"→ 百度同步: {BD_DOCX}")


def generate_md(valid, multi, method_df, db_high, db_low,
                 cl_short, cl_mid, cl_long, mf_pos, mf_neg):
    md = []
    md.append("# 四方法选股 T+3 最终复盘 — 20260424 → 20260429")
    md.append("")
    md.append("**入场假设**: 20260427 (T+1) 开盘等权买入  |  **追踪**: T+1 ~ T+3 (4-27/28/29)")
    md.append(f"**样本**: {len(valid)} 只 (Tushare T+1/T+2 + Sina 实时 T+3 补全)")
    md.append("")
    md.append("## 一、3 日累计核心指标")
    md.append("")
    md.append(f"- **ret3 (3日累计 vs entry_open)**: 均值 {valid.ret3_close.mean():+.2f}%  "
              f"中位 {valid.ret3_close.median():+.2f}%")
    md.append(f"- **max_gain_3d (3日峰值)**: 均值 {valid.max_gain_3d.mean():+.2f}%")
    md.append(f"- **max_dd_3d (3日最低)**: 均值 {valid.max_dd_3d.mean():+.2f}%")
    md.append(f"- **3日累计胜率 (ret3>0)**: {(valid.ret3_close>0).mean()*100:.1f}%")
    md.append("")
    md.append("**T+3 状态分布**:")
    sd = valid.status_3d.value_counts().to_dict()
    md.append("")
    md.append("| 状态 | 数量 | 占比 |")
    md.append("|---|---:|---:|")
    for k in ["STRONG_UP","HARD_HIT","SOFT_HIT","FLAT_DOWN","STOP_LOSS"]:
        n = sd.get(k, 0)
        md.append(f"| {k} | {n} | {n/len(valid)*100:.1f}% |")
    md.append("")

    md.append("## 二、五方法 T+3 对比")
    md.append("")
    md.append("| 方法 | 样本 | 硬标 (HARD+STRONG) | 软标 (含 SOFT) | 止损 | 胜率 | T+3 ret 均 | 峰值均 | 回撤均 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in method_df.iterrows():
        md.append(f"| **{r['method']}** | {r['n']} | {r['hard_n']} ({r['hard_pct']:.0f}%) | "
                  f"{r['soft_n']} ({r['soft_pct']:.0f}%) | {r['stop']} | "
                  f"{r['win_close']:.0f}% | {r['ret_mean']:+.2f}% | {r['gain_mean']:+.2f}% | "
                  f"{r['dd_mean']:+.2f}% |")
    md.append("")
    best = method_df.loc[method_df.ret_mean.idxmax()]
    worst = method_df.loc[method_df.ret_mean.idxmin()]
    md.append(f"**最佳**: {best['method']} (ret {best['ret_mean']:+.2f}%, 硬标率 {best['hard_pct']:.0f}%)")
    md.append(f"**最差**: {worst['method']} (ret {worst['ret_mean']:+.2f}%, 止损 {worst['stop']} 只)")
    md.append("")

    md.append("## 三、多方法共振股")
    md.append("")
    if len(multi) > 0:
        md.append("| 代码 | 名称 | 方法 | ret3 | 峰值 | 回撤 | 状态 |")
        md.append("|---|---|---|---:|---:|---:|---|")
        for _, r in multi.iterrows():
            md.append(f"| {r['code']} | {r['name']} | {r['methods']} | "
                      f"{r['ret3_close']:+.2f}% | {r['max_gain_3d']:+.2f}% | "
                      f"{r['max_dd_3d']:+.2f}% | {r['status_3d']} |")
    md.append("")

    md.append("## 四、双底前驱 高分 vs 低分")
    md.append("")
    md.append("| 子集 | n | 胜率 | ret3 均 | 峰值均 | 回撤均 |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for label, sub in [("score≥0.9 高分", db_high), ("score<0.9 低分", db_low)]:
        if len(sub) > 0:
            md.append(f"| {label} | {len(sub)} | {(sub.ret3_close>0).mean()*100:.0f}% | "
                      f"{sub.ret3_close.mean():+.2f}% | {sub.max_gain_3d.mean():+.2f}% | "
                      f"{sub.max_dd_3d.mean():+.2f}% |")
    md.append("")

    md.append("## 五、Chanlun 笔长子集 (短笔=高 proximity)")
    md.append("")
    md.append("| 笔长 | n | 胜率 | ret3 均 | 峰值均 | 回撤均 |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for label, sub in [("短笔 ≤10日", cl_short), ("中笔 11-30日", cl_mid), ("长笔 >30日", cl_long)]:
        if len(sub) > 0:
            md.append(f"| {label} | {len(sub)} | {(sub.ret3_close>0).mean()*100:.0f}% | "
                      f"{sub.ret3_close.mean():+.2f}% | {sub.max_gain_3d.mean():+.2f}% | "
                      f"{sub.max_dd_3d.mean():+.2f}% |")
    md.append("")

    md.append("## 六、主力资金 alpha (T+1/T+2 累计)")
    md.append("")
    md.append("| 子集 | n | ret3 均 | 峰值均 |")
    md.append("|---|---:|---:|---:|")
    md.append(f"| 净流入 | {len(mf_pos)} | {mf_pos.ret3_close.mean():+.2f}% | {mf_pos.max_gain_3d.mean():+.2f}% |")
    md.append(f"| 净流出 | {len(mf_neg)} | {mf_neg.ret3_close.mean():+.2f}% | {mf_neg.max_gain_3d.mean():+.2f}% |")
    md.append(f"")
    md.append(f"**资金流 α(ret3)**: {mf_pos.ret3_close.mean() - mf_neg.ret3_close.mean():+.2f}pp")
    md.append("")

    md.append("## 七、Top 10 / Bottom 10")
    md.append("")
    md.append("### Top 10 涨 (3日累计)")
    md.append("| 代码 | 名称 | 方法 | ret3 | 状态 | 日收益序列 |")
    md.append("|---|---|---|---:|---|---|")
    for _, r in valid.sort_values("ret3_close", ascending=False).head(10).iterrows():
        md.append(f"| {r['code']} | {r['name']} | {r['methods']} | {r['ret3_close']:+.2f}% | "
                  f"{r['status_3d']} | {r['daily_returns_3d']} |")
    md.append("")
    md.append("### Bottom 10 跌")
    md.append("| 代码 | 名称 | 方法 | ret3 | 状态 | 日收益序列 |")
    md.append("|---|---|---|---:|---|---|")
    for _, r in valid.sort_values("ret3_close", ascending=True).head(10).iterrows():
        md.append(f"| {r['code']} | {r['name']} | {r['methods']} | {r['ret3_close']:+.2f}% | "
                  f"{r['status_3d']} | {r['daily_returns_3d']} |")
    md.append("")

    return "\n".join(md)


def write_docx(md_text, out_fp):
    from docx import Document
    from docx.shared import Pt
    from docx.oxml.ns import qn
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "微软雅黑"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    style.font.size = Pt(10.5)

    lines = md_text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        # Detect markdown table
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i+1].strip()):
            headers = [c.strip() for c in s.strip("|").split("|")]
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = doc.add_table(rows=1, cols=len(headers))
            tbl.style = "Table Grid"
            for j, h in enumerate(headers):
                cell = tbl.rows[0].cells[j]
                cell.text = h
                for r in cell.paragraphs[0].runs:
                    r.font.bold = True
                    r.font.size = Pt(9)
            for row in rows:
                cells = tbl.add_row().cells
                for j, v in enumerate(row):
                    if j >= len(headers): break
                    cells[j].text = re.sub(r"\*\*(.+?)\*\*", r"\1", v)
                    for rr in cells[j].paragraphs[0].runs:
                        rr.font.size = Pt(9)
            doc.add_paragraph()
            continue

        if s.startswith("# "):
            p = doc.add_heading(s[2:], 1)
        elif s.startswith("## "):
            p = doc.add_heading(s[3:], 2)
        elif s.startswith("### "):
            p = doc.add_heading(s[4:], 3)
        elif s == "":
            pass
        else:
            t = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
            t = re.sub(r"`([^`]+)`", r"\1", t)
            doc.add_paragraph(t)
        i += 1

    doc.save(str(out_fp))


if __name__ == "__main__":
    main()
