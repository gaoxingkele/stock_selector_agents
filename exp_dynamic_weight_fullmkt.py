#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1b 最终裁决：全市场(选股前)面板上 v10 固定权重 vs 动态调权(滚动 RankICIR)。

选中股面板上 P1b 无收益(因子排序力≈0)。本脚本在 build_v10_factor_panel.py 产的
全市场面板(2178股×150日)上复测——此处因子有真实截面排序力。
4 分量(tail_n/wvma_s/dv_n/dd_n)，固定权重=v10 去 qsv6 归一。composite vs ret5 RankIC。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
if sys.stdout.encoding != "utf-8":
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass

BASE = Path(__file__).parent
COMP = ["tail_n","wvma_s","dv_n","dd_n"]
_w = {"tail_n":0.45,"wvma_s":0.25,"dv_n":0.15,"dd_n":0.05}
FIXED = {k: v/sum(_w.values()) for k,v in _w.items()}   # 归一
ROLL = 40


def daily_ic(df, col):
    out={}
    for d,g in df.groupby("date"):
        g=g.dropna(subset=[col,"ret5"])
        if len(g)<20 or g[col].std()<1e-9: continue
        c,_=spearmanr(g[col],g["ret5"])
        if np.isfinite(c): out[d]=float(c)
    return out


def comp_icir(df,col):
    ic=list(daily_ic(df,col).values())
    if len(ic)<5: return np.nan,np.nan
    m,s=np.mean(ic),np.std(ic)
    return round(m,4),(round(m/s,3) if s>1e-9 else np.nan)


def main():
    df=pd.read_parquet(BASE/"output"/"v10_factor_panel_fullmkt.parquet")
    df["date"]=df["date"].astype(str)
    df=df.dropna(subset=COMP+["ret5"]).reset_index(drop=True)
    dates=sorted(df.date.unique())
    print(f"面板 {df.shape}, {len(dates)} 日, {df.code.nunique()} 股")

    cic={c:daily_ic(df,c) for c in COMP}
    df["score_fixed"]=sum(FIXED[c]*df[c] for c in COMP)

    dyn=[]
    for i,t in enumerate(dates):
        win=dates[max(0,i-ROLL):i]
        if len(win)<10: w=FIXED
        else:
            icir={}
            for c in COMP:
                v=[cic[c][d] for d in win if d in cic[c]]
                icir[c]=max(0.0,np.mean(v)/np.std(v)) if len(v)>=5 and np.std(v)>1e-9 else 0.0
            tot=sum(icir.values())
            w={c:icir[c]/tot for c in COMP} if tot>1e-9 else FIXED
        g=df[df.date==t]
        dyn.append(pd.Series(sum(w[c]*g[c] for c in COMP),index=g.index))
    df["score_dyn"]=pd.concat(dyn).sort_index()

    warm=set(dates[ROLL:])
    oos=df[df.date.isin(warm)]
    print(f"\n=== 全市场面板 固定 vs 动态调权 (composite vs ret5) ===")
    rows=[]
    for lab,d in [("全期",df),(f"动态生效期(>{ROLL}日)",oos)]:
        fic,ficir=comp_icir(d,"score_fixed"); dic,dicir=comp_icir(d,"score_dyn")
        rows.append({"期":lab,"日":d.date.nunique(),
                     "固定RankIC":fic,"固定ICIR":ficir,"动态RankIC":dic,"动态ICIR":dicir,
                     "ΔIC":round((dic or 0)-(fic or 0),4),"ΔICIR":round((dicir or 0)-(ficir or 0),3)})
    rep=pd.DataFrame(rows)
    pd.set_option("display.unicode.east_asian_width",True)
    print(rep.to_string(index=False))
    v = "动态调权在全截面胜出 → P1b 翻正，值得生产化" if rows[-1]["ΔIC"]>0.002 \
        else ("动态≈固定(Δ在噪声内) → 5因子动态调权无显著增量" if abs(rows[-1]["ΔIC"])<=0.002 \
              else "动态更差 → 固定权重已最优")
    print(f"\n裁决：{v}")
    (BASE/"output"/"exp_dynamic_weight_fullmkt.md").write_text(
        "# P1b 全市场面板 固定 vs 动态调权\n\n"+rep.to_markdown(index=False)+f"\n\n裁决：{v}\n",encoding="utf-8")


if __name__=="__main__":
    main()
