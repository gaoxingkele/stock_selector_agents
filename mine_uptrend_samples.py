#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1h K线 MA5 上拐 + 持续上涨 正样本挖掘脚本

正样本定义：
  - 起点：MA5(1h) 上拐 (MA5[t] > MA5[t-1] 且 MA5[t-1] <= MA5[t-2])
  - 持续：段内 MA5 不连续 3 根向下（中间走平允许）
  - 风控：买点回撤 >= -3%（任意 bar close vs entry close）
  - 终止：MA5 连续 3 根向下，取局部 MA5 高点为段终点
  - 入选条件：段长 >= 7 根 1h + 累计涨幅 >= 15%

输出：
  output/uptrend_samples/
    universe.parquet         排除 ST（含历史）后的股票池
    hourly/<ts_code>.parquet 每股 1h 缓存
    samples.parquet          正样本明细
    samples_with_ctx.parquet 段起点 PE/市值/基金持仓快照
    report.md                分布统计

用法：
  python mine_uptrend_samples.py --stage universe
  python mine_uptrend_samples.py --stage fetch [--limit N]
  python mine_uptrend_samples.py --stage detect
  python mine_uptrend_samples.py --stage context
  python mine_uptrend_samples.py --stage report
  python mine_uptrend_samples.py --stage all
"""
import argparse
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

# proxy off + encoding
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
    os.environ.pop(k, None)
os.environ['NO_PROXY'] = '*'
try: sys.stdout.reconfigure(encoding='utf-8')
except Exception: pass

import pandas as pd
import numpy as np
import tushare as ts
from config import load_config

# ─── paths & config ────────────────────────────────────────────────
BASE = Path(__file__).parent
OUT = BASE / "output" / "uptrend_samples"
HOURLY_DIR = OUT / "hourly"
UNIVERSE_PATH = OUT / "universe.parquet"
SAMPLES_PATH = OUT / "samples.parquet"
SAMPLES_CTX_PATH = OUT / "samples_with_ctx.parquet"
REPORT_PATH = OUT / "report.md"
OUT.mkdir(parents=True, exist_ok=True)
HOURLY_DIR.mkdir(parents=True, exist_ok=True)

cfg = load_config()
if not cfg.tushare_token:
    print("[FATAL] TUSHARE_TOKEN 未配置"); sys.exit(1)
ts.set_token(cfg.tushare_token)
pro = ts.pro_api()

# 检测参数
MIN_BARS = 7
MIN_GAIN_PCT = 15.0
MAX_DD_PCT = -3.0
MA_WINDOW = 5
MAX_CONSEC_MA_DOWN = 3   # 连续 N 根 MA5 向下视为终止

# 数据范围：近 2 年（结束于今天）
END_DATE = datetime.now()
START_DATE = END_DATE - timedelta(days=730)


# ═══════════════════════════════════════════════════════════════════
# Stage 1: 构建股票池
# ═══════════════════════════════════════════════════════════════════
def stage_universe(force: bool = False) -> pd.DataFrame:
    if UNIVERSE_PATH.exists() and not force:
        df = pd.read_parquet(UNIVERSE_PATH)
        print(f"[universe] 从缓存读取 {len(df)} 只")
        return df

    print("[universe] 拉当前在市...")
    basic = pro.stock_basic(exchange='', list_status='L',
                            fields='ts_code,symbol,name,area,industry,market,list_date')
    print(f"[universe] 当前在市 {len(basic)} 只")

    # 排除当前 ST/*ST/退市
    mask_st_now = basic['name'].str.contains('ST', na=False)
    print(f"[universe] 当前名含 ST: {mask_st_now.sum()} 只 → 剔除")
    basic = basic[~mask_st_now].copy()

    # 排除历史曾用名含 ST
    print("[universe] 拉历史曾用名 (namechange)...")
    all_nc_rows = []
    # namechange 全量拉，分段防 timeout
    for attempt in range(3):
        try:
            nc = pro.namechange(fields='ts_code,name,start_date,end_date,change_reason')
            if nc is not None and len(nc):
                all_nc_rows.append(nc)
            break
        except Exception as e:
            if attempt < 2:
                print(f"[universe] namechange 重试 {attempt+1}: {e}")
                time.sleep(2)
            else:
                print(f"[universe] namechange 失败: {e}，跳过历史 ST 过滤")
    if all_nc_rows:
        nc_all = pd.concat(all_nc_rows, ignore_index=True)
        ever_st = set(nc_all[nc_all['name'].str.contains('ST', na=False)]['ts_code'].unique())
        before = len(basic)
        basic = basic[~basic['ts_code'].isin(ever_st)].copy()
        print(f"[universe] 历史曾 ST: {len(ever_st)} 只 → 剔除后 {len(basic)} (减 {before-len(basic)})")

    basic.to_parquet(UNIVERSE_PATH, index=False)
    print(f"[universe] 保存 → {UNIVERSE_PATH} ({len(basic)} 只)")
    return basic


# ═══════════════════════════════════════════════════════════════════
# Stage 2: 拉 1h 数据
# ═══════════════════════════════════════════════════════════════════
def _hourly_path(ts_code: str) -> Path:
    return HOURLY_DIR / f"{ts_code.replace('.', '_')}.parquet"


def fetch_hourly(ts_code: str, start: datetime, end: datetime,
                 force: bool = False, max_retries: int = 3) -> pd.DataFrame | None:
    fp = _hourly_path(ts_code)
    if fp.exists() and not force:
        try:
            return pd.read_parquet(fp)
        except Exception:
            fp.unlink(missing_ok=True)

    s = start.strftime("%Y-%m-%d %H:%M:%S")
    e = end.strftime("%Y-%m-%d %H:%M:%S")
    for attempt in range(max_retries):
        try:
            df = pro.stk_mins(ts_code=ts_code, freq='60min',
                              start_date=s, end_date=e)
            if df is None or df.empty:
                # 空数据也缓存（标记已尝试），避免重复重试
                pd.DataFrame(columns=['ts_code','trade_time','open','high','low','close','vol','amount']).to_parquet(fp, index=False)
                return None
            df = df.sort_values('trade_time').reset_index(drop=True)
            df.to_parquet(fp, index=False)
            return df
        except Exception as ex:
            if attempt < max_retries - 1:
                time.sleep(1.0 + attempt)
            else:
                print(f"  [fetch_hourly] {ts_code} 失败: {ex}")
                return None
    return None


def stage_fetch(limit: int = 0, sleep_per_call: float = 0.15):
    universe = stage_universe()
    codes = universe['ts_code'].tolist()
    if limit > 0:
        codes = codes[:limit]
        print(f"[fetch] limit={limit}")
    print(f"[fetch] 共 {len(codes)} 只，开始拉取...")
    print(f"[fetch] 时间范围 {START_DATE.strftime('%Y-%m-%d')} ~ {END_DATE.strftime('%Y-%m-%d')}")
    t0 = time.time()
    ok = skip = fail = 0
    for i, code in enumerate(codes, 1):
        fp = _hourly_path(code)
        if fp.exists():
            skip += 1
        else:
            df = fetch_hourly(code, START_DATE, END_DATE)
            if df is not None and len(df) > 30:
                ok += 1
            else:
                fail += 1
            time.sleep(sleep_per_call)
        if i % 100 == 0 or i == len(codes):
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(codes) - i) / rate if rate > 0 else 0
            print(f"  [{i}/{len(codes)}] ok={ok} skip={skip} fail={fail}  {rate:.1f}/s  ETA {eta/60:.1f}min")
    print(f"[fetch] 完成 ok={ok} skip={skip} fail={fail}")


# ═══════════════════════════════════════════════════════════════════
# Stage 3: 正样本检测
# ═══════════════════════════════════════════════════════════════════
def detect_segments(df_1h: pd.DataFrame, ts_code: str) -> list:
    if df_1h is None or len(df_1h) < MA_WINDOW + MIN_BARS + 5:
        return []

    df = df_1h.copy()
    df['ma'] = df['close'].rolling(MA_WINDOW).mean()
    df = df.dropna(subset=['ma']).reset_index(drop=True)
    if len(df) < MIN_BARS + 5:
        return []

    samples = []
    n = len(df)
    i = 2
    while i < n - MIN_BARS:
        # MA5 上拐: ma[i] > ma[i-1] 且 ma[i-1] <= ma[i-2]
        if not (df.loc[i, 'ma'] > df.loc[i-1, 'ma'] and df.loc[i-1, 'ma'] <= df.loc[i-2, 'ma']):
            i += 1
            continue

        entry_idx = i
        entry_close = df.loc[i, 'close']
        j = i
        consec_down = 0
        terminated = False
        failed_by_dd = False
        end_idx = None

        while j < n - 1:
            j += 1
            cur_close = df.loc[j, 'close']
            cur_ma = df.loc[j, 'ma']
            prev_ma = df.loc[j-1, 'ma']

            # 买点回撤检查
            dd_pct = (cur_close - entry_close) / entry_close * 100
            if dd_pct < MAX_DD_PCT:
                failed_by_dd = True
                terminated = True
                break

            # MA5 走势
            if cur_ma < prev_ma:
                consec_down += 1
            else:
                consec_down = 0
            if consec_down >= MAX_CONSEC_MA_DOWN:
                end_idx = j - consec_down
                terminated = True
                break

        if not terminated:
            end_idx = n - 1   # 数据末尾

        if failed_by_dd:
            i += 1
            continue

        if end_idx is None or end_idx <= entry_idx:
            i += 1
            continue

        seg_len = end_idx - entry_idx + 1
        end_close = df.loc[end_idx, 'close']
        gain_pct = (end_close - entry_close) / entry_close * 100
        if seg_len >= MIN_BARS and gain_pct >= MIN_GAIN_PCT:
            # 段内最高 close + 最大回撤（diagnostic）
            seg_closes = df.loc[entry_idx:end_idx, 'close']
            max_close = seg_closes.max()
            running_max = seg_closes.cummax()
            dd_series = (seg_closes - running_max) / running_max * 100
            max_intra_dd = float(dd_series.min())

            samples.append({
                'ts_code': ts_code,
                'entry_time': df.loc[entry_idx, 'trade_time'],
                'exit_time': df.loc[end_idx, 'trade_time'],
                'entry_close': float(entry_close),
                'exit_close': float(end_close),
                'max_close_in_seg': float(max_close),
                'bars': int(seg_len),
                'gain_pct': round(float(gain_pct), 2),
                'max_intra_dd_pct': round(max_intra_dd, 2),
            })
            i = end_idx + 1  # 跳到段末后继续
        else:
            i = entry_idx + 1
    return samples


def stage_detect():
    universe = stage_universe()
    codes = universe['ts_code'].tolist()
    print(f"[detect] 扫描 {len(codes)} 只...")
    all_samples = []
    t0 = time.time()
    n_scanned = 0
    n_with_data = 0
    for i, code in enumerate(codes, 1):
        fp = _hourly_path(code)
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
        except Exception:
            continue
        if df is None or df.empty:
            continue
        n_scanned += 1
        n_with_data += 1
        segs = detect_segments(df, code)
        all_samples.extend(segs)
        if i % 500 == 0 or i == len(codes):
            elapsed = time.time() - t0
            print(f"  [{i}/{len(codes)}] scanned={n_scanned} samples={len(all_samples)}  {elapsed:.1f}s")

    samples_df = pd.DataFrame(all_samples)
    samples_df.to_parquet(SAMPLES_PATH, index=False)
    print(f"[detect] 共 {len(samples_df)} 个正样本 → {SAMPLES_PATH}")
    print(f"[detect] 涉及 {samples_df['ts_code'].nunique() if len(samples_df) else 0} 只股票")


# ═══════════════════════════════════════════════════════════════════
# Stage 4: 段起点特征快照
# ═══════════════════════════════════════════════════════════════════
def stage_context():
    from fundamentals_cache import get_basic_at_date

    if not SAMPLES_PATH.exists():
        print("[context] samples 未生成，先跑 detect"); return
    samples = pd.read_parquet(SAMPLES_PATH)
    if len(samples) == 0:
        print("[context] 无样本"); return

    print(f"[context] 处理 {len(samples)} 个样本...")
    # entry_time 是字符串 'YYYY-MM-DD HH:MM:SS' 或 datetime；统一取日期部分
    samples['entry_date'] = pd.to_datetime(samples['entry_time']).dt.strftime('%Y%m%d')
    unique_dates = sorted(samples['entry_date'].unique())
    print(f"[context] 涉及 {len(unique_dates)} 个交易日")

    # daily_basic per date
    pe_map = {}     # (date, ts_code) -> {pe, total_mv, circ_mv}
    for i, d in enumerate(unique_dates, 1):
        df = get_basic_at_date(d)
        if df is None or df.empty:
            continue
        for _, r in df.iterrows():
            pe_map[(d, r['ts_code'])] = {
                'pe': r.get('pe'),
                'pe_ttm': r.get('pe_ttm'),
                'total_mv': r.get('total_mv'),   # 万元
                'circ_mv': r.get('circ_mv'),     # 万元
            }
        if i % 50 == 0 or i == len(unique_dates):
            print(f"  [{i}/{len(unique_dates)}] daily_basic loaded")

    # 基金/ETF 持仓快照：按段起点之前最近的季度末
    fund_count = _load_fund_holdings(samples)

    # join
    rows = []
    for _, s in samples.iterrows():
        key = (s['entry_date'], s['ts_code'])
        ctx = pe_map.get(key, {})
        fund_n = fund_count.get(s['ts_code'], {}).get(_latest_qend_before(s['entry_date']), {}).get('n_funds', 0)
        rows.append({
            **s.to_dict(),
            'pe': ctx.get('pe'),
            'pe_ttm': ctx.get('pe_ttm'),
            'total_mv_wan': ctx.get('total_mv'),
            'circ_mv_wan': ctx.get('circ_mv'),
            'n_funds_holding': fund_n,
        })
    out = pd.DataFrame(rows)
    out.to_parquet(SAMPLES_CTX_PATH, index=False)
    print(f"[context] 保存 → {SAMPLES_CTX_PATH}")


def _latest_qend_before(date_str: str) -> str:
    """返回 entry_date 之前最近一期已披露完毕的季报截止日（约 1.5 个月延后）"""
    dt = datetime.strptime(date_str, '%Y%m%d')
    # 假设季报披露后 60 天可用
    avail_dt = dt - timedelta(days=60)
    y, m = avail_dt.year, avail_dt.month
    # 找最近的 0331/0630/0930/1231
    if m >= 12:   q_end = f"{y}0930"
    elif m >= 9:  q_end = f"{y}0630"
    elif m >= 6:  q_end = f"{y}0331"
    elif m >= 3:  q_end = f"{y-1}1231"
    else:         q_end = f"{y-1}0930"
    return q_end


def _fetch_fund_portfolio_quarter(qend: str, page_size: int = 8000,
                                   sleep_per_page: float = 0.3) -> pd.DataFrame | None:
    """
    单季度全量拉 fund_portfolio (period 单参数 + offset 分页)。
    缓存到 output/uptrend_samples/fund_portfolio_<qend>.parquet。
    """
    cache_fp = OUT / f"fund_portfolio_{qend}.parquet"
    if cache_fp.exists():
        try:
            df = pd.read_parquet(cache_fp)
            if len(df) > 0:
                return df
        except Exception:
            cache_fp.unlink(missing_ok=True)

    print(f"  [fund] 拉 {qend} 全量持仓 (分页 size={page_size})...")
    all_pages = []
    offset = 0
    while True:
        for attempt in range(3):
            try:
                page = pro.fund_portfolio(period=qend, offset=offset, limit=page_size)
                break
            except Exception as e:
                if attempt < 2:
                    print(f"    offset={offset} 重试 {attempt+1}: {e}")
                    time.sleep(2)
                else:
                    print(f"    offset={offset} 失败: {e}")
                    page = None
        if page is None or len(page) == 0:
            break
        all_pages.append(page)
        if len(page) < page_size:
            break
        offset += page_size
        time.sleep(sleep_per_page)
    if not all_pages:
        return None
    df = pd.concat(all_pages, ignore_index=True)
    df.to_parquet(cache_fp, index=False)
    print(f"    rows={len(df)} unique_funds={df['ts_code'].nunique()} unique_stocks={df['symbol'].nunique()}")
    return df


def _load_fund_holdings(samples: pd.DataFrame) -> dict:
    """
    返回 {ts_code: {qend: n_funds}}
    n_funds = 该股票（按 symbol 反查后映射到 .SH/.SZ/.BJ）被多少只独立基金持有
    """
    qends_needed = sorted(set(_latest_qend_before(d) for d in samples['entry_date'].unique()))
    print(f"[context] 基金持仓涉及季度: {qends_needed}")

    result = {}
    for qe in qends_needed:
        df = _fetch_fund_portfolio_quarter(qe)
        if df is None or df.empty:
            continue
        # 同一基金同一季可能多次披露 (季报/年报)，去重
        # 'ts_code' = 基金代码, 'symbol' = 持仓股票 6 位代码
        unique_holdings = df[['ts_code', 'symbol']].drop_duplicates()
        unique_holdings['ts_code_inferred'] = unique_holdings['symbol'].apply(_symbol_to_ts_code)
        grp = unique_holdings.groupby('ts_code_inferred').agg(
            n_funds=('ts_code', 'nunique')
        ).reset_index()
        for _, r in grp.iterrows():
            result.setdefault(r['ts_code_inferred'], {})[qe] = {'n_funds': int(r['n_funds'])}
    return result


def _symbol_to_ts_code(sym: str) -> str:
    """tushare fund_portfolio.symbol → ts_code (.SH/.SZ/.BJ)
    Tushare 返回的 symbol 已带后缀（如 '002249.SZ' / '0981.HK'）；仅当传入纯 6 位时才补后缀。
    港股 .HK / 美股 / 新三板 .NQ 不在我们 A 股 universe 内，直接原样返回（join 自然 miss）。
    """
    if sym is None: return ''
    s = str(sym).strip()
    if '.' in s:
        return s  # 已带后缀，直接返回
    s = s.zfill(6)
    if s.startswith(('600','601','603','605','688','689','900')): return f"{s}.SH"
    if s.startswith(('000','001','002','003','004','300','301')): return f"{s}.SZ"
    if s.startswith(('43','83','87','88','82','920')): return f"{s}.BJ"
    return f"{s}.SZ"


# ═══════════════════════════════════════════════════════════════════
# Stage 5: 分布报告
# ═══════════════════════════════════════════════════════════════════
def stage_report():
    if not SAMPLES_CTX_PATH.exists():
        print("[report] samples_with_ctx 未生成"); return
    df = pd.read_parquet(SAMPLES_CTX_PATH)
    n = len(df)
    if n == 0:
        print("[report] 无样本"); return

    lines = [
        f"# 1h MA5 上拐 持续上涨 正样本统计",
        "",
        f"- 数据范围: {START_DATE.strftime('%Y-%m-%d')} ~ {END_DATE.strftime('%Y-%m-%d')}",
        f"- 入选条件: MA5 上拐起点 + 段长 ≥ {MIN_BARS} 根 + 涨幅 ≥ {MIN_GAIN_PCT}% + 买点回撤 ≥ {MAX_DD_PCT}%",
        f"- **正样本总数: {n}**",
        f"- 涉及股票数: {df['ts_code'].nunique()}",
        f"- 平均段长: {df['bars'].mean():.1f} 根 / 中位 {df['bars'].median():.0f}",
        f"- 平均涨幅: {df['gain_pct'].mean():.2f}% / 中位 {df['gain_pct'].median():.2f}%",
        f"- 段内最大回撤中位: {df['max_intra_dd_pct'].median():.2f}%",
        "",
        "## 涨幅分布",
        "",
        "| 涨幅区间 | 样本数 | 占比 |",
        "|---|---|---|",
    ]
    gain_bins = [(15,20),(20,30),(30,50),(50,100),(100,1e9)]
    for lo, hi in gain_bins:
        m = (df['gain_pct'] >= lo) & (df['gain_pct'] < hi)
        c = int(m.sum())
        tag = f"{lo}-{hi}%" if hi < 1e9 else f">={lo}%"
        lines.append(f"| {tag} | {c} | {c/n*100:.1f}% |")

    lines += ["", "## 段长分布 (1h 根数)", "", "| 段长 | 样本数 | 占比 |", "|---|---|---|"]
    bar_bins = [(7,10),(10,15),(15,20),(20,30),(30,1e9)]
    for lo, hi in bar_bins:
        m = (df['bars'] >= lo) & (df['bars'] < hi)
        c = int(m.sum())
        tag = f"{lo}-{hi}" if hi < 1e9 else f">={lo}"
        lines.append(f"| {tag} | {c} | {c/n*100:.1f}% |")

    # PE 分布（用 pe_ttm，缺失时用 pe）
    df['pe_use'] = df['pe_ttm'].where(df['pe_ttm'].notna(), df['pe'])
    n_pe = df['pe_use'].notna().sum()
    lines += ["", f"## PE_TTM 分布 (有数据 {n_pe}/{n} = {n_pe/n*100:.1f}%)", "",
              "| PE 区间 | 样本数 | 占比(全样本) |", "|---|---|---|"]
    pe_bins = [(-1e9, 0, '亏损<=0'),(0, 15, '0-15'),(15, 30, '15-30'),(30, 50, '30-50'),
               (50, 100, '50-100'),(100, 1e9, '>=100')]
    for lo, hi, tag in pe_bins:
        m = (df['pe_use'] >= lo) & (df['pe_use'] < hi)
        c = int(m.sum())
        lines.append(f"| {tag} | {c} | {c/n*100:.1f}% |")

    # 总市值（亿元 = 万元 / 10000）
    df['mv_yi'] = df['total_mv_wan'] / 10000.0
    n_mv = df['mv_yi'].notna().sum()
    lines += ["", f"## 总市值 分布 (有数据 {n_mv}/{n})", "",
              "| 区间(亿) | 样本数 | 占比(全样本) |", "|---|---|---|"]
    mv_bins = [(0, 30, '<30'),(30, 50, '30-50'),(50, 100, '50-100'),
               (100, 300, '100-300'),(300, 1000, '300-1000'),(1000, 1e9, '>=1000')]
    for lo, hi, tag in mv_bins:
        m = (df['mv_yi'] >= lo) & (df['mv_yi'] < hi)
        c = int(m.sum())
        lines.append(f"| {tag} | {c} | {c/n*100:.1f}% |")

    # 基金持仓
    n_fund = (df['n_funds_holding'] > 0).sum()
    lines += ["", f"## 基金持仓数 分布 (有持仓 {n_fund}/{n} = {n_fund/n*100:.1f}%)", "",
              "| 持仓基金数 | 样本数 | 占比(全样本) |", "|---|---|---|"]
    fb = [(0,1,'0(无)'),(1,5,'1-4'),(5,20,'5-19'),(20,50,'20-49'),(50,200,'50-199'),(200,1e9,'>=200')]
    for lo, hi, tag in fb:
        m = (df['n_funds_holding'] >= lo) & (df['n_funds_holding'] < hi)
        c = int(m.sum())
        lines.append(f"| {tag} | {c} | {c/n*100:.1f}% |")

    REPORT_PATH.write_text('\n'.join(lines), encoding='utf-8')
    print(f"[report] 保存 → {REPORT_PATH}")
    print('\n'.join(lines))


# ═══════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['universe','fetch','detect','context','report','all'], default='all')
    ap.add_argument('--limit', type=int, default=0, help='fetch 阶段限定股票数（调试用）')
    ap.add_argument('--force', action='store_true', help='强制重跑（不读缓存）')
    args = ap.parse_args()

    if args.stage in ('universe','all'):
        stage_universe(force=args.force)
    if args.stage in ('fetch','all'):
        stage_fetch(limit=args.limit)
    if args.stage in ('detect','all'):
        stage_detect()
    if args.stage in ('context','all'):
        stage_context()
    if args.stage in ('report','all'):
        stage_report()


if __name__ == '__main__':
    main()
