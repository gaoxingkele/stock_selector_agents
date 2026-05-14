# L2 / L5 / L6 因子层级补完 — 报告

**日期**: 2026-05-07
**触发**: factor_health_report_20260504 标记 L2/L5/L6 三层为"❌ 0 因子"
**新增脚本**: `add_factor_layers.py`
**新增报告**: `factor_health_report_20260507.md`

---

## 1. 新增因子（7 个，覆盖 L2/L5/L6）

| 层级 | 因子 | 计算 |
|---|---|---|
| L2 Tail Risk | `tail_left_5pct_60d` | 过去 60 日日收益 5% 分位数 |
| L2 | `max_dd_60d` | 过去 60 日最大回撤 |
| L2 | `downside_vol_20d` | 过去 20 日仅负收益的标准差（年化） |
| L5 Multi-Scale | `vol_ratio_5_20d` | 5 日波动率 / 20 日波动率 |
| L5 | `hurst_60d` | Hurst 指数（R/S 法多 lag 估计） |
| L6 Stability | `vol_z_60d` | 当前 5 日波动率 vs 60 日均值 z-score |
| L6 | `sign_entropy_20d` | 20 日收益符号熵（0=趋势, 1=随机） |

数据：60 天 × 6251 cell 全覆盖（2313 只代码全部加载成功）。

## 2. 关键发现 — L2 完胜其他层

T+5 RankICIR 排名：

| Rank | 因子 | 层级 | RankICIR |
|---|---|---|---:|
| 1 | **tail_left_5pct_60d** | **L2 (新)** | **+0.691** ⭐ |
| 2 | qlib_wvma | L3 | +0.569 |
| 3 | **max_dd_60d** | **L2 (新)** | **+0.494** ⭐ |
| 4 | monthly_kdj_d | L1 | +0.223 |
| 5 | monthly_kdj_k | L1 | +0.176 |
| 6 | **sign_entropy_20d** | **L6 (新)** | **+0.173** |
| 7 | trendline_score | L7 | +0.158 |

**L2 全部 3 个因子都进了显著区** (RankICIR 绝对值 > 0.3)：
- `tail_left_5pct_60d` +0.691（正向，越接近 0 越好——左尾越浅越好）
- `max_dd_60d` +0.494（正向，越接近 0 越好——回撤越浅越好）
- `downside_vol_20d` -0.567（反向，下行波动越小越好）

## 3. 跨 horizon 稳定性

`tail_left_5pct_60d` **跨所有 horizon 都强**：

| horizon | RankIC | RankICIR |
|---|---:|---:|
| T+3 | +0.098 | +0.400 |
| T+5 | **+0.128** | **+0.691** |
| T+10 | +0.134 | +0.633 |
| T+20 | +0.117 | +0.602 |

这是少数在 T+3~T+20 全部 horizon 都保持 RankICIR > 0.4 的因子，**stability 远超 v8 用的 wvma**（T+20 wvma 衰减到 +0.379）。

## 4. L5/L6 表现一般

- **L5 Multi-Scale**:
  - hurst_60d -0.421（反向，趋势性高反而表现差，暗示均值回归市场）
  - vol_ratio_5_20d +0.054（弱）
- **L6 Stability**:
  - sign_entropy_20d +0.173（轻微正向，涨跌越均匀越好）
  - vol_z_60d -0.027（几乎无效）

L5/L6 因子价值远低于 L2，但**填上了"覆盖审计"的红格子**。

## 5. 因子相关性

Top 8 矩阵：
- `tail_left_5pct_60d` vs `max_dd_60d`: ρ=**0.77**（强相关 — 都是"过去多惨"的代理）
- `tail_left_5pct_60d` vs `qlib_wvma`: ρ=**0.27**（互补）
- `tail_left_5pct_60d` vs `pattern_score`: ρ=**0.20**（轻度互补）

**实战含义**：用 tail_left + wvma + pattern 组合可保留低相关性互补；tail_left + max_dd 重复度高，留 1 个即可。

## 6. 下一步候选（待用户拍板）

### 6.1 v10 因子组设计候选

基于"诊断驱动手工设计"路线（v8 教训：尊重经济可解释性）：

```
v10 = 0.40 × tail_left_5pct_60d_norm
    + 0.25 × qlib_wvma_norm
    + 0.15 × max_dd_60d_norm
    + 0.10 × 反向因子合成 (slope/klen 取负)
    + 0.10 × quant_score_v6 (兜底)
```

但 **必须像 v8 一样先长样本（146 天）验证再上生产**——v8 在 60 天显示 +8.58pp，长样本只剩 +0.53pp。

### 6.2 风控用法

L2 因子天然适合做硬过滤：
- `max_dd_60d < -25%` 直接排除（崩盘股不给上车）
- `downside_vol_20d > 60%` 直接降权（高下行波动股票）

可考虑作为 `data_engine.py::L1_quant_filter` 的预筛硬条件。

### 6.3 长样本验证脚本

类比 v8 验证流程，扩展 `historical_backtest.py` 增加 `--factor-set v10`，复用 `--dates-from v6` 跑 146 天。

## 7. 待办

- [ ] 在 v6 main 146 天集上验证 v10 候选（先确认非 sample bias 再考虑生产）
- [ ] 把 `tail_left_5pct_60d` / `max_dd_60d` 接入 `data_engine.py::L1_quant_filter` 作为风控软过滤
- [ ] 测试 v10 候选在反弹期 vs 下跌期的稳定性（v8 教训：反弹期独胜）
