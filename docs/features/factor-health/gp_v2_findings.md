# GP v2 因子挖掘结果与教训

## 执行总览

GP v2 修了 v1 的 stopping_criteria=0.0 立即停止 bug，跑满代数（ALL 25 代 / 各层级 20 代），加了 4 个新算子（neg/sq/inv/tanh），耗时 ~30 分钟。

## 全局 Top 5（按 Val ICIR）

| 层级 | 公式 | 长度 | Train IC | Val RankIC | Val ICIR |
|---|---|---:|---:|---:|---:|
| L4 | `slope × (-1/rsqr)` | 5 | +0.143 | +0.063 | **+0.688** |
| L7 | `-klen - kmid` | 4 | +0.119 | +0.070 | **+0.483** |
| ALL | `monthly_rsi × log(tanh(monthly_rsi))` | 5 | **+0.243** | +0.000 | **+0.000** ⚠️ |
| L1 | `log(tanh(monthly_kdj_d))` | 3 | +0.199 | +0.000 | **+0.000** ⚠️ |
| L3 | `abs(log(tanh(wvma - mfi)))` | 6 | +0.223 | +0.000 | **+0.000** ⚠️ |

## 重大教训：跑满代数 → 严重过拟合

**3/5 个层级 (ALL/L1/L3) 完全过拟合**：Train IC 飙到 +0.20~+0.24，但 Val ICIR=0。说明 GP 抓住了 60 天 selection-biased 池里的 spurious patterns，validation 集上完全失效。

对比 v1（只跑 1 代就 plateau）：
| 来源 | 代数 | 公式 | Val ICIR |
|---|---:|---|---:|
| **GP v1 #2** | **1** | **`abs(log(klen))`** | **+0.706** |
| GP v1 #1 | 1 | `log(\|1 - klen/weekly_kdj_d\|)` | +0.852 (可能仍过拟合) |
| GP v2 [L4] | 20 | `slope × (-1/rsqr)` | +0.688 |
| GP v2 [L7] | 4 | `-klen - kmid` | +0.483 |
| GP v2 [ALL/L1/L3] | 20-25 | (深嵌套 tanh/log) | **0.000** |

**关键洞察**：在 60 天小 panel 上，**短公式 + 少代数** 比 **长公式 + 多代数** 更稳。GP v1 的"意外早停"反而是优势。论文 CogAlpha 用 13 年长样本可以跑满 24 代，我们 60 天必须 early stopping。

## 有金融意义的 GP 公式

### #1 L4: `slope × (-1/rsqr)` (Val ICIR=+0.688)
- **诠释**：slope 大（趋势强）但 rsqr 小（拟合差，即趋势不稳/震荡）→ 信号最强
- **逻辑**：假趋势 / 高波动期反转概率高，与"震荡市"经验一致
- **稳定性**：5 token 长度，简洁可解释

### #2 L7: `-klen - kmid` (Val ICIR=+0.483)
- **诠释**：klen（K 线长度）和 kmid（实体方向）都取负，与诊断结论完全一致
- **逻辑**：日内窄幅 + 阴线 → T+5 反弹概率高
- **稳定性**：4 token，最直观

### #3 GP v1: `abs(log(klen))` (Val ICIR=+0.706)
- **诠释**：klen 越小（窄幅）→ |log| 越大 → 因子值越高
- **逻辑**：与 #2 同源（都说窄幅好），但 v1 公式更简单更稳
- **稳定性**：3 token，**最优候选**

## 下次 GP 改进方向

1. **强制 early stopping**：监控 val IC，连续 5 代不升则停（gplearn 不原生支持，需自定义 callback）
2. **更小 population (200-300)**：减小搜索空间，迫使 GP 找简单公式
3. **更高 parsimony_coefficient (0.005-0.01)**：当前 0.0015 太宽容长公式
4. **跨随机种子稳定性测试**：跑 5 个种子，只保留所有种子都 Val ICIR > 0.3 的公式
5. **扩大数据集**：从 v7B+v7C 60 天扩到 main 146 天 + 全市场（不限 top 5%）
6. **时序算子**：加 `ts_corr / ts_rank / rolling_std` 等（需自定义 - 论文 CogAlpha 核心）

## v10_gp 候选

按稳定性 + 简洁度 + Val ICIR，**最佳 3 个候选**：
1. **`abs(log(klen))`** — v1 出品，3 token，ICIR +0.706
2. **`-klen - kmid`** — v2 L7，4 token，ICIR +0.483
3. **`slope × (-1/rsqr)`** — v2 L4，5 token，ICIR +0.688

下一步建议：把 #1 + #3 加权合成 `compose_quant_score_v10_gp`（避免单公式过拟合），跑 60 天对照 backtest。
