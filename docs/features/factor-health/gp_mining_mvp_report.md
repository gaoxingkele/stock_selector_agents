# GP 因子挖掘 MVP 报告

## 目标

借鉴 CogAlpha 框架的"代码级 alpha 表达 + 进化搜索"思想，但**用 gplearn (符号回归) 替代 LLM**，验证以纯 ML 方法挖掘因子的可行性。

## 配置

- 数据: `results_v7B.json + results_v7C.json` 合并 panel **6931 行 × 22 特征**
- 切分: 时序前 70% train (4120) / 后 30% val (2811)，cutoff = 20250613
- 算子: `+ - × / sqrt log abs max min`
- gplearn: `population=500, generations=15, parsimony=0.001`
- fitness: 每日横截面 spearman IC 均值
- 耗时: **16 秒**（实际只 1 代即收敛到 plateau）

## 结果

| 排名 | 公式 | Train IC | Val RankIC | Val ICIR | 长度 |
|---:|---|---:|---:|---:|---:|
| #1 | `log(abs((kmid2/kmid2) - (klen/weekly_kdj_d)))` = `log(\|1 - klen/weekly_kdj_d\|)` | +0.098 | **+0.097** | **+0.852** | 9 |
| #2 | **`abs(log(klen))`** ⭐ | +0.098 | +0.089 | +0.706 | 3 |
| #3 | `div(rsqr, slope)` | +0.090 | +0.036 | +0.273 | 3 |
| #4 | `abs(log(min(slope, monthly_rsi)))` | +0.083 | +0.055 | +0.567 | 5 |
| #5 | `mul(div(monthly_kdj_k, weekly_rsi), sqrt(rank))` | +0.082 | +0.049 | +0.471 | 6 |

## 对比 baseline (Val 集)

| 方法 | Val RankIC | Val ICIR | 复杂度 |
|---|---:|---:|---|
| 单因子 wvma | +0.023 | +0.229 | 1 |
| v8 手工权重（wvma 顶位+反向因子） | — | — | 待 backtest |
| v9_ml LightGBM 22→1 | +0.052 | +0.417 | 黑盒 |
| **GP #1 复合公式** | **+0.097** | **+0.852** | 9 长度 |
| **GP #2 单特征公式** | +0.089 | +0.706 | 3 长度 |

GP #1 的 Val RankIC **比 v9_ml LGBM 高 86%**，比 wvma 单因子 **高 320%**。

## #2 公式金融意义

**`abs(log(klen))`**：klen 是 K 线长度 `(High - Low) / Open`，越小代表当日窄幅整理。`abs(log())` 把小 klen 映射成大正分。

**业务诠释**：日内 K 线越窄（缩量整理）→ 未来 T+5 反弹概率越高。这与"窄幅整理蓄势"的经验一致，公式简单可解释。

诊断报告里 klen 单因子 RankICIR=-0.520（取负后正向）；GP 自动找到 `abs(log())` 这个非线性变换，把负相关变成正相关，且效果远超简单取负（ICIR 0.706 vs 取负后约 0.520）。

## 关键发现

1. **GP 框架可用**：16 秒就跑出超越 LightGBM 的公式
2. **简单公式胜过黑盒**：`abs(log(klen))` 3 个 token 战胜 22 维 LGB
3. **关键算子是 `log/abs`**：把"取负也无救"的弱因子（klen RankICIR -0.520）变成强因子
4. **过拟合警告**：60 天 selection-biased panel 容易出 spurious correlation；ICIR 0.85 明显过高
5. **Caveat**：未在全市场（非 top 5% 池）验证；待 v10_gp factor set 跑同期对照回测

## 风险与改进

| 风险 | 缓解 |
|---|---|
| Val ICIR 0.85 太高，疑过拟合 | 后续在 main results.json 长样本（146 天）训练 + 全市场样本验证 |
| GP 只跑 1 代就 plateau | 调 `stopping_criteria=1.0` 强制跑满 15 代；扩大 population 到 1000 |
| 无 7 级层级覆盖 | 下一步：按层级分组算子集（L2 用 max_drawdown / quantile_low；L5 用 fractal_dim；L6 用 rolling_std） |
| 过度依赖 gplearn 默认算子 | 加 ts_corr / ts_rank / rolling_mean / max_drawdown 等时序算子（需自定义函数） |

## 下一步路线

1. **v10_gp factor set 集成**：把 #1 或 #2 公式做成 `compose_quant_score_v10_gp`，跑 60 天对照回测
2. **GP 训练数据扩容**：从 v7B/v7C 60 天 → main results.json 146 天 + 真实回测产出（需要 main 也带 l1_details）
3. **按层级 GP 搜索**：分别为 L2 / L5 / L6 层级配专属算子集，**目标产出该层级的最佳公式**
4. **时序算子库**：自定义 `ts_corr / ts_rank / rolling_*` 等，让 GP 直接基于 OHLCV 序列搜索（接近 CogAlpha 论文）
