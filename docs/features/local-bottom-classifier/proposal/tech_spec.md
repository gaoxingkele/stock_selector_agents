# LBC 局部底分类器 — 完整技术规范

> 版本: v1
> 更新日期: 2026-04-24
> 项目位置: D:\aicoding\stock_selector_agents

---

## 一、问题定义

**目标**：用机器学习识别 A 股"**局部底部反转**"日——从该日次日开盘进场，未来 20 日内能获得 ≥12% 收益且不破 -5% 回撤。

**输入**：过去 15 个交易日 + 当日（共 16 天）的技术因子张量
**输出**：概率分 p ∈ [0, 1]，代表"今日是底部"的置信度

## 二、数据基础

### 2.1 股票池（Point-in-Time）

每个交易日重新计算，**严格禁止偷看未来估值**：

| 过滤项 | 条件 | 数据源 |
|---|---|---|
| 总市值 | [30 亿, 1000 亿] | tushare `daily_basic` 历史快照 |
| PE_TTM | (0, 60) | tushare `daily_basic` |
| 交易所 | 沪主板/深主板/中小板/创业板/科创板 | code 前缀 60/00/30/688 |
| 排除 | 北交所、ST、退市警示、停牌 | 名称前缀 + 日线数据 |

实盘每日有效池约 1,800 ~ 2,400 只。

### 2.2 训练样本（Label）

**双约束正样本定义**：

```
IS_LOCAL_MIN  = close[d] == min(close[d-5 .. d+5])       # 11日中心窗口最低收盘
FORWARD_OK    = (
    max_dd(d+1..d+20)  ≥ -5%                             # 盘中 DD 不破 -5%
    AND r5_peak  > +3%                                    # 5日内 max(close) > +3%
    AND r10_peak > +8%                                    # 10日内 max(close) > +8%
    AND r20_peak > +12%                                   # 20日内 max(close) > +12%
)

LABEL = IS_LOCAL_MIN AND FORWARD_OK
```

**关键解读**：
- **空间约束**: 该日收盘必须是前 5 日 + 当日 + 后 5 日总共 11 天里的**最低**
- **时间约束**: 从 d+1 开盘买入后，20 日内 **同时满足**上述 4 条
- **用未来函数**: label 计算允许看 d+20，仅用于给模型定目标，推理期永不偷看未来

### 2.3 训练集规模

| 维度 | 数值 |
|---:|---:|
| 股票池总样本 | 3,290 只 |
| 日期范围 | 2023-05 ~ 2026-03（36 个月）|
| 交易日数 | 693 |
| 总样本数 | **1,490,011** |
| 正样本数 | **26,006** |
| 正样本率 | **1.75%** |

## 三、特征工程

### 3.1 特征矩阵结构

```
X shape = (N, T, F)
  N = 1,490,011    # 样本数
  T = 16           # 15 日历史 + 当日 = 因果窗口
  F = 36           # 基础特征数
```

每个样本是一个 `(16, 36)` 的张量，代表某只股票在 cutoff 日的"过去 15 日 + 当日"技术画像。

### 3.2 36 个基础特征

| 族 | 特征 (个数) | 说明 |
|---|---|---|
| KBAR | kmid, klen, kmid2, kup, klow, ksft (6) | Qlib Alpha158 日内结构 |
| MA 位置 | px_over_ma{5,10,20,60,120} (5) | 收盘价 / MA_N - 1 |
| MA 斜率 | slope_ma20_20d, slope_ma60_60d (2) | 归一化斜率 |
| 动量 | ret_{1,5,10,20,60,120}d (6) | 多尺度收益率 |
| 区间位置 | pct_in_{20,60,120}d (3) | 收盘价在 N 日内的百分位 |
| 波动 | atr14_over_close, std_ret_20d (2) | 归一化 ATR、20 日收益率标准差 |
| 量能 | vol_ratio_5_20, vol_ratio_1_20, vol_zscore_20d (3) | 近 5/1 日 vs 20 日均量 |
| OBV | obv_slope_20d (1) | 20 日 OBV 回归斜率 |
| 震荡器 | rsi14, kdj_j, cci14, willr14 (4) | TA-Lib 指标 |
| 趋势强度 | adx14 (1) | TA-Lib |
| 回撤 | px_over_60d_high (1) | 距 60 日最高回撤 |
| XG 元素 | bwl, swma_llv_bars (2) | 通达信公式参数 |

### 3.3 窗口命名规则

| 版本 | 窗口 | 用途 | 能否实盘 |
|---|---|---|---|
| A 版 | [d-10, d+5] 16 天，中心对齐 | 训练"延迟确认器" | ❌（含未来 5 天）|
| **B 版** | [d-15, d+0] 16 天，因果对齐 | **实盘预测器**（默认使用）| ✅ |

## 四、模型架构

### 4.1 主力模型：LightGBM (LGB-B)

```python
params = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "scale_pos_weight": 57,     # (neg / pos) 处理 1.75% 不均衡
}
# early_stopping(50)，最多 500 boost
```

**输入处理**：
```
X_flat = X.reshape(N, T * F)   # (N, 576)
NaN → 0
```

LightGBM 把 16 天 × 36 特征展平成 576 列独立特征，按 gain 自动选最佳分裂。

### 4.2 对照模型：TCN (1D-CNN)

```
Conv1d(F=36, out=64, k=3, dilation=1) + BN + GELU + Dropout
Conv1d(64, 96, k=3, dilation=2) + BN + GELU + Dropout
Conv1d(96, 128, k=3, dilation=4) + BN + GELU + Dropout
AdaptiveAvgPool1d(1)
Linear(128 → 64 → 1)
```

参数数 73.9K，BCEWithLogitsLoss + pos_weight，AdamW + CosineAnnealing。

## 五、训练与验证

### 5.1 时间切分（避免数据泄露）

```
train: 2023-05 ~ 2024-12  (N=893,242, pos=15,312)
val:   2025-01 ~ 2025-06  (N=245,448, pos= 5,062)
test:  2025-07 ~ 2026-03  (N=348,517, pos= 5,574)
```

### 5.2 Walk-forward 3 折验证

| 折 | Train ≤ | Val | Test | Test PR-AUC | Test P@top1% | Lift |
|---|---|---|---|---:|---:|---:|
| F1 | 2024-06 | 2024-09 | 2024-Q4~2025-Q1 (含 924 行情) | 0.121 | 15.4% | **7.3×** |
| F2 | 2024-12 | 2025-Q1 | 2025-Q2~Q3 | 0.136 | 18.3% | **9.4×** |
| F3 | 2025-06 | 2025-Q3 | 2025-Q4~2026-Q1 | 0.078 | 8.6% | 5.9× |
| **均值** | — | — | — | **0.112 ± 0.030** | **14.1% ± 5.0%** | **7.6×** |

**F3 下降**意味 2026-Q1 市场 regime 可能偏离训练集，触发季度重训。

### 5.3 性能指标（test 段）

| 模型 | PR-AUC | ROC-AUC | P@top1% | P@top5% | P@top10% |
|---|---:|---:|---:|---:|---:|
| **LGB-B baseline** ✓ | **0.084** | **0.904** | **0.094** | 0.089 | 0.085 |
| LGB-B + 13 扩展特征 | 0.085 | 0.904 | 0.101 | 0.089 | 0.084 |
| LGB-B + 3 MA 斜率 | 0.084 | 0.903 | 0.099 | 0.090 | 0.085 |
| TCN-B | 0.078 | 0.886 | 0.108 | 0.083 | — |

**LGB-B baseline = 生产使用**（最稳、最快、可解释）。扩展特征零增量，TCN 在 P@top1% 微胜 LGB 但 PR-AUC 略低。

## 六、SHAP 解释性

### 6.1 Top 10 特征（全局 |SHAP| 贡献）

| # | 特征 | |SHAP| | 正样本方向 | 解读 |
|---|---|---:|---:|---|
| 1 | px_over_ma5 | 2.16 | **+2.15** | 当前价贴 MA5 |
| 2 | ret_1d | 1.63 | +1.42 | 昨日小幅转正 |
| 3 | ret_5d | 1.27 | +1.18 | 5 日收益开始回升 |
| 4 | pct_in_20d | 0.76 | +0.71 | 20 日低位 |
| 5 | klen | 0.39 | +0.13 | 日振幅放大 |
| 6 | klow | 0.28 | +0.04 | 下影显著 |
| 7 | kup | 0.22 | +0.03 | 上影存在 |
| 8 | bwl | 0.21 | +0.02 | XG 锚点时效 |
| 9 | kmid2 | 0.19 | +0.02 | 日内中位 |
| 10 | atr14_over_close | 0.17 | — | 归一化波动 |

### 6.2 时点贡献分布

```
d-15 ~ d-2 (14 天历史): 总 |SHAP| ≈ 2.29 (27.7%)
d-1:                    0.42  (5.1%)
d+0 (当日):            5.99  (72.3%)   ← 主导
```

**意思**：模型 72% 判别力来自当日状态。历史 14 天提供背景约束，真正"开口"的信号在当日。

### 6.3 语义规则（从模型反向提炼）

```
IS_BOTTOM_LIKE = (
    pct_in_20d   < 0.3            # 20 日低位
    AND pct_in_120d < 0.4         # 不在 120 日高位
    AND |px_over_ma5| < 0.02      # 贴 MA5（±2%）
    AND px_over_60d_high < -0.08  # 距 60 日高 ≥ 8%
    AND ret_1d ∈ [-1%, +3%]       # 昨日小阳
    AND ret_5d > -3%              # 5 日止跌
    AND klen > 0.04               # 振幅 > 4%
    AND klow > 0.015              # 下影 > 1.5%
    AND bwl ∈ [18, 120]           # XG 锚点时效
)
```

## 七、实盘推理

### 7.1 日度推理流程

```
T 日 15:00 收盘
  → Tushare 拉取 T 日全市场快照（5000+ 只）
  → Step 0 过滤: mv ∈ [30 亿, 1000 亿] + PE < 60 → ~1900 只
  → 对池中每只票计算 36 维 × 16 日特征张量
  → LGB-B 模型推理 → 概率分
  → 排序取 Top-20 + 输出 CSV
  → 次日 15:30 前可参考做交易决策
```

### 7.2 交易规则（机械执行）

| 动作 | 时点 | 规则 |
|---|---|---|
| 入场 | T+1 开盘 | 市价买入，20 只等权 |
| 止盈 | T+1~T+20 | 首次盘中触 +12% → 当日收盘卖 |
| 止损 | T+1~T+20 | 首次盘中破 -5% → 次日开盘卖 |
| 到期 | T+20 收盘 | 强制平仓 |

### 7.3 组合约束

- 同一申万二级行业 ≤ 5 只
- 同一概念板块 ≤ 5 只
- 近 5 日已入组合 → 冷却期内不再纳
- 单日成交额 < 5000 万 → 跳过（流动性下限）
- 总仓位 ≤ 50%（策略级限制）

### 7.4 二级过滤（资金流）

基于 Tushare `moneyflow`（大单 + 特大单净买入）的近 3 日累计：

| 条件 | 动作 |
|---|---|
| 3 日主力净出 > 1 亿 | **排除** |
| 3 日主力净出 5000 万~1 亿 | 降级 0.5× 仓位 |
| 3 日主力净入 > 500 万 + LBC p > 0.87 | 升级 1.5× 仓位（A 级）|
| d24 单日主力回流 > 3000 万 | B 级（观察）|
| 其他 | C 级（标准 1× 仓位）|

## 八、监控与维护

### 8.1 日度 KPI（log 到 `_summary.csv`）

| 指标 | 健康范围 | 触发条件 |
|---|---|---|
| p_mean | [0.10, 0.15] | 漂出 [0.05, 0.20] |
| p_max | > 0.5 | 连 10 日 < 0.3 |
| 池规模 | 1500-2500 | 单日暴跌 > 30% |

### 8.2 周度 KPI（`lbc_monitor.py`）

| 指标 | 健康范围 | 触发条件 |
|---|---|---|
| Top-20 真 label 命中率 | > 6% | 连续 4 周 < 4% |
| Top-20 T+20 peak 均值 | > +5% | 连续 4 周 < +2% |
| Top-20 alpha vs 池随机 | > +1pp | 连续 4 周 < 0 |

### 8.3 季度重训

触发方式：
- 周度 KPI 连续触发
- 年度固定重训（每个自然季末一次）

重训脚本 `lbc_retrain.py` 自动：
1. 备份当前模型到 `output/archive/<timestamp>/`
2. 重跑 labels（取最新 36 个月）
3. 重跑特征矩阵
4. 训 LGB-B（skip LogReg）
5. Walk-forward 验证，对比前代

## 九、产物清单

### 9.1 数据文件
```
output/
├── bottom_labels_36m.parquet               # 标签（150 万行）
├── bottom_features_A_36m.npz               # A 版中心窗特征（253 MB）
├── bottom_features_B_36m.npz               # B 版因果窗特征（253 MB）★
├── bottom_baseline_model_B.pkl             # LGB-B 主力模型 ★
├── bottom_baseline_model.pkl               # LGB-A 延迟确认器
├── bottom_tcn_model.pt                     # TCN-A
├── bottom_tcn_model_B.pt                   # TCN-B
└── bottom_walkforward_B_baseline.md        # walk-forward 3 折报告
```

### 9.2 代码文件
```
├── build_bottom_labels.py        # Label 生成
├── build_feature_matrix.py       # 特征矩阵构建
├── train_bottom_baseline.py      # LGB 训练
├── train_bottom_tcn.py           # TCN 训练
├── train_bottom_walkforward.py   # 3 折滚动验证
├── explain_bottom_shap.py        # 全局 SHAP 解释
├── explain_per_stock.py          # 逐股 SHAP 分解
├── backtest_bottom_signal.py     # 模拟回测
├── predict_bottom_today.py       # 实盘 / 历史推理 ★
├── lbc_signal.py                 # L1 集成单票推理 ★
├── lbc_cron.py                   # 定时任务
├── lbc_monitor.py                # 周度漂移监控
├── lbc_retrain.py                # 季度重训一键
├── gen_lbc_report.py             # Word + PDF 研报
└── pattern_factors.py            # stockagent-analysis 迁移特征（实验用，未启用）
```

### 9.3 集成点
```
config.py       → lbc_enabled / lbc_model_path / lbc_threshold / lbc_bonus
data_engine.py  → L1 形态轮计算 lbc_prob / lbc_hit；Phase 3 p≥0.50 预留席位
```

## 十、关键数字速览

| 类别 | 数值 |
|---|---:|
| 训练样本 | 149 万 |
| 正样本率 | 1.75% |
| 特征维度 | 36 × 16 日 = 576 |
| 模型参数 | LGB ~200 棵树, ~10万叶 |
| 推理耗时 | 全市场 < 6 分钟 |
| Test PR-AUC | 0.084（3 折均值 0.112） |
| Test P@top1% | 9.4%（lift 5.9×）|
| Top-20 T+20 peak 均值 | +10.90% |
| Top-20 年化 Sharpe | 6.04（保守折 3~4）|

## 十一、与 XG 信号的关系

| 维度 | XG（手工规则）| LBC（监督学习）|
|---|---|---|
| "底"的定义 | SWMA 长期修复 + MMM 拐头 + 量能 + BWL 时效 | 11 日中心最低 + 20 日干净上涨 |
| 数学形式 | 布尔组合 | 概率分 0~1 |
| 训练 | 无（规则写死）| 26,006 个历史正例 |
| 日度命中 | 5 只/日均（周三/四最强）| Top-20（稳定每日）|
| 周期依赖 | 周三/周四命中率最高 | 无周期偏好 |
| 真 label 命中率 | 周三 9.4% / 周四 9.1% | Top-1% 9.4% |
| 可解释性 | 100% 规则可读 | SHAP 反推 10 个关键特征 |
| 在 L1 中角色 | pattern 轮硬信号 | pattern 轮概率信号 |
| 在 Phase 3 中角色 | XG=True 预留席位 | p≥0.50 预留席位 |

**两者**并列使用，互相补充。双命中时重仓。

## 十二、未来规划

| 方向 | 预期增量 | 成本 |
|---|---|---|
| 增量重训（滚动）| 持续修复 regime 漂移 | 低（每季度 1 次）|
| 困难样本挖掘 | test P@top1% +3-5pp | 中 |
| Online stacking | +1-3pp | 低 |
| 多头 label（r5+r10+r20 各训）| +2-4pp | 中 |
| Regime 元学习（多模型切换）| regime 切换时 +5-10pp | 中高 |
| 30min 级日内信号 | 日内进场时点优化 | 中 |
| 图像分支（CNN/ViT）| 捕捉 "形态整体" | 中高（需 5000+ 正例 + 预训练）|
