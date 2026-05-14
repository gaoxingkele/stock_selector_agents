# 局部底分类器 — 监督学习模型（Phase A: Matrix 主线）

## 1. 现状

- XG 信号（`xang_signal.py`）作为底部启动信号，3 年回测周三/周四命中 1088 次，胜率 Top 一致在周三/周四
- 用 `find_winning_waves.py` 以"持仓 20 日内 DD ≤ -5% + r5>3% + r10>8% + r20>12%"为硬标准，从 XG 命中股去重池（840 只）反推出 **402 条干净上涨波段**
- 反向分析发现：**XG 信号平均滞后真正局部最低收盘日 2~5 天**（390/402 条有效波段来自"局部低次日进场"，只有 12 条来自"XG 次日进场"）
- 但 XG 作为手工规则存在天花板：窗口参数固定、特征单一、对 regime 不敏感

## 2. 目标效果

**"事后诸葛亮"监督学习模型**：用真正的局部最低点（含干净后续波段）作为正样本，让模型学出"底部长啥样"。核心目标：

- **信号语义级规则**：模型特征重要性 + SHAP → 可解释的"什么组合是底"，可直接反哺到 XG 规则库
- **预测边界清晰**：
  - **A 版（延迟确认器）**：输入 [L-10, L+5] 15 日中心窗口，输出"L 是底"概率。用于给未来回测打 label、给分析期提供 5 日延迟的确认信号
  - **B 版（因果预测器）**：输入 [t-14, t] 因果窗口，输出"t 是底"概率。用于实盘每日信号
  - **C 版（师徒蒸馏，可选）**：用 A 当老师蒸馏出更强的 B
- **与 XG 互补**：A 模型找到的底部作为 XG 规则迭代的 ground truth；B 模型上线作为 XG 的并行信号源

## 3. 核心设计

```mermaid
flowchart TD
    subgraph Universe[股票池: point-in-time]
        U1[全市场] --> U2[mv ∈ 30亿~1000亿]
        U2 --> U3[0 < PE_TTM < 60]
        U3 --> U4[剔除 ST / 刚上市 120 日]
    end

    U4 --> L[Label 生成]
    L --> L1[每只票逐日扫描]
    L1 --> L2{20日窗口内<br/>DD≥-5% &<br/>r5>3%,r10>8%,r20>12%?}
    L2 -->|是| LP[正样本: 该日为局部底]
    L2 -->|否| LN[非底部]

    U4 --> F[特征工程]
    F --> F1[~85 个特征<br/>见附录]
    F1 --> F2[15 日窗口切片<br/>A版: L-10 ~ L+5<br/>B版: t-14 ~ t]
    F2 --> M[Matrix 张量<br/>N×T×F]

    M --> TR[训练]
    TR --> TR1[1D-CNN / Small Transformer]
    TR1 --> TR2[class_weight 平衡]
    TR2 --> TR3[Walk-forward 按年切分]

    TR3 --> OUT[输出]
    OUT --> O1[概率预测]
    OUT --> O2[Feature Importance]
    OUT --> O3[SHAP 解释]
    OUT --> O4[每日 Top-N 信号]
```

### 信号窗口（15 日）

```
训练 A 版 (中心对齐):
  [L-10 ... L-1 | L | L+1 ... L+5]
              ↑    ↑
              过去  真底(label)

推理 A 版 (延迟 5 日):
  [t-15 ... t-6 | t-5 | t-4 ... t]
                  ↑
               问"t-5是底吗?"

训练/推理 B 版 (因果):
  [t-14 ... t-1 | t]  →  "t是底吗?"
```

## 4. 关键约束 / 决策

### 股票池约束
- **市值 30 亿 ~ 1000 亿**（30 亿以下流动性差，1000 亿以上反转弹性弱）
- **PE_TTM < 60**（过滤纯题材概念股，保留合理估值范围）
- Point-in-time：用 tushare `daily_basic` 历史快照，绝不偷看未来估值
- 回测区间 2023-05 ~ 2026-02（3 年，与 XG 回测对齐）

### Label 规则（硬阈值，与 `find_winning_waves.py` 一致）
- 买入 = 该日+1 开盘
- 20 日内：min(low) vs open ≥ -5%
- 5 日内：max(close) vs open > +3%
- 10 日内：max(close) vs open > +8%
- 20 日内：max(close) vs open > +12%
- 同票 10 日内去重（取最早）

### 特征族（~85 个，分 14 族）
1. KBAR 6（复用 `factor_lib.py`）
2. 位置：MA5/10/20/60/120/250 偏离 + 斜率
3. 动量：1/5/10/20/60/120d return
4. 区间位置：close percentile in 20/60/120/250d
5. 波动：ATR14/close、std 20/60、vol ratio
6. 成交量：vol_ratio 5/20、turnover、OBV slope、MFI、Amihud
7. 震荡器：RSI14、KDJ-J、CCI14、Williams %R、Bollinger %B
8. 趋势强度：ADX14、DI+/DI-（复用 `talib_factors.py`）
9. 回撤/新低：close vs 60/120 high、下跌连板数、BWL、SWMA_LLV_bars
10. 宏观 regime：上证/沪深300/创业板 20d 回报、大盘 ATR（复用 `market_regime.py`）
11. 趋势线/形态：`trendline_scorer` 突破分、`pattern_detector` 输出
12. **相对强度**（新）：vs 大盘/行业/龙头/ETF 的 5/10/20/60d 超额收益 — **迁移自** `stockagent-analysis/data_backend._fetch_and_compute_rs_*`
13. **量价 5 类**（新）：volume_breakout / shrink_pullback / volume_anomaly / climax_volume / OBV trend — **迁移自** `stockagent-analysis/data_backend._detect_volume_price_signals`
14. **通道阶段**（新）：phase one-hot + phase_days + ch_pos + cr_score — **迁移自** `stockagent-analysis/channel_reversal.py`
15. **多周期背离**（新）：MACD/RSI 多周期加权（日 50% + 周 40% + 月 10%） — **迁移自** `stockagent-analysis/data_backend._detect_divergence`
16. **K 线形态组合**（新）：25+ 种形态的 bullish_max_conf / bearish_max_conf + 关键 pattern one-hot — **迁移自** `stockagent-analysis/data_backend._detect_advanced_kline_patterns`

### 模型选择
- **主力 A/B 版**：1D-CNN (3 层 TCN) 或 Small Temporal Transformer（4 层，heads=4，d_model=64）
- **样本量预期**：池 ~1500 只 × 750 日 ≈ 112 万样本，正例率 ~1%（1 万正例），足够训中小模型
- **不均衡处理**：`class_weight='balanced'` + focal loss
- **验证**：Walk-forward（train 2023~2024Q2，valid 2024Q3~2024Q4，test 2025~2026）

### 不做的事
- ❌ 不做 Image 从头训练（样本量不够，必有过拟合）
- ❌ 不做 IRL（reward 已显式，监督学习足够）
- ❌ 不做 Transformer-XL / 大尺寸 ViT（样本量配不上）
- ❌ 不引入 30min 级特征（放到 Phase 后续，日级先做干净）

### 受影响文件
- 新建：`local_bottom_labeler.py` — label 生成
- 新建：`feature_matrix_builder.py` — 15 日窗口特征矩阵生成
- 新建：`train_bottom_classifier.py` — 模型训练 + 验证 + 解释
- 迁移：`rs_factors.py`、`pattern_factors.py`、`channel_phase.py`（从 `stockagent-analysis` 拷贝 + 独立化）
- 输出：`output/local_bottom_dataset_<start>_<end>.parquet` + `output/bottom_model_<version>.pkl` + `output/bottom_feature_importance.md`

### 里程碑
- **P0 数据管道**：universe + label + 特征矩阵打包（.parquet），抽样 100 只票验证 → 全池跑
- **P1 基线**：LogReg + LightGBM on 最后一日特征向量（不用 15 日窗口）→ 建立 PR-AUC baseline
- **P2 Matrix A 版**：1D-CNN 用中心窗口训 → 对比 baseline
- **P3 Matrix B 版**：因果窗口训 → 实盘可用
- **P4 解释**：SHAP + feature importance → 反馈到 XG 规则迭代
- **P5 回测**：日度 Top-N 信号 → 20 日持仓模拟 → 与 XG 对比 Sharpe/回撤
