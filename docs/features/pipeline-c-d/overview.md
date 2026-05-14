# Pipeline C / D 总体架构

## 三层管线总览

```
Pipeline A (LLM 多智能体辩论)    →  主观 + 大模型推理
Pipeline B (量化技术 L1/L2/L3)   →  技术指标 + 形态 + 缠论
Pipeline C (五方法 ML 选股)      →  本轮新增（监督学习）
   ├─ LBC          (LGB-B baseline, 局部底分类器)
   ├─ XG-bull      (XG 信号 + 持续上涨 ML)
   ├─ 双底前驱     (W 底形态 + 贝叶斯保险)
   ├─ Chanlun       (向上一笔起点 + 延迟 2 日确认)
   └─ 右侧交易     (颈线 / 趋势线突破)
   + 资金流二次评分（机构/游资/散户/市场）

Pipeline D (元学习与系统级增强) →  本计划新增
   ├─ D1 元学习器 Meta-learner（Stacking 5 → 1）
   ├─ D2 板块共振加权（行业/概念维度）
   └─ D3 反向 LBC（黑天鹅 / 暴跌识别）
   后续:
   ├─ D4 大盘 Regime 自适应
   ├─ D5 龙虎榜 / 北向资金叠加
   └─ D6 LLM 事件流融合
```

## Pipeline C 现状

5 种方法 + 资金流过滤已闭环：
- 训练 / 验证 / 测试三段 walk-forward
- 实盘日度 Top-N 自动生成
- 主力资金二次评分（0-100）
- 三日跟踪 cron 自动复盘

**实测痛点**：
- 5 方法 Top 20 几乎不重叠（每两两交集 0~1 只）
- LBC 高分股有 8/20 被资金流"打脸"（散户接盘）
- 单方法置信度都不强（XG-bull lift 1.03×、双底 lift 0.80×）

**根因**：5 个方法是**互补信号**，单独用很弱，但融合可能很强。Pipeline D 解决这个。

## Pipeline D 三大核心

### D1 元学习器（Meta-learner）

**输入**（每个 (date, code) 样本）:
- LBC 预测概率 (continuous)
- XG-bull 是否触发 (binary)
- 双底前驱是否触发 (binary)
- Chanlun 是否触发 (binary)
- 右侧交易是否触发 (binary)
- 命中方法数 (count 0~5)

**输出**: 综合上涨概率 0~1

**模型**: LightGBM 浅层（≤7 leaves，强正则）

**预期**: PR-AUC 从 LBC 单独 0.084 → 0.15-0.25，lift 8-12×

### D2 板块共振加权

**逻辑**：
- 同板块（申万二级 / 概念）≥3 只票同时被任一方法命中 → "板块行情"信号
- 该股是同板块涨幅前 3 → "板块龙头"加分
- 孤立票 → 减分

**数据源**: Tushare `concept_detail` + `index_classify(level='L1')`

**集成位置**: 元学习器输入扩展（增加 3 维板块特征）

### D3 反向 LBC（黑天鹅）

**目标**: 标记"未来 5 日内 -10% 暴跌"高概率股

**Label**: `min(close[d+1..d+5]) / open[d+1] < 0.90`

**特征**: 复用 LBC 36 维 + 13 个扩展特征 = 49 维

**用法**: 任何 D1/D2 推荐若同时上反向 LBC 榜 → 直接排除

**实战意义**: A 股个股黑天鹅（业绩雷、减持、限售）相对可预测；**避坑收益 ≥ 多赚收益**

## 实施顺序

| 阶段 | 内容 | 估时 | 优先级 |
|---|---|---|---|
| **P1** | 元学习器训练 + SHAP + 04-24 推理 | 1 天 | 🔴 高 |
| P2 | 板块共振模块 | 1 天 | 🟡 中 |
| P3 | 反向 LBC 训练 | 1 天 | 🟡 中 |
| P4 | D1+D2+D3 集成到日度推理 | 0.5 天 | 🟢 |
| P5 | 三日跟踪复盘验证 | 跟踪期 | — |

## 评估指标

每个 D 子模块用 **2025-07~2026-03 test 段** 验证：
- PR-AUC vs LBC 单独基线
- P@top1% / P@top5% / P@top10%
- 真实 T+20 实战收益（用现有 backtest 框架）
- 与其他方法对比 lift

## 文件结构（Pipeline D）

```
output/
├── meta_features_36m.npz         # D1 元特征矩阵
├── meta_model.pkl                 # D1 元学习器
├── meta_predictions_<date>.csv    # D1 日度推理
├── sector_overlay_<date>.csv      # D2 板块共振分
├── reverse_lbc_model.pkl          # D3 反向 LBC
├── reverse_lbc_signals_<date>.csv # D3 黑天鹅候选
└── pipeline_d_combined_<date>.csv # 三模块综合
```
