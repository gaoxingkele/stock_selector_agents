# Proposal: FactorGCL 残差超图隐藏因子 — GPU 全规模

> 状态：CPU 全流程已验证（GPU 非必需）。①扩 40 因子 ✅ ②接元学习器 A/B = **null（子集衰减）** ③ICIR 混合可修 ✅。
> **关键转向**：FactorGCL 价值在【全市场选股层】，**不在 meta 重排层**（②证明混入 meta 只会变差 Δ+0.00pp）。
> 故本 proposal 目标从"隐藏因子作 meta 特征"**改为"FactorGCL 作 L1 全市场候选生成/打分"**。
> 证据：富特征版 RankIC +0.057/ICIR 混合可修；全市场 RankIC 翻倍；CPU 9-16min。见 `exp_factorgcl_*.py` / memory `p2b_factorgcl_validated`。

## 1. 现状是什么

- 管线缺**股票关系建模**能力：sector_co/concept 目前只是元学习器的标量元特征，没有真正建模"股票×因子"的高阶关系。
- 已用 CPU 在全市场面板（2178 股 × 150 日、双超边）验证 FactorGCL 残差超图机制：
  - MLP(已知因子) RankIC +0.0211 → FactorGCL **+0.0438（Δ+0.0227，翻倍）**
  - 加 **行业×日 超边**后 Δ 从小 proof 的 +0.0076 暴增到 +0.0227 → 关系建模是主力
- 但受限：torch 2.11 **CPU-only**，故只能 4 个基础因子、2178 股、单 seed、120 epoch、无对比学习。
- caveat：RankICIR 反降（0.41→0.31，均值高但逐日更不稳），需全规模确认是否稳健。

## 2. 要达到什么效果

- 把 FactorGCL 做成 **L1 全市场候选生成/打分器**（用其全市场截面排序力，RankIC +0.057），
  在选股阶段从全 ~5000 股里筛/排 → 进入后续 Pipeline D。**不再当 meta 特征**（②已证伪：meta 重排层混入 Δ+0.00pp）。
  - 已解决：①扩 40 因子(qlib/talib+L2)两模型都受益；③ICIR 用 MLP×GCL 混合(w_mlp=0.3-0.5)修回，RankIC 还更高。
  - 训练 CPU 可行(全市场+对比学习+3seed, 9-16min)，GPU 仅加速迭代。
- 产出可复现的训练管线 + 隐藏因子推理接口（每日为候选股算隐藏因子分），可被 data_engine/元学习器消费。
- 明确回答：关系建模的隐藏因子相对现有 15 维元特征是否真增量（A/B：加/不加隐藏因子的元学习器 OOS 对比）。

## 3. 核心设计

```mermaid
flowchart TD
    A[全市场因子面板<br/>build_v10_factor_panel 扩展至 27+ 因子] --> B[关系图构建]
    B --> B1[行业超边]
    B --> B2[概念超边 concept_members]
    B --> B3[相关性/同日共动超边]
    A --> C[Stage1: 已知因子 MLP → 预测 ret, 取残差]
    C --> D[Stage2: 残差超图<br/>级联 HypergraphConv + 温度残差对比学习]
    B1 & B2 & B3 --> D
    D --> E[隐藏因子 embedding]
    E --> F[隐藏因子 → 元学习器新元特征]
    F --> G[A/B: V3_60m+隐藏因子 vs V3_60m<br/>OOS Top20命中/RankICIR]
```

## 4. 关键约束/决策

| 受影响点 | 说明 |
|---|---|
| ~~**GPU 环境**~~ | **更正：GPU 非必需**。已用 CPU 跑通完整版(全市场5174股+对比学习+3seed, 540s/9分钟, `exp_factorgcl_full_cpu.py`)。GPU 仅加速迭代(扫超参/多 seed/更多因子)，可选不可阻塞。torch_geometric 2.8.0(CPU)已装 |
| `build_v10_factor_panel.py` | 扩展：从 4 因子→27+ 因子(qlib/talib/L2)，全市场 × 更长窗口 |
| 关系数据 | 行业(stock_basic) + 概念(concept_members.parquet) + 相关性，需对齐 PIT 防泄漏 |
| 防 look-ahead | 隐藏因子推理只能用截至信号日的数据；训练/推理时序切分严格 |
| 元学习器接入 | 隐藏因子作新列进 meta_features_v3 → 重训 meta_model（A/B 对照决定是否纳入）|
| 验证口径 | **必须全市场选股前面板**（教训见 dynamic_weight：选中股面板会误导）|
| 成功标准 | 元学习器加隐藏因子后 OOS Top20 命中 / RankICIR 显著正增量，且 RankICIR 不塌 |

## 待讨论

- GPU 来源（本地 / 云）？预算与单次训练时长上限？
- 对比学习的正负样本构造（同行业 vs 跨行业？同日 vs 跨日？）需与用户确认。
- 隐藏因子维度（embedding dim）与可解释性权衡。
