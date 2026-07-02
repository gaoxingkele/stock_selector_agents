# Proposal A — v10 因子动态调权 生产化

> 状态：**已结案（不生产化，2026-06-28）** —— full-pipeline A/B 证 IC +0.011 不传导到终选 alpha
> （A_dyn−base T+5 +0.10%，噪声内）；`v10_dynamic_weight` 保持默认关。详见 `docs/wiki/factorgcl-dilution-and-dynamic-weight-investigation.md` §6/§9。
> 关联：memory `dynamic_weight_no_benefit`（全市场面板动态调权 OOS ΔIC +0.011 翻正）

## 1. 现状是什么

- v10 综合分（`factor_lib.compose_quant_score_v10`）当前用**固定权重**：
  `0.45 tail / 0.25 wvma / 0.15 dv / 0.10 qsv6 / 0.05 dd`。
- 动态调权基建**已就位但默认关**：
  - `config.v10_dynamic_weight`（默认 `False`）
  - `v10_dynamic_weights.py`：从全市场面板取近 `roll` 个信号日，算各分量滚动 RankICIR（clip≥0），
    归一分配 0.90 给 4 分量（qsv6 固定 0.10），写 `output/v10_dynamic_weights.json`
  - `factor_lib.get_v10_weights()`：flag 开启且 json 存在时读动态权重，否则用固定
- 实验 `exp_dynamic_weight_fullmkt` 证：**全市场面板**动态调权 OOS ΔIC **+0.011** 翻正
  （注：选中股面板曾误导为"无收益"，全市场面板才显出价值 —— 因子权重验证必用全市场面板）。
- 问题：**验证已赢、生产仍用固定权重**，权重不随 regime 适应。

## 2. 要达到什么效果

- v10 的 4 个动态分量权重随近期滚动 RankICIR 自适应：弱 regime 自动给失效因子降权。
- 周度自动刷新（已由 C 管道 `weekly_maintain` 接入：重建面板 → 刷 json）。
- full-pipeline A/B 确认终选 T+N **不劣于**固定权重后，将 `v10_dynamic_weight` 默认置 `True`。

## 3. 核心设计

```mermaid
flowchart LR
  A[周度: build_v10_factor_panel<br/>重建全市场面板] --> B[算近 roll 信号日<br/>各分量 RankICIR, clip≥0]
  B --> C[归一分配 0.90<br/>写 v10_dynamic_weights.json]
  C --> D[日度选股 get_v10_weights 读 json]
  D --> E[L1 / L2 用动态权重综合排序]
  C -. 全分量失效 .-> F[回退固定相对比例]
```

刷新链路（A→C）已在 C 管道接入 `weekly_maintain`。本提案的实现增量主要是
**A/B 验证 + 决定 flip 默认开**，几乎不新增生产代码。

## 4. 关键约束 / 决策

- **防 look-ahead**：面板信号日截至 today-6（前向 T+5 完整），权重只反映已知收益的近期 regime。
- **回退**：全分量 RankICIR 失效 → 回退固定相对比例（已实现）。
- **受影响点**：
  - [ ] `config.v10_dynamic_weight` — 验证通过后默认值改 True
  - [ ] `factor_lib.get_v10_weights` — 读取逻辑（已实现，无需改）
  - [ ] `output/v10_dynamic_weights.json` — 由 weekly_maintain 周度刷新
  - [ ] `historical_backtest` — A/B 须与 data_engine 同步用动态权重
- **待定决策**：
  1. `roll` 窗口默认值（`v10_dynamic_weights.py` 现默认 60；实验用过 40/60）
  2. 是否同时叠加 MLP×GCL 混合（w_mlp≈0.3）评估，还是先单独评动态调权
