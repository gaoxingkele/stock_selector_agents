# Plan: FactorGCL 全市场 L1 选股器 生产化（ralph-loop 可执行）

> 承接 `docs/features/factorgcl-gpu/proposal/`（GPU 名为历史误称，CPU 即可）。
> 验证依据：全市场 RankIC +0.057、Top20/日 T+5 超额 **+2.81%**（`exp_factorgcl_selector.py`）。
> 定位：FactorGCL 作 **L1 全市场候选生成器**（非 meta 特征，②已证伪）。

## ralph-loop 执行约定

- 每轮：读本文件 → 找第一个未勾选 `[ ]` 步 → **只做那一步** → 按「验证」自检 → 通过则 `git commit` + 把该步改成 `[x]` → 报告。
- 遇到标 `⚠️决策` 的步：**先停下问用户**，确认后再做。
- 一轮一步，不跳步。生产文件改动一律 **gated（flag 默认关）**，flag-off 必须零副作用。

## 关键设计决策（✅ 2026-06-11 已确认：全部用默认）

- **D1 接入形态**：FactorGCL 每日对全市场打分，取 **Top N%** 作为 L1 **第三路候选**（与现有「量化强势轮 + 形态潜力轮」并入合并去重）。✅默认采用（findings 支持）。
- **D2 Top 阈值**：默认 **Top 5%**（≈250 只，与现有 L1 规模量级一致），可配 `factorgcl_l1_toppct`。
- **D3 重训频率**：默认 **周度重训**（重建富面板 + 训 FactorGCL），**每日推理**打分。regime 自适应。
- **D4 防 look-ahead**：推理只用 ≤ as-of 日数据；backtest 用 ≤ cutoff_date；富面板特征因果。
- **D5 稳定性**：用 ①③ 结论——40 因子 + 3 seed 集成 + 可选 MLP×GCL 混合（w_mlp≈0.3）出最终分。

---

## 步骤（ralph 清单）

### Phase 1 — 离线建模与推理接口
- [x] **S1 推理模块** `factorgcl_infer.py`：给定 as-of 日，构建全市场富特征(40) → 训练/加载 FactorGCL(3seed集成) → 输出每股分。
  - 验证：对最近交易日打分，落 `output/factorgcl_scores_<date>.parquet`；该日 Top20 的历史 ret5 RankIC 与 +0.057 同量级。
- [x] **S2 模型持久化 + 周度重训** `train_factorgcl.py`：训练并 `pickle` 模型 + 特征均值/方差(标准化参数)；推理复用，不每次重训。
  - 验证：保存/加载一致；`--refresh` 重训跑通。

### Phase 2 — 接入选股（gated，改生产）
- [x] **S3 config flag**：`factorgcl_l1_enabled=False` / `factorgcl_l1_toppct=0.05` / `factorgcl_l1_blend_wmlp=0.3`。
  - 验证：load_config 默认值正确。
- [x] **S4 data_engine L1 第三路**：L1 并行轮后，gated 加 FactorGCL Top N% 候选，并入合并去重（标 source=factorgcl）。
  - 验证：flag-off L1 结果与改前逐位一致(diff 为空)；flag-on 候选含 factorgcl 来源若干。
- [x] **S5 historical_backtest 对齐**：backtest 的 L1 同样 gated 加 FactorGCL 通道（用 ≤cutoff 数据推理）。
  - 验证：backtest --factor-set v10 加 flag 跑通一小段，无未来泄漏(随机抽日核 as-of)。

### Phase 3 — 验证
- [x] **S6 backtest A/B**：同区间 有/无 FactorGCL L1 通道，比最终选股 Top-N 的 T+5 命中/收益。
  - 验证：产出 `output/factorgcl_l1_ab.md`；给出 Δ。
- [x] **S7 前向跟踪**：`forward_eval.py` 扩展跟踪 FactorGCL L1 picks（存每日 picks + entry）；周度任务覆盖。
  - 验证：forward_eval 输出含 FactorGCL 段。

### Phase 4 — 收尾
- [x] **S8 文档 + memory**：proposal 状态更新；memory `p2b_factorgcl_validated` 补生产化结果；本 plan 全勾选。
  - 验证：文档同步，无未提交。

---

## ✅ 全部完成 (2026-06-11, ralph-loop S1-S8)
- S1 推理 + S2 持久化/周度重训 + S3 config + S4-S5 data_engine/backtest 第三路 gated 接入 + S6 OOS-clean A/B(**+1.20% T+5 超额**) + S7 前向跟踪 + S8 文档
- 全 gated 默认关(flag-off 零改动)；**启用** = `config.factorgcl_l1_enabled=True` + 周度重训刷分数表
- 后续(更重)：~~full-pipeline 双跑回测~~ ✅ / 多 seed 分数表；regime 漂移监控

## full-pipeline 集成回测 (2026-06-18, `exp_factorgcl_l1_fullpipe_ab.py`)
跑完整管线(L1双轮+第三路合并+L2缠论确认+排序) baseline vs FACTORGCL_L1=1, 比**最终 L2 picks**,
44 日 OOS-clean(gap-fill TDX→20260611 使 T+5 成熟): **Δret 全 horizon 正** T+3 +0.47%/T+5 +0.14%/
T+10 +0.48%/T+20 +1.88%, 胜率持平(±1pp)。较 S6 候选层 +0.97% 大幅稀释(仅~1.23只/日入终选)。
→ 第三路端到端净正(收益维度), T+5 增量温和; 支持保留可启用, 非强驱动。报告 `output/factorgcl_l1_fullpipe_ab.md`。
- **修 2 真 bug**: ①第三路新增候选缺 close→L2 KeyError(flag启用必现), 加 price_lookup 补;
  ②historical_backtest 读裸 TDX(止于20260422)隐患——回测前需 gap_fill 才用近端数据。

## 完成判据（DoD）
全部 `[x]`；flag-off 生产零变化；backtest A/B 有结论（正→保留启用建议；负→记录并默认关）；前向跟踪上线；全部提交推送。

## 风险与回退
- 风险：每日全市场推理耗时（CPU ~分钟级，可接受）；regime 漂移需周度重训兜住。
- 回退：任何环节异常，`factorgcl_l1_enabled=False` 即恢复现状（gated 设计保证）。
