# Proposal: Regime-Aware Factor Set 自动回退

**日期**: 2026-05-15
**关联**: v10 长样本报告 §4 月度分布、`market_regime.py`、memory `v10_l2_validated.md`

---

## 1. 现状是什么

- `config.factor_set='v10'` 全局生效，所有 market regime 都用同一套打分。
- v10 长样本（146 天）发现两个**确定退化区**：
  - 2025-04 高位见顶下跌：v10 vs v6 **−6.5pp**（v10 50% → 43.5%）
  - 2026-04 高位震荡：v10 vs v6 **−3.8pp**
- `market_regime.py` 已存在（行情分类输出 `index_regime` 诊断字段），但**不影响 factor_set 选择**。
- memory 中明确写"Step 6.5 市场择时检测到时建议手动切回 v6"——目前**只能手切**。
- 链路 A `main.py` 的 Step 6.5 已有"市场择时硬截断"逻辑（弱市缩 top_n），但不切 factor_set。
- 回测端 `historical_backtest.py` 同样按 CLI 传入的固定 factor_set 跑，无 regime 切换能力。

## 2. 要达到什么效果

- 系统在每次选股开始（main.py 链路 A Step 0、链路 B、回测每个日期）时：
  1. 读市场 regime（上证指数 + 行业指数综合判断）。
  2. 若 regime ∈ "高位见顶 / 高位震荡 / 其他 v10 已知退化模式"，**本次扫描自动用 v6**。
  3. 否则用 config.factor_set（v10 默认）。
- 决策可见、可审计：选股报告里写"本次因 regime=高位见顶 自动回退 v6"。
- 回测同样支持，能复现"自动回退后"的整体收益（解决"线上自动切但回测固定一种 set"的不一致）。

## 3. 核心设计

```mermaid
flowchart TD
    A[选股开始] --> B{读 market_regime}
    B -->|高位见顶<br/>高位震荡<br/>其他退化 regime| C[runtime 切 v6]
    B -->|反弹/趋势/正常震荡| D[用 config.factor_set v10]
    C --> E[L1_quant_filter<br/>factor_set=v6]
    D --> E
    E --> F[L2/Phase3/L2_score_and_rank]
    F --> G[报告/Borda 融合<br/>带 regime_decision 元信息]
```

关键节点：
- **regime 判断点**：选股流程最开始（main.py Step 0 之前 / l1_filter_at_date 内部最前）。
- **factor_set 注入方式**：通过参数 override（不写回 config 文件），保持纯函数式。
- **报告字段**：每个选股结果带 `regime_decision = {regime: '高位见顶', applied_factor_set: 'v6', fallback_reason: '...'}`。

## 4. 关键约束 / 决策

### 4.1 哪些 regime 触发回退（核心讨论点）

候选方案（待你定）：
- **方案 A**：白名单——只列出"确认退化"的 regime 触发回退（保守，目前只 `高位见顶`、`高位震荡` 两类）。
- **方案 B**：黑名单——除"反弹/上升趋势"外都回退（激进，可能把正常震荡也错回退）。
- **方案 C**：动态阈值——上证指数 60 日内涨幅 > X% 且当下 KDJ 超买 → 回退（参数驱动）。

倾向 A，因为依据只有 v10 长样本 2 个明确退化月份，不宜外推过度。但需要确认 `market_regime.py` 输出的 regime 命名是否包含"高位见顶/高位震荡"，还是别的命名。

### 4.2 受影响的文件/逻辑点

- [ ] `market_regime.py` — 检查/补充 regime 命名（确保有"高位见顶"/"高位震荡"类输出）
- [ ] `config.py` — 新增 `regime_fallback_enabled: bool` + `regime_fallback_set: str = "v6"` + `fallback_regimes: list` (白名单)
- [ ] `data_engine.py::L1_quant_filter` — 入口处算 regime → 决定本次 effective_factor_set；fail-fast 校验保留
- [ ] `historical_backtest.py::l1_filter_at_date` — 同步逻辑，回测端用相同决策保证一致
- [ ] `main.py` Step 0 / Step 6.5 — 报告显示 regime_decision；如已回退 v6 则取消 v10 报告头部的"v10 默认"误导
- [ ] 选股报告 PDF / markdown 输出 — 加 regime_decision section

### 4.3 回测复用性

- 回测的 `--factor-set` CLI 参数仍按现状（强制走某 set，跳过 regime 判断）——保留实验性纯净对照能力。
- 新增 `--regime-auto-fallback` 开关（默认 off in 回测，on in 生产）——只在该开关 on 时才走 regime 判断。
- 上线前必须用 `--regime-auto-fallback` 跑一次 146 天，比较"全程 v10" vs "regime-fallback v10"的胜率/收益，验证回退确实提升整体表现而不是"修正了 04 但错过了 05"。

### 4.4 未决问题（需你回答）

1. **regime 触发条件**：选 A/B/C？
2. **回退目标**：v6 还是 v8？（v8 在 T+20 中位收益最高，但 sample bias 警告）
3. **是否双向**：仅"v10 → v6 回退"，还是反向也存在（强反弹期"v6 → v10 升级"）？
4. **报告字段**：要在 PDF 里显式标记 regime 决策吗？
