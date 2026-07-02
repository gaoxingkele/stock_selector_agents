# Proposal B — FactorGCL 第三路 稀释救回

> 状态：**调查完成，决策=保持 gated-off 等前向数据（2026-06-28）** —— pattern 代理能救回 alpha 但需集中；
> 混合（L2 配额 / L1 footprint）三次证伪；44 天反弹样本 regime 风险大。L2 不启用，靠 C 前向跨 regime 再定。
> gated flags（pattern_proxy/l2_quota/l1_footprint）默认关保留为 A/B 工具。详见 wiki §5-§9。
> 关联：memory `p2b_factorgcl_validated`；report `output/factorgcl_l1_fullpipe_ab.md`

## 1. 现状是什么

- `config.factorgcl_l1_enabled` gated（默认关）。FactorGCL 作 L1 第三路全市场候选生成器。
- **候选层** Top5%/日 OOS-clean T+5 **+1.20%**（超额）。
- **full-pipeline 终选**（经「双轮合并去重 → Phase3 综合排序 → L2 缠论确认 + Top30」）：
  第三路仅 **~1.23 只/日**进终选 ~7 只，T+5 增量稀释到 **+0.14%**。
- 注入打分（`factorgcl_l1.inject_factorgcl_candidates`）：池内 rank → `quant_score [50,100]`，
  使其在 Phase3 综合排序里竞争，不直接碾压双轮。
- 怀疑：第三路 alpha 在「Phase3 综合排序」或「L2 缠论确认」某一步被系统性滤掉
  （FactorGCL picks 是尾部风险/均值回归型，未必有缠论买点 / quant_score 50-100 未必排得过双轮）。

## 2. 要达到什么效果

- 让候选层已验证的 alpha 更多保留到终选，使终选 T+5 从 +0.14% 向 +1.20% 靠拢，
  **且不破坏双轮原有质量**（A/B 兜底）。

## 3. 核心设计

**先诊断定位漏点，再针对性干预 —— 不盲目放宽。**

```mermaid
flowchart TB
  subgraph 诊断[exp_factorgcl_l1_dilution_diag.py]
    D1[重建存活漏斗<br/>Top5%池→L1存活→L2存活] --> D2{在哪步掉得最多?}
  end
  D2 -->|Phase3 综合排序| I1[抬第三路 quant_score 映射上限]
  D2 -->|L2 缠论确认| I2[给 source=factorgcl 部分豁免缠论否决]
  D2 -->|终选名额挤占| I3[终选给 factorgcl 保底配额]
  I1 & I2 & I3 --> AB[四格 A/B 比终选 T+N]
```

存活漏斗（诊断脚本已建，非侵入只读 `run_date` 的 `l1_codes`/`l1_details.source`/`l2_codes`）：

```
Top5% 池(~250) → L1 存活(source=factorgcl) → L2 终选存活(~1.23)
     n_top              N1 (Phase3 后)            N2 (缠论+Top30 后)
```
- A→B 掉得多 → 主漏点在 Phase3 综合排序
- B→C 掉得多 → 主漏点在 L2 缠论确认

### 诊断结果（2026-06-26，`output/factorgcl_l1_dilution_diag.md`，44 日 OOS-clean + gap-fill）

| 阶段 | 只数/日 | 相对上阶段存活 |
|---|---:|---:|
| A. Top5% 池 | 229.9 | — |
| B. L1 存活(source=factorgcl) | 47.4 | 20.6% |
| C. L2 终选存活 | 2.59 | **5.5%** |

进 L1 的第三路 quant_score 中位 **93.4**（[76,100]），几乎霸占 L1 终候选（53.9 中占 47.4 ≈ 88%）。

**B→C 损失（44.8/日）拆分**：
- 死于「连续5日下跌/当日暴跌>7%」硬过滤：**6.91/日（15%）**
- 死于 **Top-N 综合分排序**：**37.93/日（85%，主杀手）**

**⚠️ 更正**：回测 L2（`l2_score_and_rank`）**无缠论** —— `_run_chan_analysis`/`_risk_filter`（缠论卖点否决）
定义了但**从不调用**（行1484"缠论买点确认"是误导性 print）。曾误判为"缠论确认"，实测拆分后纠正。

**根因**：`factorgcl_l1.inject` 给第三路新候选设 `pattern_score=0`。L2 综合分
= quant·0.40 + pattern·0.30 + health·0.20 + vol·0.10（+dual 5）。factorgcl 不是"无形态"而是
"形态轮没评它"，却被当形态最差扣 0.30 权重、又无 dual +5 → 系统性排不进 Top 5-8。

**推论**：救法应针对 **Top-N 综合分排序** —— 给 `source=factorgcl` 一个 **pattern_score 代理**
（按池内 rank 映射，非 0），打中 85% 主杀手。排除"抬 quant_score 映射"（已霸占 L1）；
下跌硬过滤豁免只救 15%、风险高，不优先。

## 4. 关键约束 / 决策

- **必须 gated** + 回测前 `gap_fill` 补 TDX 到近端（裸 TDX 止于 20260422 是回测隐患）。
- **受影响点**：
  - [ ] `factorgcl_l1.inject_factorgcl_candidates` — 若选"抬分映射"
  - [ ] `data_engine` / `historical_backtest` L2 段 — 若选"缠论豁免"或"终选保底配额"
- **救法（诊断已定方向：打中 85% 主杀手 Top-N 排序）**：
  1. **（推荐）pattern_score 代理**：`factorgcl_l1.inject` 给第三路设按池内 rank 映射的 pattern_score（非 0），
     恢复 L2 综合分里被白扣的 0.30 权重。一处改、gated。
  2. 次选 **终选保底配额**：终选 Top-N 给 factorgcl 留 k 名额。
- **受影响点**：
  - [ ] `factorgcl_l1.inject_factorgcl_candidates` — pattern_score 由 0 改 rank 代理（gated）
  - [ ] 新增 config flag（如 `factorgcl_pattern_proxy`，默认关）
  - [ ] 注意 pattern_score 也参与 L1 Phase3 排序与 max_pattern 归一 —— 须确认对 L1 的副作用可接受
- **风险**：给合成 pattern_score 可能让 factorgcl 在 L1 更霸占 → 必须四格 A/B（baseline/A 动态调权/B pattern代理/A+B
  比终选 T+N）兜底，宁缺毋滥。
- **排除**：抬 quant_score 映射（已霸占 L1）；下跌硬过滤豁免（只救 15%、风险高）。
- **诊断脚本**：`exp_factorgcl_l1_dilution_diag.py`（已建，OOS-clean + gap_fill，treatment-only，
  输出 `output/factorgcl_l1_dilution_diag.md`）。
