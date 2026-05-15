# Proposal: 模型信号扩展整合 — D3/缠论/双底/V3_60m/trader 进主链路

**日期**: 2026-05-15
**关联**: `data_engine.py::L1_quant_filter` 形态轮、`config.py` xg/lbc 段、`docs/features/pipeline-c-d/`、各 `predict_*_today.py`

---

## 1. 现状是什么

### 1.1 已整合（在 L1 形态轮内推理）
| 模型 | 接入位置 | 当前作用 |
|---|---|---|
| **XG (xang-bottom-signal)** | `data_engine.py:3829-3842`，`xg_enabled=True` | `xg_hit` 决定入选 L1 形态轮；`xg_bonus=0` 不加分；main.py 显示 🎯XG 标签 |
| **LBC (local-bottom-classifier)** | `data_engine.py:3847-3859`，`lbc_enabled=True` | `lbc_hit` 决定入选 L1；`lbc_bonus=0` 不加分 |

### 1.2 未整合（仅离线脚本可用）
| 模型 | 推理脚本 | 模型/数据依赖 |
|---|---|---|
| **D3 反向 LBC**（顶部规避） | `predict_reverse_lbc_today.py` | `output/reverse_lbc_model.pkl` (推测，待验证) |
| **缠论买点（CL）** | 离线 `build_chanlun_labels.py` 训练标签 | 需基于 chan/ 模块实时计算 |
| **双底（DB）** | 离线 `build_double_bottom_labels.py` + `train_dblbtm_*.py` | `output/_dblbtm_bayes_trace.pkl` + 推理函数 |
| **Pipeline C/D 元学习器 V3_60m**（生产最优） | `predict_meta_v3_today.py` | `models/meta_model_v3_60m.pkl`（CLAUDE.md 已声明为生产模型） |
| **trader-signals** | `trader_signals.py` + `backtest_trader_signals.py` | 规则信号，无需模型文件 |

### 1.3 主链路与离线推理脱节
- `main.py` 链路 A 只看 L1/L2 的字段（包括已整合的 xg_hit/lbc_hit）。
- 离线脚本 `predict_meta_v3_today.py` 输出独立 CSV/JSON，**不进入选股决策**。
- CLAUDE.md 写"生产元学习器切到 meta_model_v3_60m"——意思是**离线工具的优先模型**，但主链路并未消费它。
- 回测端 `historical_backtest.py` 同样不调用这些离线模型，导致"线上加模型"和"回测验证收益"无法对齐。

## 2. 要达到什么效果

- 主链路 A/B 在选股时同时消费 **D3 / CL / DB / V3_60m / trader** 信号，作为打分加权或硬否决。
- 回测端 `historical_backtest.py` 用相同的推理路径，保证线上线下一致。
- 信号决策可解释：每只入选股票带 `signal_breakdown = {xg, lbc, d3, cl, db, v3_60m, trader}` 字段，便于事后归因。
- 信号开关粒度细：每个模型一个 `enabled` 开关 + 一个 `weight/bonus` 调权，方便独立 A/B。

## 3. 核心设计（待你选两种风格）

### 风格 A：**软加分（low-risk，跟现有 XG/LBC 一致）**

```mermaid
flowchart TD
    A[L1 形态轮] --> B[计算 pattern_score]
    B --> C[XG 命中 +xg_bonus]
    C --> D[LBC 命中 +lbc_bonus]
    D --> E[D3 命中 -d3_penalty 顶部规避]
    E --> F[CL 买点 +cl_bonus]
    F --> G[DB 命中 +db_bonus]
    G --> H[trader 命中 +trader_bonus]
    H --> I[V3_60m 概率 → score 权重重排序<br/>0.x × pattern_score + 0.y × v3_prob_norm]
    I --> J[L1 输出]
```

- 每个模型在 `data_engine.py` 形态轮内插一段（XG/LBC 一样的模式）
- V3_60m 因依赖元特征（其他模型的 hit），在所有 model_hit 计算完后做最终重排序
- 优点：渐进改动，每个模型独立控开关；缺点：pattern_score 累加变成"奖券"，权重难调

### 风格 B：**Borda 级独立通道（high-leverage，结构变化）**

```mermaid
flowchart TD
    A[L1 形态轮] --> B[输出 N 只候选]
    B --> C[L2 排名]
    C --> D[L3 看图]
    D --> E[Borda 融合]
    E -.独立通道.-> F[D3/CL/DB/V3_60m/trader<br/>对所有候选打分]
    F --> E
    E --> G[最终 Top]
```

- 模型在 L1/L2/L3 之外，作为"独立投票通道"汇入 Borda
- 优点：模型权重显式可调；缺点：Borda 通道数从 N 涨到 N+5，结果分布漂移大，需重新校验

倾向 **风格 A** 起步——和现有 XG/LBC 一致，可一个模型一个模型上，每个都能独立回测验证 alpha。

## 4. 关键约束 / 决策（待你回答）

### 4.1 上线顺序（哪个模型先做？）

候选排序（基于现有验证依据）：
1. **V3_60m 元学习器**（CLAUDE.md 已声明生产最优，5y Top 20 命中 18.5%）— 但它消费其他 hit 字段，必须最后
2. **D3 反向 LBC**（CLAUDE.md 已写阈值 0.70）— 防顶部下跌，方向上和 v10 的 L2 硬过滤互补
3. **trader-signals**（规则信号，无模型依赖，最易接）
4. **缠论买点 / 双底** — 需要先确认实时推理 API 稳定

倾向先做 **trader → D3 → V3_60m** 这个顺序，能尽快验证整体框架。

### 4.2 受影响的文件/逻辑点

每个模型一次性需要触及：
- [ ] `config.py` — 加 `<model>_enabled / <model>_weight / <model>_threshold` 三件套
- [ ] `data_engine.py::_run_pattern_track` — 在 LBC 推理后加一段 `<model>` 推理
- [ ] `historical_backtest.py::l1_filter_at_date` — 同步推理逻辑（**必须**保证 backtest 一致）
- [ ] `main.py` — 报告显示 `<model>_hit` 标签
- [ ] `output/<model>_*.pkl` 路径 — 确认线上存在
- [ ] **回测 5y 或 146 天**验证 alpha 后才能默认开 enabled

### 4.3 V3_60m 的特殊性

V3_60m 输入特征包含 `xg_hit_0d / db_hit_0d / cl_hit_0d / rs_hit_0d`（pipeline-c-d/D1_D2_explained.md 已记录），意思是它**依赖**前面所有"hit"信号已经算出来。所以：
- V3_60m 必须在所有底层模型推理之后才能跑（顺序约束）
- L1 形态轮逻辑会变成"两阶段"：阶段 1 跑底层 hits（XG/LBC/D3/CL/DB），阶段 2 跑 V3_60m
- 需要确认 v3 训练时的 hit 定义和实时计算定义对齐（避免特征漂移）

### 4.4 与回测对齐的实操问题

- LBC/XG 推理在 backtest 中**没有用** — 当前回测端是规则形态识别，不调推理模型 → 已有偏差
- 是否先把 backtest 补齐到 data_engine 现状（XG/LBC 推理）再扩展更多模型？
- 还是 backtest 也直接同步加 D3/CL/DB/V3_60m？工作量大但一步到位

倾向**先补齐**：先让 backtest 跟上 XG/LBC（数据已存在 model 文件 + 历史数据），验证回测复现性 → 再扩 D3/V3_60m。

### 4.5 未决问题（需你回答）

1. **风格 A 还是 B**？倾向 A
2. **上线顺序**：trader → D3 → V3_60m 还是按其他顺序？
3. **回测对齐**：先补 XG/LBC 推理到 backtest 验证一致性？还是直接做新模型？
4. **V3_60m 输入特征**：可以接受"两阶段 L1"复杂度吗？
5. **顶部规避（D3）**：作为"否决"(过滤掉) 还是 "减分"？memory 提到 D3 阈值 0.70；超过就排除还是降分？

---

## 实施粒度建议（每个模型一次 milestone）

| 里程碑 | 范围 | 验证标准 |
|---|---|---|
| M1: backtest 补齐 XG/LBC 推理 | 仅回测对齐 | 与最近 146 天 v10 baseline 偏差 < ±0.5pp |
| M2: trader-signals 接入主链路 | config + data_engine + backtest | 146 天 trader_hit 那批的 T+5 胜率 vs 全体 |
| M3: D3 反向 LBC 顶部规避 | 加排除/减分逻辑 | 146 天回测：剔除"v10 选出但被 D3 标顶部"那批后的整体收益 |
| M4: V3_60m 元学习器融合 | 两阶段 L1 + score 重排序 | 5y 回测 Top 20 命中率 ≥ 18.5%（CLAUDE.md 基线） |
