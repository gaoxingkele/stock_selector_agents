# Proposal: 1h MA5 上拐形态 新模型

**日期**: 2026-05-21
**关联**:
- `mine_uptrend_samples.py`（样本挖掘脚本）
- `output/uptrend_samples/` (21518 样本 + 4 个 analysis 报告)
- `data_engine.py::_run_pattern_track`（现有形态轮）
- `historical_backtest.py::l1_filter_at_date`（回测对齐）
- memory `uptrend_1h_sample_mining.md` / `uptrend_cluster_day_finding.md`

---

## 1. 现状是什么

### 1.1 已知数据集

- **21,518 个正样本**（2 年 1h K线扫描，2024-05 ~ 2026-05）
  - 入场条件：MA5(1h) 上拐 + 段长 ≥ 7 bar + 涨幅 ≥ 15% + entry 回撤 ≥ -3%
  - 覆盖 4,884 只非 ST 股票（96.7% 命中率）
- 已含特征：PE_TTM / 总市值 / 基金持仓数 / 行业 / 板块 / cluster_day 标志位

### 1.2 信号正交性（v10 命中率分析）

5286 个样本入场日落在 v10 baseline 回测覆盖期（2025-04 ~ 2026-04）：

| 指标 | 值 |
|---|---|
| v10 L1（Top 5%）命中 | **1.99%** |
| v10 L2（最终选股）命中 | **0.36%** |

→ **v10 几乎完全没抓到这批样本。两个信号空间正交。**

### 1.3 lookahead bias 与真实 alpha 测试

- entry_time 之后 N bar 的前向收益**严重 lookahead biased**（段长中位 24 bar，fwd_5b 还在段内必涨）
- entry_time 之前的特征→预测段起点 才是 alpha 测试，必须 walk-forward 切分

### 1.4 段终点后的均值回归

段终点 (exit_time) 之后 5/10/20/40 bar 的收益：

| Horizon | cluster 胜率 | non-cluster 胜率 | cluster 中位 | non-cluster 中位 |
|---|---|---|---|---|
| 5b | 4.1% | 14.1% | -9.30% | -4.12% |
| 10b | 5.0% | 21.7% | -9.04% | -4.60% |
| 20b | 6.7% | 25.1% | -10.44% | -5.36% |
| 40b | 12.1% | 29.5% | -9.82% | -6.00% |

→ **段终点是强均值回归信号**。这暗示：
- 若用模型识别 entry_time → 应在段长 ≈ 24 bar 时退出（不是 hold T+5/T+20）
- 后续做卖出策略时这是天然的 sell signal

## 2. 要达到什么效果

**核心目标**：训练一个 1h 频率二分类模型，输入"截至 t 时刻的 K 线 + 量价 + 基本面特征"，输出"未来 7+ bar 是否进入持续上涨段（涨 ≥15%）的概率"。

**预期表现**（待回测验证，作为参考目标）：
- T+24 bar（≈ 5 个交易日）正样本 precision ≥ 30%（基线随机猜 21518/5095/2415 ≈ 0.17%）
- 不与 v10 重叠（≤ 20% 候选与 v10 L2 重合）——证明是独立信号源
- 信号触发频次：约 20-30 只/日（与 v10 日均 8.8 只比可扩大候选池）

**进入生产管线方式**：
- 作为 L1 形态轮的第三个通道（与现有"量化轮 + 形态轮"并列）
- 候选股通过现有的 L2/L3 + Borda 融合 进入最终选股
- 不替换现有体系，作为新信号源叠加

## 3. 核心设计

### 3.1 训练流程

```mermaid
flowchart TD
    A[21518 正样本] --> B{cluster 过滤}
    B -->|is_cluster_day=False| C[16676 non-cluster 样本]
    B -->|cluster 样本| Z[分开训练事件型模型 v2]
    C --> D[walk-forward 切分<br/>train: 2024-05~2025-12<br/>test: 2026-01~2026-05]
    D --> E[采样负样本<br/>从 universe 随机 1h bar<br/>排除段内 bar]
    E --> F[entry_time 前 N bar 特征提取]
    F --> G[LightGBM 二分类]
    G --> H[测试集评估<br/>precision/recall/PR-AUC]
    H --> I{符合目标?}
    I -->|是| J[接入 L1 形态轮]
    I -->|否| F
```

### 3.2 特征工程候选

**1h K 线技术特征**（截至 entry_time 之前）：
- MA5/MA10/MA20 趋势状态（上拐前 N bar 形态）
- KDJ / RSI / MACD 多周期
- 量能：放量倍数、量价配合
- 波动率：ATR、近 20 bar 真实波幅

**日线衍生（基本面特征）**：
- 当前 PE_TTM / 市值分桶（与 mv_mode 一致）
- 60 日 max_dd（与 v10 的 L2 硬过滤逻辑一致）
- 当前是否在年线之上 / RPS 排名

**结构特征**：
- 行业（已知地产链 / 通信工业 在 non-cluster 显著偏好）
- cluster_day 历史响应度（该股是否常在政策日跑出，作为 prior）

### 3.3 标签

```
y = 1 if 该 1h bar 在 30 天内有 entry_time 落在它的 ±2 bar 内（去重后）
y = 0 if 该 bar 不属于任何样本的 entry，且最近 60 bar 都不在段内
```

允许 ±2 bar 容差是因为 MA5 上拐的"起点"可以略前略后浮动。

## 4. 关键约束 / 决策

### 4.1 受影响的文件/逻辑点

- [ ] **新文件** `mine_uptrend_features.py` — 特征提取 + 训练集构建
- [ ] **新文件** `train_uptrend_model.py` — LightGBM 训练 + 评估
- [ ] **新文件** `output/uptrend_pattern_model.pkl` — 训出的模型
- [ ] **新文件** `predict_uptrend_today.py` — 单日推理脚本（与现有 predict_*_today.py 风格一致）
- [ ] `data_engine.py::_run_pattern_track` — 加 `uptrend_enabled / uptrend_threshold` 配置项 + 推理调用
- [ ] `historical_backtest.py::l1_filter_at_date` — 同步推理逻辑保证回测一致
- [ ] `main.py` — 选股报告显示 `uptrend_hit` 标签
- [ ] `config.py` — 加 `uptrend_enabled / uptrend_threshold / uptrend_bonus` 三件套

### 4.2 已锁定决策（2026-05-22）

| 项 | 选择 | 理由 |
|---|---|---|
| 1. 训练频率 | **仅 MA5 上拐 bar** | 训练样本量从 1500 万 → ~190 万，推理与 entry 定义对齐 |
| 2. label 容差 | **±2 bar** | 起点可前后浮动；正样本扩到 ~10 万 bar |
| 3. 负样本 | **"形似但失败"难例**：MA5 上拐 bar 但段长 <7 / 涨幅 <15% / entry 回撤 <-3% | 直接学"真涨 vs 假涨"，判别力最强 |
| 4. cluster 处理 | **M1-M3 仅 non-cluster 主模型**；事件模型 + 实时切换器 推到 M4+ | 先证主模型有 alpha，避免沉没成本 |
| 5. 接入位置 | **L1 形态轮 +bonus（风格 A）**，与 XG/LBC/trader 一致 | 破坏面小，可回滚；bonus 可调=权重等价；保留升级路径 |
| 6. 切分 | **walk-forward**：train 2024-05~2025-12, test 2026-01~2026-05 | 1h 时序数据避免泄漏的唯一稳健选择 |

### 4.3 实施粒度建议（按里程碑）

| M | 范围 | 验证标准 |
|---|---|---|
| M1 | 特征提取 + 训练集构建（仅 1h 特征） | 训练样本量 / 负样本采样质量 |
| M2 | LightGBM baseline 训练（仅 non-cluster） | 测试集 PR-AUC ≥ 0.4 |
| M3 | 加入基本面 + 结构特征 | PR-AUC 提升 ≥ 0.05 |
| M4 | 接入 data_engine 形态轮 | 选股报告显示 uptrend_hit |
| M5 | historical_backtest 同步推理 | 60 天回测整体收益不劣化 |

---

**风险提示**：
- 21,518 样本数已含 22.5% cluster (政策日) 噪声 — 若不剔除会过拟合事件
- 段终点强均值回归 → 持仓策略必须配套（不能简单 hold T+5/T+20）
- 1.99% L1 命中说明现有体系完全没看这类形态 — 但反过来也可能 v10 已经"故意"避开（高位上涨 ≠ 优质候选）

待用户回答 4.2 节问题后进入实现。
