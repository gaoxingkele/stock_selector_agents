# Proposal: 1h 突破型 持续上涨 模型 (Breakout)

**日期**: 2026-05-24
**关联**: [uptrend-1h-pattern-model](../../uptrend-1h-pattern-model/proposal/proposal.md)（M2 兄弟模型，完全复用基础设施）

---

## 1. 现状

- 已上线 M2 uptrend 模型识别"MA5 上拐型持续上涨" — Top 30 命中 80% 是 `ma5_slope_5 ∈ [-2, -9]%`，即**深跌反弹型**
- v10 形态轮的 `trendline_scorer` 已有规则式趋势线突破识别，但未做 ML
- **突破型与深跌反弹型在 entry 时机完全分离**：突破型是"价格已涨过近期高点"，深跌反弹是"MA5 由跌转涨"
- 两种信号叠加可扩大候选池，并提供"高低位 entry"二分覆盖

## 2. 目标

训练独立的 breakout 二分类模型，与 M2 互补：
- **entry**: 价格突破 20 bar 收盘高点 + 量能放大 1.5x
- **正样本**: 突破后段长 ≥ 7 bar + 涨幅 ≥ 15% + entry 回撤 ≥ -3%（与 M2 一致）
- **负样本**: 突破 bar 但失败（"假突破"）
- **预期**: 与 M2 重叠 ≤ 30%，独立 alpha 来源

## 3. 决策表（锁定）

| 项 | 选择 | 理由 |
|---|---|---|
| 1. 突破定义 | `close[t] > max(close[t-20:t])` + `vol[t] > mean(vol[t-5:t]) × 1.5` | close vs close 比 high vs high 抗插针；20 bar 是 1h 频率"近期高点"合理窗口；量能 1.5x 标准阈值 |
| 2. 正样本 | 与 M2 同：段长 ≥ 7 + 涨幅 ≥ 15% + entry 回撤 ≥ -3% | 复用 M2 段定义，方便对比 |
| 3. 负样本 | "形似但失败"：突破 bar 但段长 <7 / 涨幅 <15% / 回撤 <-3% | 学"真突破 vs 假突破"，与 M2 难例策略一致 |
| 4. cluster 处理 | 排除 breakout 自己的 Top 5 入场日 | 政策日突破多为事件驱动，不可复制 |
| 5. 特征 | 复用 M2 的 22 个 1h 技术特征 | 同输入空间便于对比模型差异本质 |
| 6. 切分 | walk-forward train 2024-05~2025-12, test 2026-01~2026-05 | 与 M2 完全对齐 |
| 7. 接入位置 | L1 形态轮 +bonus（风格 A），与 XG/LBC/M2 一致；config `breakout_enabled=False` 默认 | 破坏面小，可回滚 |

## 4. 受影响文件

- [ ] **新** `mine_breakout_features.py` — entry 识别 + 标签 + 特征提取一体
- [ ] **新** `train_breakout_model.py` — 复用 M2 LightGBM 配置
- [ ] **新** `breakout_signal.py` — BreakoutPredictor 推理类
- [ ] **新** `predict_breakout_today.py` — 实盘推理脚本
- [ ] `config.py` — 加 `breakout_enabled / breakout_model_path / breakout_threshold / breakout_bonus`
- [ ] `data_engine.py` — 形态轮加 breakout_hit 字段
- [ ] `historical_backtest.py` — 回测同步
- [ ] **新** `output/breakout_model_M2.pkl` — 训出的模型

## 5. 里程碑

| M | 范围 | 验收 |
|---|---|---|
| M1 | mine_breakout_features.py 一遍跑通 | 训练集 50k+ 正样本，正样本率 1-5% |
| M2 | 训练 LightGBM 测试集评估 | Top 1% precision ≥ 3x baseline |
| M3 | 接入 data_engine + historical_backtest | enabled=False smoke OK |
| M4 | predict_breakout_today.py 实盘 + 与 M2 命中对比 | 重叠 ≤ 30% 证明独立 alpha |

## 6. 关键风险

- **突破后均值回归**：M2 段终点验证 5 bar 内 86% 回撤，突破型大概率相似 — 仓位策略需配套
- **假突破比例高**：A 股 1h 频率"突破后回落"很常见，正样本率可能比 M2 还低
- **量能定义敏感**：1.5x 阈值在低波动期可能过严，需观察样本量；M3 可调
