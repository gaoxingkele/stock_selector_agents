# Pipeline E 战略层 — 开发规划与算法选型

> 撰写: 2026-04-27
> 范围: D2.5 完成后的下一阶段战略性升级
> 目标: 从"局部底/反弹捕捉"升级为"全市场情景感知与组合优化"

---

## 一、Pipeline 全景演进

```
A: LLM 多智能体辩论 (主观)
B: 量化技术 L1/L2/L3 (技术形态)
C: 五方法 ML 选股 (LBC/XG/双底/Chanlun/右侧)
D: 元学习 + 板块共振 + 反向 LBC (融合)
   D2.0 = 时间宽容 + Ablation
   D2.5 = 真实 moneyflow + 概念板块 + Regime
E: 战略层 (本规划)
   E1: LLM 事件流融合
   E2: 跨市场信号
   E3: 强化学习仓位
   E4: 30 分钟级日内信号
   E5: 解释性仪表盘
   E6: 主动学习与自动重训
```

## 二、Pipeline E 五大子任务

### E1 LLM 事件流融合 ⭐⭐⭐

**问题**: 当前 D 系列只看技术 + 资金，**完全忽略基本面事件**。但 A 股大涨/暴跌往往由公告驱动:
- 业绩预告/快报（预增 +50%、预亏 -90%）
- 重大订单/合同
- 大股东增持/减持/回购
- 政策/补贴/招标
- 黑天鹅（商誉减值、立案调查、退市风险）

**算法选择**:
| 方案 | 模型 | 成本 | 优势 |
|---|---|---|---|
| **A. 关键词规则** | 正则 + 词典 | 极低 | 简单可控 |
| **B. BERT 文本分类** | bert-base-chinese 微调 | 中等 | 中文事件识别强 |
| **C. LLM Prompt** | Claude/GPT API | 较高 | 零样本/小样本，处理新事件 |
| **D. 混合**（推荐）| 关键词 + LLM 校验 | 中等 | 平衡成本与质量 |

**实施方案 (D)**:
```
Step 1: 关键词预筛
  - 用 Tushare anns_d (公告) 拉每日所有公告
  - 用 200 关键词字典快速分类（业绩/订单/股权/政策...）

Step 2: LLM 深度分析
  - 对预筛命中的公告，用 Claude/GPT 生成结构化输出:
    {
      "event_type": "业绩预告",
      "polarity": "+",  // +/-
      "magnitude": 0.7,  // 强度 0-1
      "horizon": "T+5",  // 反应窗口
      "summary": "公司业绩预增 80-120%，超市场预期"
    }

Step 3: 转特征
  - event_strength = polarity × magnitude
  - event_recency = 1.0 / (1 + days_since_event / 5)
  - event_score = event_strength × event_recency

Step 4: 加入 Pipeline D
  final = D1*100 + D2*0.3 + 资金*0.5 - D3*50 + E1_event_score*30
```

**预期增量**:
- 业绩预增类事件 → T+1 平均涨 3-5%（业内统计）
- E1 加入后 lift 可再 +30-50%

**模型建议**:
- 起步用 **Claude Haiku 4.5**（快/便宜/中文好）
- 高价值事件升级 **Sonnet 4.6**
- 也可用本地 Qwen2.5-7B（已有缠论/技术经验）

---

### E2 跨市场信号 ⭐⭐

**A+H 联动**:
- 同一公司 A/H 股价差距收窄/扩大 → 套利信号
- H 股领先 A 股 2-3 天的统计规律

**港股科技板块**:
- 腾讯/阿里/小米日线波动 → A 股映射
- 半导体/AI 板块跨市场情绪传导

**外盘**:
- CME 期指夜盘（A50/恒指/SP500）
- 商品（铜/油/金）— 直接相关周期股

**算法**:
```
对每只 A 股候选 ↓
  - 查是否有 H 股代码（Tushare hk_basic 关联）
  - H 股 5 日涨幅 vs A 股 5 日涨幅差
  - 港股科技板块 30 日 beta 计算映射强度
  - 商品对应（铜→江西铜业 / 油→中海油 等映射表）

→ cross_market_score
```

**数据源**: Tushare H 股、CME 期指、商品价格 API

---

### E3 强化学习仓位 ⭐⭐

**问题**: 当前固定仓位 (S+ 2.0×, A 1.5×, B 1.0×) 是静态规则。理想是 **dynamic position sizing** — 根据市场状态、个股波动、组合相关性动态决定。

**算法选择**:
| 方案 | 适用 | 复杂度 |
|---|---|---|
| **PPO** (Proximal Policy Optimization) | 离散动作（满/半/轻/空仓 4 档）| 中 |
| **SAC** (Soft Actor Critic) | 连续动作（仓位 0-100%）| 高 |
| **DQN** | 离散动作 | 低 |
| **MCTS + RL** | 多日决策 | 高 |

**推荐 PPO + 离散 4 档**：
```
State: [final_score, sector_resonance, mf_score, risk_p, market_regime, 
        portfolio_concentration, recent_drawdown, ...]
Action: {满仓 2.0×, 标准 1.0×, 半仓 0.5×, 不入}
Reward: 20 日后 risk-adjusted return
        = (T+20 收益 - max_drawdown) / volatility
```

**训练方式**:
- 历史 3 年模拟交易（每日按 PPO 动作买入/持有/平仓）
- ~750 个 episode
- 优化指标: 年化 Sharpe / 最大回撤

**预期**: 仓位优化能让 Sharpe 提升 15-30%（不是命中率提升，而是更高效利用资金）

---

### E4 30 分钟级日内信号 ⭐

**用途**:
- D3 触发"硬否决"后，是否当日就跑（盘中信号）
- A 级买入是否当日开盘就建仓 vs 等回踩
- 日内盘口变化（资金涌入/出逃）

**数据源**: Tushare `stk_mins(freq='30min')` 已可用

**算法**:
- 30 分钟 K 线 + 量价指标（同 LBC 但短窗）
- 集合竞价资金动向（9:25 开盘前数据已有）
- 早盘 30 分钟强度判断

**实施位置**: 作为 Pipeline D 输出的 **执行层**（不影响选股）：
- D 给定的"今日买入"标的，等 30 分钟级 confirmation
- 例: 早盘走弱 → 推迟到尾盘买；早盘走强 → 立即建仓

---

### E5 解释性仪表盘 ⭐⭐

**痛点**: 当前每天 CSV 输出，看起来很技术化，决策时仍要自己拼凑。

**目标**: Streamlit/Gradio 仪表盘，一站式：

| 板块 | 内容 |
|---|---|
| 今日信号 | Top 20 含分级、推荐仓位、关键 KPI |
| 单股深潜 | 输入代码 → 5 方法雷达图 + SHAP force plot + K线 + 资金流 + 事件流 |
| 组合监控 | 当前持仓 + 实时盈亏 + 止损线提示 |
| 历史复盘 | 过去 30/90 天 D Top 10 实战胜率追踪 |
| 模型健康度 | p_mean、命中率漂移、SHAP 特征贡献变化 |

**技术栈**: Streamlit + plotly + 自动每日刷新

---

### E6 主动学习与自动重训 ⭐

**目标**: Pipeline 自我进化

```
每周 cron:
  1. 收集本周实战命中数据（自动跟踪）
  2. 标记假阳性（推荐了但跌的）+ 假阴性（没推荐但涨的）
  3. 把 hard negatives 加权 ×3 加入训练集
  4. 重训 Meta V3 / 反向 LBC
  5. 与上周模型 A/B 测试
  6. 若新模型 PR-AUC 显著提升 → 自动切换为生产模型
  7. 否则保留旧模型
```

**关键词**: Active learning + Online learning + Champion/Challenger framework

---

## 三、机器学习算法全景规划

### 3.1 已用算法

| 算法 | 用途 | 优劣 |
|---|---|---|
| LightGBM | LBC / Meta / 反向 LBC | 表格数据王者，可解释，快 |
| 1D-CNN (TCN) | LBC TCN 对照 | 时序卷积 |
| Bayesian LR (PyMC) | 双底贝叶斯保险 | 小样本 + 不确定性 |

### 3.2 计划新增算法

| 算法 | 模块 | 时间 | 优先级 |
|---|---|---|---|
| **BERT 微调 / LLM** | E1 事件分类 | 1 周 | 🔥🔥🔥 |
| **PPO** | E3 仓位强化学习 | 1-2 周 | 🔥🔥 |
| **Transformer** | LBC v2 序列模型升级 | 1 周 | 🔥 |
| **Graph NN (GNN)** | 板块/概念图建模 | 2 周 | 中 |
| **Survival Analysis** | 持仓时间最优决策 | 1 周 | 中 |
| **Anomaly Detection (Isolation Forest)** | 黑天鹅 D3 升级 | 0.5 周 | 中 |
| **AutoGluon / TabNet** | 自动调参替代 LGB 调试 | 1 周 | 低 |

### 3.3 推荐组合 (按 ROI)

**Phase E.1 (1-2 月)** — 最高 ROI:
- E1 LLM 事件流融合（混合方案）
- E5 仪表盘
- 准备 E3 RL 训练数据

**Phase E.2 (2-4 月)**:
- E3 PPO 仓位
- E2 跨市场（A+H 起步）
- E6 自动重训

**Phase E.3 (4-6 月)**:
- E4 30 分钟日内
- LBC Transformer 升级
- GNN 图建模

---

## 四、详细开发时间表

### 当前 (本周) — D2.5 三件套
| 任务 | 状态 | 估时 |
|---|---|---|
| A1 拉历史 moneyflow | 🔄 进行中 | 1-2 小时 |
| A2 加 sector 入 Meta | 待开始 | 30 分钟 |
| A3 概念板块数据 | 待开始 | 30 分钟 |
| A4 Meta V3 重训 + Ablation | 待开始 | 30 分钟 |
| 04-24 综合实测 + Word | 待开始 | 30 分钟 |

### 下周 — D2.5 收尾 + Pipeline E 启动
| 任务 | 估时 |
|---|---|
| 三日跟踪复盘（cron 自动）| 跟踪期 |
| Regime 自适应（牛/熊/震荡 3 模型）| 1 天 |
| 龙虎榜 + 北向资金叠加 | 1 天 |
| **E5 仪表盘 v0**（Streamlit MVP）| 2 天 |

### 月内 — Pipeline E 起步
| 任务 | 估时 |
|---|---|
| **E1 LLM 事件流（关键词预筛 + Claude Haiku 校验）**| 3-5 天 |
| 困难样本挖掘 + 自动重训 | 2 天 |
| ATR 动态止盈止损 | 1 天 |

### 1-2 月 — Pipeline E 主线
| 任务 | 估时 |
|---|---|
| **E3 PPO 仓位（离散 4 档）**| 1 周 |
| **E2 跨市场（A+H 起步）**| 3-5 天 |
| LBC Transformer 升级（对照 LGB）| 1 周 |
| E6 Champion/Challenger 框架 | 3 天 |

### 3-6 月 — Pipeline E 战略
| 任务 | 估时 |
|---|---|
| E4 30 分钟日内信号 | 2 周 |
| E2 完整跨市场（CME + 商品 + 港股）| 2 周 |
| GNN 板块/概念图建模 | 2 周 |
| Survival Analysis 持仓时间优化 | 1 周 |
| 全栈 E5 仪表盘 + 实时监控 | 2 周 |

---

## 五、技术债与风险

### 已知技术债
1. **mf_proxy 实验失败** — 必须上 V2 真实历史 moneyflow（A1 进行中）
2. **D3 阈值固定** — 应改为滚动百分位
3. **Meta v2 评估时 5d 数据不足** — 需累积 cron 历史信号 CSV
4. **行业字段乱码** — stock_basic 中文有编码问题，已用 Tushare 实时拉

### 新阶段风险
1. **LLM 调用成本** — E1 每日 ~100 公告 × Claude Haiku ≈ $0.5/天，可控
2. **RL 训练不稳定** — PPO 在金融市场上 reward sparse，可能需要奖励 reshape
3. **样本量限制** — Transformer 需要大数据，A 股 3 年只有 ~150 万样本，可能不够
4. **过拟合风险** — 模型越复杂越容易过拟合 test，必须严格 walk-forward

### 控制策略
- 每个新模块都做 **Ablation 量化贡献**（D2.0 已建立此 SOP）
- 禁止把 Pipeline E 直接覆盖 Pipeline D，永远 **Champion/Challenger A/B 测试**
- 任何模型上线前必须 **三日跟踪验证**

---

## 六、产物计划

| 模块 | 关键产物 |
|---|---|
| E1 | `event_features.parquet`, `event_classifier.pkl`, `predict_event_today.py` |
| E2 | `cross_market_features.parquet`, `predict_cross_market.py` |
| E3 | `rl_position_model.pt`, `simulate_portfolio.py`, `tune_ppo.py` |
| E4 | `intraday_30min_features.parquet`, `predict_intraday.py` |
| E5 | `dashboard.py`（Streamlit）, `dashboard_README.md` |
| E6 | `auto_retrain.py`, `champion_challenger.py` |

---

## 七、最高优先级排序（综合 ROI）

| Rank | 任务 | 阶段 | ROI 预期 | 时间 |
|---|---|---|---|---|
| 🥇 1 | **A1 真实 moneyflow + Meta V3** | D2.5 | PR-AUC +10-20% | 1 天 |
| 🥈 2 | **E5 仪表盘 v0** | E | 决策效率 +200% | 2 天 |
| 🥉 3 | **E1 LLM 事件流（关键词版起步）** | E | lift +30-50% | 3 天 |
| 4 | A3 概念板块 | D2.5 | +5-10% | 1 天 |
| 5 | D2.5 Regime 自适应 | D2.5 | regime 切换期 +30% | 1 天 |
| 6 | E3 PPO 仓位 | E | Sharpe +15-30% | 1 周 |
| 7 | E6 自动重训 | E | 长期可维护性 | 3 天 |
| 8 | E2 跨市场 (A+H) | E | 边际信号 +5-10% | 3-5 天 |
| 9 | LBC Transformer 升级 | E | 待验证 | 1 周 |

---

## 八、本周计划 (锁定)

| 周一 (今天) | A1 moneyflow 拉取 + A3 概念板块 + B Pipeline E 规划文档 |
| 周二 | A2 加 sector 入 Meta + A4 Meta V3 重训 |
| 周三 | 三日跟踪 cron 复盘报告 + D2.5 综合 04-24 重测 |
| 周四 | E5 仪表盘 v0 设计 + Streamlit 框架 |
| 周五 | 周复盘 + Pipeline E1 启动准备 |
