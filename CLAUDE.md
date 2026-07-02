# A股多智能体选股系统 — Claude Code 项目指南

## 项目概述
双管线 A股选股系统：链路A (LLM 辩论) + 链路B (量化技术分析)，最终 Borda 融合 → 风控 → PDF 报告。

## 技术栈
- **Python 3.11.7**（本机解释器 `D:\anaconda3\python.exe`）, pandas, numpy, scipy, matplotlib, mplfinance
- **数据源**：TDX 本地（D:/tdx），akshare（必须关闭代理），adata
- **形态识别**：pattern_detector.py（迁移自 BennyThadikaran/stock-pattern）
- **缠论**：内置 chan/ 模块
- **LLM**：多 Provider 支持（OpenAI/Claude/Gemini/Doubao/Deepseek/GLM/Kimi/Qwen/Grok 等）
  - Cloubic 路由 + 直连双模式
  - 通过 PANEL_PRIORITY 排序，paneL_size 控制并发数

## 关键文件

| 文件 | 说明 |
|---|---|
| `main.py` | 链路A/B 主入口、命令行参数、所有 P1/P2/P3 逻辑函数 |
| `data_engine.py` | DataEngine：数据采集、L1_quant_filter、L2_score_and_rank、L3_generate_charts |
| `stock_agents.py` | LLM 智能体：MarketRadar、SectorPicker、ModelTask、ChartAnalyst、RiskController 等 |
| `llm_client.py` | LLMClient：多 Provider 调用、call_panel、run_debate |
| `config.py` | Config + ProviderConfig + Cloubic 路由 |
| `pattern_detector.py` | 形态识别模块（双底/头肩底/三角/旗型/VCP + 颈线检测） |
| `trendline_scorer.py` | 趋势线突破评分（trendln库，强突破放量+35分，嵌入L1形态轮） |
| `historical_backtest.py` | 历史回测（与 L1/L2 严格对齐 v6） |
| `verify_patterns.py` | 形态可视化验证工具 |
| `scheduler.py` | 自动化调度（pre_market/post_market/weekly_report） |
| `test_p1_integration.py` | P1 改进项集成测试 |

## 核心架构（v6）

### 链路A 完整流程
```
Step 0   MR 市场雷达 → compute_timing_limits（极度弱势直接观望）
Step 1   板块筛选 SP（cheap_models 可选）
Step 2   股票数据采集
Step 3   L3 看图判定
Step 4   N模型并行 E1-E6 + intra-model 辩论
Step 5   Borda 融合（top_n 受 timing_limits 控制）
Step 5.3 E1-E7 专家辩论（n_top 受 timing_limits）
Step 5.4 A/B 交叉验证（cross_validate_with_l1）
Step 5.45 LLM 幻觉校验（verify_llm_hallucination）
Step 6   个股风控
Step 6.2 交易维度补全（enrich_trade_levels）
Step 6.3 组合风控（portfolio_risk_check）
Step 6.4 多日一致性追踪（track_consecutive_recommendations）
Step 6.5 市场择时硬截断
Step 7   最终报告
```

### L1 v6 双轮并行架构
```
全市场预筛（PE/市值/流动性/连续大阴）
  ↓
  ┌── 并行 ──┐
量化强势轮      形态潜力轮
(RPS/MA/ATR    (双底/头肩底/三角/旗型/
 +筹码集中度    VCP+日线+周线
 +龙虎榜)       +趋势线突破 trendln)
  └── 合并 ──┘
       ↓
   双轮共识+10分
   综合排序 → Top 5%
```

### v10 因子组（2026-05-08 设为默认）

`compose_quant_score_v10`（factor_lib.py）— L2 Tail Risk 主导：
- 0.45 × tail_left_5pct_60d_norm （RankICIR +0.691，全系统最强）
- 0.25 × wvma_norm （L3, RankICIR +0.569，与 L2 ρ=0.27 互补）
- 0.15 × downside_vol_neg_norm （L2 反向，RankICIR -0.567）
- 0.10 × quant_score_v6 兜底
- 0.05 × max_dd_norm

146 天对照（v6 main 同日期集）：T+5 中位胜率 50.7% / 收益 +1.15%（vs v6 50.0%/+1.00%、v8 50.5%/+0.73%）；T+20 +4.28pp 胜率 vs v6（最佳）。

切换：`config.factor_set` 可选 `v6/v8/v10`，默认 `v10`。

### L2 硬过滤（同时启用）

`config.l2_hard_filter_enabled = True` + `l2_max_dd_threshold = -0.25`：60 日最大回撤 < -25% 直接排除。不影响排序，仅作崩盘股预筛。

### 趋势线因子（trendline_scorer.py, 基于 trendln 库）
- **强突破放量(tl>=35)**：2年回测 T+20 胜率 54.6% vs 基准 51.3%（+3.3pp），收益 +3.27% vs +2.21%
- **弱突破/逼近(tl=20)**：边际正效果，T+5 +0.3%
- 反弹启动期效果最好（+6~10pp），普涨期失去区分度
- 不扣分不排除（回测证明看空信号无效）
- 信号覆盖率约 7%，作为形态轮增强因子叠加到 pattern_score

## 常用命令

```bash
# 链路 A（默认）
python main.py

# 链路 B（量化）
python main.py --link b

# 双链路 + 增量缓存复用
python main.py --link both --incremental

# LLM 成本优化（早期阶段用便宜模型）
python main.py --models claude,openai --cheap-models deepseek,glm

# 历史回测
python historical_backtest.py --months 6

# 形态验证
python verify_patterns.py 002460 20260408
python verify_patterns.py --batch

# P1 集成测试
python test_p1_integration.py

# 自动化调度
python scheduler.py --task pre_market   # cron 模式
python scheduler.py --daemon            # 内置循环
```

## 关键约定

- **TDX 数据路径**：D:/tdx
- **akshare 必须关闭代理**：`os.environ['http_proxy']=''` `os.environ['https_proxy']=''`
- **windows shell 用 bash**：本项目用 git bash，不用 cmd
- **L1 数据窗口**：500 日（2 年+），支持周线形态检测
- **回测对齐**：historical_backtest.py 的 l1_filter_at_date / l2_score_and_rank 必须与 data_engine 同步

## 方法演化 wiki（强制）

**`docs/wiki/` 是方法论与实验演化的知识库。每次产生新的方法演化，必须把"依据出处 + 演化思路"写入 wiki。**

触发（满足任一即写）：
- 引入**外部论文 / 开源源码**作为方法参考（必须记 **出处**：论文名+arXiv/会议、repo URL）
- 新增/替换一个**因子、模型、选股逻辑、评分机制**，或对其做方向性调整
- 跑了**对照实验（A/B / 回测）得出采纳或否决结论**
- 调查中发生**重要纠正**（误判→纠正、发现 look-ahead / 数据/代码不一致）

每条 wiki 必须包含：
1. **出处/依据** — 外部参考的可核验来源；内部则指向 memory / commit / 实验脚本
2. **演化思路** — 从"现状/问题"到"为什么这么改"的推理链，含走过的弯路与纠正（弯路比结论更有价值）
3. **结果与结论** — 数据 + 采纳/否决/待定
4. **可复用经验** — 沉淀的教训

文件按主题组织（如 `docs/wiki/<topic>-investigation.md`），随后续演化持续追加，不另起重复文档。
完成后同步更新 memory（`docs/wiki/` 记过程，memory 记结论指针）。

> 机制说明：这是**语义判断**（要判断"是否构成方法演化"），无法用确定性 hook 自动检测，
> 故定为本 CLAUDE.md 强制约定——每会话自动注入上下文，等同常驻触发。

## 重要历史决策

- **L1 v3 → v4 → v5**：从单轮量化打分演进到双轮并行（量化轮+形态轮），解决"底部反转股进不了 Top"的问题
- **L2 v5 重构**：从独立打分改为继承 L1 的 quant_score+pattern_score，避免重复计算
- **形态参数 TOLERANCE=2.0**：A 股波动大，原 stock-pattern 美股标准（1.0）太严
- **HNSD/HNSU 颈线检查**：当前价偏离颈线 > 1.5×avg_bar 直接失效，防止已突破的形态被误判
- **DBOT/DTOP 改用相对 4% 容差**：原 avg_bar 在长期数据上太宽松（10% 误差也通过）
- **BEAR_VETO_THRESHOLD=10 + BEAR_DOMINANT_FLOOR=20**：双层阈值防止下跌中的小整理误判
- **2026-04-30 Pipeline C/D 大清理（基于 5y 回测 + 04-24 跟踪 T+3 实测）**：
  - 生产元学习器切到 `meta_model_v3_60m.pkl`（5y Top 20 命中 18.5% > V3_36m 17.5% > V4-mini 13.3%）
  - **RightSide 全套淘汰**（5y α≈0、T+3 胜率 35%、日均 572 只候选淹没式）
  - **DB 仅取 score ≥ 0.9 高分**（T+3 高分 83% vs 低分 57% 胜）
  - **CL 仅取笔长 ≤ 10 日短笔**，notes 标 +2 日延迟入场（T+3 短笔 67% vs 中笔 33%）
  - **D3 反向 LBC 否决阈值 0.85 → 0.70**（04-24 600410 跌停未拦住）
  - **删除 v4_mini 中 LBC+(DB+RS) 共振奖励**（涉及 RS）；保留 LBC+DB +5、LBC+XG +3
  - `backtest_v4_full.py` 标记弃用（3y 实测 -0.3pp 改善）

## 6 个月回测对比

### v3 → v5（34 共同日期）
- T+3 胜率: v3 39.7% → v5 42.4% (+2.8pp)
- T+3 收益: v3 -1.26% → v5 -0.59% (+0.67%)
- 反弹期最佳：2025-12 49.1%/+1.05%，2026-02 53.1%/+1.50%

### v5 → v6（73 共同日期，2025-10 ~ 2026-04）
- T+3 胜率: v5 44.1% → v6 44.4% (+0.30pp)
- T+3 收益: v5 -0.23% → v6 -0.26% (-0.02%)
- 反弹期改善: 2025-12 +1.2pp，2026-02 +0.6pp
- 解读：筹码集中度因子在反弹期起作用，下跌期影响小；
  龙虎榜在历史回测中无效（akshare 只能拿当下数据），实盘价值更高
