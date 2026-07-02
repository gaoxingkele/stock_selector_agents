# 调查与决策进化：FactorGCL 第三路稀释救回 × v10 动态调权

> 类型：调查/决策演进日志（wiki）
> 周期：2026-06-22 ~ 2026-06-27（单会话）
> 关联：`docs/features/factorgcl-dilution/`、`docs/features/v10-dynamic-weight/`
> memory：`factorgcl_dilution_diag`、`dynamic_weight_no_benefit`、`project_python_env`、`p2b_factorgcl_validated`

本文记录**怎么一步步走到结论的**——包括走过的弯路和纠正，比单看结论更有价值（"进化"的意义）。

---

## 0. 背景：三条线并行 + 对比

从"后续做什么实验"出发，锁定三条线一起做并对比：

| 线 | 含义 | flag |
|---|---|---|
| **A 动态调权** | v10 因子权重随滚动 RankICIR 自适应（AlphaForge 思路） | `v10_dynamic_weight` |
| **B FactorGCL 稀释救回** | 第三路候选层 +1.20% alpha 端到端只剩 +0.14%，救回 | `factorgcl_l1_enabled` (+救法 flag) |
| **C 前向收割管道** | 把周度重训/刷权重/前向裁决接进 scheduler 自动积累 | — |

框架共识：A、B 都落到 L2 排序、相互耦合 → 放**同一个四格 A/B**（baseline/A/B/A+B）比终选；
C 是独立的前向轨道，先接管道让数据从现在开始积累。**顺序：先接 C → 再 A/B。**

---

## 1. C 管道（已完成）

`scheduler.py` 新增日度 `factorgcl_score`（工作日17:00，纯观测、独立于生产 flag）
+ 周度 `weekly_maintain`（周日18:00：重训→刷 v10 权重→前向裁决）。只编排现有脚本，零模块内部改动。
**发现的缺口**：原 scheduler 只有 weekly_report，重训/刷权重/forward_eval 根本没自动跑——前向数据一直没在积累。

**激活前提（需人工一次）**：`python scheduler.py --daemon` 或 OS 任务计划按 cron 加 5 个任务，否则时钟不走。

---

## 2. 环境搭建（一个大坑）

跑诊断时发现：**本机没有一个 Python 装着项目依赖**。系统排查后定位：
- 真解释器 = `D:\anaconda3\python.exe`（3.11.7），不是 `python`（Store 存根 exit 49）、不是 `.venv`（空壳）。
- 补装：tushare/akshare/adata/baostock/mplfinance/lightgbm/openai/reportlab/**TA-Lib**/**mootdx**。
- **关键坑**：`mootdx` 必装但**不在 requirements.txt**，缺它 `_init_engine` 抛"TDX 未连接"。
- 回测/诊断路径**不需要 torch/torch_geometric**（只读预算分数表），最难的 torch_geometric 整个跳过。
- PowerShell `*>` 后台会吞 native stderr → 用 `cmd /c "... > log 2>&1"` 才拿得到 traceback。

详见 memory `project_python_env`。

---

## 3. B 诊断：一次误判 + 一次纠正（核心教训）

### 3.1 诊断 v1 —— 误判为"缠论确认"
非侵入重建存活漏斗（treatment-only，只读 run_date 的 l1_codes/l1_details.source/l2_codes）：

```
A. Top5% 池 229.9/日 → B. L1 存活 47.4 (20.6%) → C. L2 终选 2.59 (5.5%)
```

诊断脚本里**硬编码**了一句"B→C 存活 <50% → 主漏点在 L2 缠论确认/Top30"。我据此（错误地）下结论
"主漏点是 L2 缠论否决"，用户也基于此选了"缠论豁免"。

### 3.2 纠正 —— 读代码发现回测 L2 根本没有缠论
准备实现"缠论豁免"前查代码，发现 `historical_backtest.l2_score_and_rank` **没有任何缠论**：
`_run_chan_analysis`/`_risk_filter`（缠论卖点否决）**定义了但从不调用**；行1484"L2=缠论买点确认"
是误导性 print（CLAUDE.md 行1786 也承认 L2 用"代理指标"非真缠论）。

→ **立即停下纠正**（CLAUDE.md：发现不一致立即澄清；报告须忠实）。把诊断脚本加了**子步拆分**重跑。

### 3.3 诊断 v2 —— 精确拆分，真因浮出
B→C 损失（44.8/日）拆分：
- 死于「连续5日下跌/当日暴跌>7%」硬过滤：**6.91/日（15%）**
- 死于 **Top-N 综合分排序：37.93/日（85%，主杀手）**

**真因**：`factorgcl_l1.inject` 给第三路新候选设 `pattern_score=0`。L2 综合分
= quant·0.40 + pattern·0.30 + health·0.20 + vol·0.10（+dual 5）。factorgcl 不是"无形态"，
而是"形态轮没评它"，却被当形态最差扣掉 0.30 权重、又无 dual +5 → 系统性排不进 Top 5-8。

**教训**：诊断里的"定位标签"若是硬编码猜测而非实测，会误导决策。**实测拆分到子步**才靠谱；
动手改前先读真实代码路径（别信 print/文档措辞）。

---

## 4. 救法选型：缠论豁免（作废）→ pattern_score 代理

诊断纠正后，救法对象从"缠论"变成"Top-N 排序"：
- ✅ **pattern_score 代理**：给 factorgcl 按池内 rank 设 pattern_score（=其 quant_score 映射）而非 0，
  恢复被白扣的 0.30 权重。一处改（inject）、gated（`factorgcl_pattern_proxy` 默认关，flag-off 零改动）。
- ❌ 排除"抬 quant_score 映射"（第三路已霸占 L1，中位 qs 93，抬分无效）。
- 次要：下跌硬过滤豁免只救 15%、风险高，不优先。

---

## 5. 五格 A/B + 又一次纠正（look-ahead）

为干净归因，从四格扩成**五格**（加 B0=FactorGCL 原样 proxy0 作参照）：

| 格子 | dyn | fg | proxy | 含义 |
|---|---|---|---|---|
| base | 0 | 0 | 0 | 现状 |
| A_dyn | 1 | 0 | 0 | 仅动态调权 |
| B0 | 0 | 1 | 0 | FactorGCL 原样（复现 +0.14%） |
| B | 0 | 1 | 1 | FactorGCL + pattern 代理救回 |
| AB | 1 | 1 | 1 | 叠加 |

**又抓到一个 look-ahead**：生产的 `v10_dynamic_weights.json` 窗口（20260303..20260529）与 OOS 测试期
（20260330..20260603）重叠——权重"知道"被测期表现。直接用它跑 A_dyn/AB = 未来泄漏。
→ A/B 改成 **point-in-time 现算**（信号日 ret5 须在 cut 前实现，as-of≤20260318）。
（注：这只污染**回测**；生产里 json 永远 as-of-now，本身没问题。）

切换机制（不改生产/不动 config）：dyn→直接设 `factor_lib._v10_w_cache`；fg→env `FACTORGCL_L1`；proxy→env `FACTORGCL_PATTERN_PROXY`。

---

## 6. 五格结果（44 日 OOS-clean，比最终 L2 picks）

| 周期 | base | A_dyn | B0 | **B 救回** | AB |
|---|---|---|---|---|---|
| T+3 | +0.93%/50% | +0.98% | +1.19% | **+1.77%/46%** | +1.77% |
| T+5 | +0.32%/44% | +0.42% | +0.53% | **+1.05%/47%** | +1.08% |
| T+20 | +2.59%/53% | +2.73% | +4.69% | **+9.15%/57%** | +9.18% |

Δ vs base：A 全 horizon ≈0（噪声）；**B−base T+5 +0.73%**；**proxy 净增 B−B0 = T+3 +0.57%/T+5 +0.52%/T+20 +4.46%**。
规模：B 格 factorgcl 入终选 **7.02/共 7.0（100% 挤占）**。

### 三条结论
1. **A 动态调权**：IC 级 +0.011 增益**不传导到终选 alpha**（端到端≈0）→ **不生产化**。
2. **B pattern 代理救回**：收益救回成功（候选层 +1.20% 救回大半），方向验证为真。
3. **但 proxy=qs 太猛 → 100% 挤占**：factorgcl 霸占全部终选、双轮被挤光（"补充"退化成"替代"），
   T+3 胜率 50→46%（尾部反转股低胜率高爆发）。**风险画像变了，非纯改进。**

---

## 7. 决策演进（已被后续推翻 → 见 §9 终局）

- ~~配额上限~~（用户初定 7 选 3-4）→ §7.5 L2 配额失败（挤占在 L1）→ §7.6 L1 footprint 混合证伪。
- 三轮收口后定案见 **§9 终局决策**。

---

## 7.5 配额收口失败 —— 挤占在 L1 不在 L2（2026-06-28）

按"factorgcl 终选配额上限"实现（`config.factorgcl_l2_quota` + l2_score_and_rank gated）并跑配额 A/B
（base / B_noquota / Bq3≤3 / Bq4≤4，`exp_factorgcl_l1_quota_ab.py`）：

| 格子 | 总picks/日 | factorgcl/日 | T+3 | T+5 | T+20 |
|---|---|---|---|---|---|
| base | 7.2 | 0 | +0.93%/50% | +0.32% | +2.59% |
| B_noquota | 7.0 | 7.02 | +1.77% | **+1.05%** | +9.15% |
| Bq3 | **4.6** | 3.0 | +1.58% | **−0.01%** | +7.29% |
| Bq4 | **5.4** | 4.0 | +1.10% | **−0.30%** | +6.68% |

**失败**：①配额版总持仓缩水到 4.6–5.4（非维持 7）——砍掉 factorgcl 后**没有双轮可填补**；
②Bq3/Bq4 的 T+5 反而转负，全面劣于 B_noquota。

**根因（proposal 已 flag 的副作用坐实）**：`pattern_score` 不只进 L2，还参与 **L1 Phase3 排序**。
proxy 分让 factorgcl **在 L1 就把双轮挤光**；到 L2 设配额时双轮早已不在候选池 → 配额只能"缩水"非"换血"。

**结论**：**L2 配额是错的层**。要么接受 B_noquota（收益最好但 100% 集中），
要么把限制下沉到 **L1**（限 factorgcl 在 L1 的 footprint，让双轮活着进 L1），L2 救不回。

**教训追加**：干预要打在**问题发生的层**——稀释虽显于 L2，但*挤占*的根在 L1（因 pattern_score 跨 L1/L2 共用）。

## 7.6 L1 footprint：机制成功但混合证伪 alpha 需集中（2026-06-28）

把限制下沉到 L1 输出（`config.factorgcl_l1_footprint` + L1 Top-N 截断 gated，`exp_factorgcl_l1_footprint_ab.py`）：

| 格子 | L2/日 | fg入终选 | T+3 | T+5 | T+10 | T+20 |
|---|---|---|---|---|---|---|
| base | 7.2 | 0 | +0.93%/50% | +0.32% | +1.77% | +2.59% |
| B_noquota | 7.0 | 7.02 | +1.77%/46% | +1.05% | +1.79% | **+9.15%** |
| BL3 | 7.2 | 2.36 | +1.69%/50% | +0.57% | +0.62% | **−0.43%** |
| BL4 | 7.2 | 3.11 | +1.56%/49% | +0.65% | +0.33% | **−0.40%** |

- **机制成功**：组合回到 ~7 只混合（2-3 factorgcl + 4-5 双轮，非缩水），T+3 胜率回到 50%。
- **但收益塌**：BL3/BL4 **T+10/T+20 转负**（T+20 −0.43% vs B_noquota +9.15%）。换掉 ~4.6 只 factorgcl
  →长周期 alpha 消失。
- **三次收口（L2 配额 / L1 footprint 3 / 4）一致**：用双轮稀释 factorgcl，alpha 即被拖垮。
  factorgcl 超额（尤其 T+10/T+20）需**集中的全 factorgcl 组合**；这 44 天里双轮是净拖累。

**关键结论（收窄为二选一）**：要 alpha → **B_noquota（纯 factorgcl，集中）**；要双轮 → 别让 factorgcl 进 L2。
**"混合"被证伪。**

**⚠️ 强风险提示**：44 天弱反弹样本，factorgcl 是尾部反转型、天然在反弹期发光。
拿 44 天废掉双轮整套机制全压 factorgcl，**regime 风险大**（下跌市可能反转）。
→ 建议先用 C 管道前向积累跨 regime 数据再做替换决策，或 factorgcl 走独立 sleeve（不破坏双轮）。

## 8. 可复用经验（沉淀）

1. **诊断标签别硬编码猜**：实测拆分到子步；动手改前读真实代码路径，别信 print/文档措辞。
2. **IC 级胜出 ≠ 终选胜出**：任何因子/权重改动须再过 full-pipeline 终选 A/B 才算数（稀释普遍存在）。
3. **回测用动态权重必须 point-in-time 现算**：生产 json 是 as-of-now，直接用于回测会 look-ahead 污染。
4. **救回 alpha 要看组合副作用**：收益救回可能以"过度集中 + 胜率下降"为代价，配额/温和化来平衡。
5. **环境**：本机用 `D:\anaconda3\python.exe`；`mootdx` 必装；回测路径不需 torch；用 `cmd` 重定向抓 traceback。
6. **薄样本别做系统级替换**：44 天单 regime 不足以废掉一整套机制；先前向跨 regime 再定。

## 9. 终局决策（2026-06-28，用户已定）

三条线最终处置：

| 线 | 结论 | 处置 |
|---|---|---|
| **A 动态调权** | 干净 OOS 终选 alpha≈0（IC +0.011 不传导） | **不生产化**；`v10_dynamic_weight` 保持默认关 |
| **B FactorGCL 救回** | pattern 代理能救回 alpha 但需集中；混合三次证伪；44 天反弹样本 | **L2 保持 gated-off，等 C 前向跨 regime 数据再定** |
| **C 前向管道** | scheduler 已接（日度打分 + 周度重训/刷权重/前向裁决） | **需人工激活**（daemon / OS 计划任务），否则数据不积累 |

- 实验产物（gated flags：`factorgcl_pattern_proxy` / `factorgcl_l2_quota` / `factorgcl_l1_footprint`）全部
  **默认关、flag-off 零改动**，作为 A/B 工具保留在仓库。
- factorgcl 每日 picks 已由 C 的 `predict_factorgcl_today.py` 产出 `output/factorgcl_picks_<date>.md`
  并被 `forward_eval` 跟踪 → 等于"文件版 sleeve"，可直接 eyeball。
- **复盘条件**：积累下跌/震荡 regime 的前向样本后，重新评估"集中 factorgcl 替代"是否稳健跨 regime。
