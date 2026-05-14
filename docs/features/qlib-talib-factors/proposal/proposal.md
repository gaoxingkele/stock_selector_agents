# Proposal: Qlib / TA-Lib 量化因子引入 — 提升 L1 海选胜率

> 日期：2026-04-20
> 状态：方向已确认（2026-04-20），进入实现
> 影响范围：跨模块（L1 量化轮 / 回测 / 新增因子库）
>
> **优化目标**：L1 T+5 中位数胜率从 **52% → 55%+**
> **路线**：精选 Qlib Alpha158 + TA-Lib 关键因子，独立 `quant_score_v7` 通道做 A/B/C 对比回测

---

## 1. 现状

### 1.1 L1 现有因子
- 量化轮：RPS20 / MA / ATR / 筹码集中度 / 龙虎榜
- 形态轮：双底 / 头肩底 / VCP / 颈线 / 趋势线 (trendln)
- 长线：周线/月线 KDJ+RSI（阶段 1 仅输出字段）

### 1.2 缺失维度
- **日内 K 线结构**（当日实体/影线的相对强度）
- **量价协同**（价格与成交量的相关性、异常放量波动度）
- **趋势干净度**（趋势是平滑还是震荡攀升）
- **时序位置**（时序 RPS、60 日高/低点距今几天）
- **个股趋势强度门控**（震荡区间的形态信号应降权）
- **资金流 RSI**（价量综合的超买超卖）

### 1.3 回测痛点
- 2 年随机 40 日回测：T+5 平均胜率 46.3%，中位数 52.1%，25% 分位 31.7%
- 35% 的日子 T+5 胜率 <40%（拉低平均值）
- 胜率在 T+5/T+20/T+60 各周期相近，但 T+60 收益是 T+5 的 5 倍 → 因子有效但不够"锐利"

---

## 2. 目标效果

### 2.1 期望改进
| 指标 | 当前 (v6) | 目标 |
|---|:---:|:---:|
| T+5 中位数胜率 | 52% | **≥ 55%** |
| T+5 平均胜率 | 46% | **≥ 50%** |
| T+5 胜率 <40% 的日期占比 | 35% | **≤ 25%** |
| 整体因子数量 | ~8 | ~20 |

### 2.2 对比回测（3 组）

| 组 | 新增因子 | 因子总数 | 用意 |
|---|---|:---:|---|
| **A** v6 baseline | — | 8 | 对照基线（已有 `results.json`） |
| **B** 日内+量价核心 | KBAR×6 + CORR + WVMA | 16 | 验证"日内结构+价量协同"的最小增益 |
| **C** 完整因子包 | B + RSQR + Slope + RANK + ADX 门控 + MFI | 21 | 验证全量增益，ADX 做震荡区间降权 |

**通过标准**（任一满足即值得留用）：
- B 或 C 的 T+5 中位数胜率 ≥ 54%（基线 52% → 54%+）
- 极端差日子（胜率 <40%）占比 ≤ 25%
- 月度分布：至少在 3/6 种行情中正向改善

### 2.3 不做的事
- ❌ 不引入完整 Qlib 框架（太重），只抄因子公式用 pandas/numpy 复现
- ❌ 不做 Alpha158 完整 130 维（5 窗口×26 Rolling），只取精选 12 维
- ❌ 不改动现有 `quant_score` 与 v6 基线（独立 `quant_score_v7` 通道）
- ❌ 不做 CDL 60 个烛线形态（A 股实证弱，放到阶段 2 独立小实验筛 Top 5）

---

## 3. 核心设计

### 3.1 因子精选清单（12 个核心 + ADX 门控）

**KBAR 族（日内结构，6 个，零窗口）**
```
KMID  = (C-O)/O                         # 实体方向强度
KLEN  = (H-L)/O                         # 日内振幅
KMID2 = (C-O)/(H-L+eps)                 # 实体占振幅比
KUP   = (H-max(O,C))/O                  # 上影线
KLOW  = (min(O,C)-L)/O                  # 下影线
KSFT  = (2C-H-L)/O                      # 收盘相对日内位置偏移
```

**量价协同（2 个，窗口 20）**
```
CORR  = Corr(C, log(V+1), 20)           # 价量同步度
WVMA  = Std(|ret|×V, 20) / Mean(|ret|×V, 20)   # 放量波动的异常度
```

**趋势回归（2 个，窗口 20）**
```
RSQR  = Rsquare(linear_fit(C, t), 20)   # 趋势"干净度"
Slope = linear_slope(C, 20) / C         # 趋势斜率归一化
```

**时序位置（1 个，窗口 60）**
```
RANK  = percentile_rank(C, 60)          # 当前价在过去 60 日的百分位
```

**TA-Lib 补充（2 个）**
```
ADX   = talib.ADX(H, L, C, 14)          # 趋势强度（用作门控）
MFI   = talib.MFI(H, L, C, V, 14)       # 资金流 RSI
```

### 3.2 评分融合逻辑

**B 组** (`quant_score_v7B`) =
  `0.4 * quant_score_v6`（原有）
  `+ 0.3 * normalize(KBAR6 合成分)`
  `+ 0.3 * normalize(CORR + WVMA 合成分)`

**C 组** (`quant_score_v7C`) =
  `0.35 * quant_score_v6`
  `+ 0.25 * normalize(KBAR6)`
  `+ 0.15 * normalize(CORR + WVMA)`
  `+ 0.10 * normalize(RSQR + Slope + RANK)`
  `+ 0.15 * normalize(MFI)`
  **× ADX 门控系数**（ADX<20 打 0.7 折；ADX>25 保持 1.0；中间线性插值）

> 初始权重为经验猜测，回测后根据单因子贡献度再调。

### 3.3 模块组合图

```mermaid
flowchart TD
    A[std_df OHLCV] --> B[factor_lib.py]
    B --> B1[KBAR 6]
    B --> B2[CORR/WVMA]
    B --> B3[RSQR/Slope]
    B --> B4[RANK]

    A --> C[talib_factors.py]
    C --> C1[ADX]
    C --> C2[MFI]

    B1 --> D[L1 量化轮]
    B2 --> D
    B3 --> D
    B4 --> D
    C1 --> D
    C2 --> D
    D --> E{factor_set?}
    E -->|v6| F1[quant_score 原有]
    E -->|v7B| F2[quant_score_v7B]
    E -->|v7C| F3[quant_score_v7C × ADX门控]
    F1 --> G[形态轮合并 Top 5%]
    F2 --> G
    F3 --> G
```

### 3.4 Checkpoint 机制

`output/backtest_history/checkpoint_v7.json`:
```json
{
  "group": "v7B",
  "started_at": "2026-04-20T15:00:00",
  "completed_dates": ["20240601", "20240603", ...],
  "pending_dates": ["20240605", "20240607", ...],
  "results_path": "output/backtest_history/results_v7B.json"
}
```

- 每跑完 1 日 → 原子 append 结果 + 刷 checkpoint
- 中断后 `--resume` → 读 checkpoint，自动跳过 completed_dates
- 切换组时（B→C）自动识别新组并从头扫 pending

---

## 4. 关键约束 / 决策

### 4.1 已决策
| 点 | 决策 | 理由 |
|---|---|---|
| Qlib 依赖 | **不装 Qlib**，抄公式用 pandas/numpy 实现 | 依赖太重，因子公式单独提取就够 |
| TA-Lib | **试装，失败 pandas 降级** | Windows 需预编译 wheel |
| 嵌入方式 | **独立 `quant_score_v7` 通道** | v6 基线不动，对比干净 |
| 多窗口 | **单窗口 / 最多 3 窗口** | 130 维 Alpha158 全量噪声大，对 A 股不适用 |
| 回测样本 | **60 日随机抽样**（复用现有 `--sample`） | 估时单组 4h，三组总 8h（A 组已有） |
| CDL 形态 | **本轮不做** | 放到阶段 2 独立小实验 |

### 4.2 受影响点

- [ ] `factor_lib.py`（新增）— 12 个因子纯 pandas 实现
- [ ] `talib_factors.py`（新增）— ADX / MFI + 降级版
- [ ] `data_engine.py`（修改）— `L1_quant_filter` 增加 `factor_set` 参数
- [ ] `historical_backtest.py`（修改）— `l1_filter_at_date` 对齐；CLI 加 `--factor-set`；checkpoint 管理
- [ ] `output/backtest_history/checkpoint_v7.json`（新增，运行时生成）
- [ ] `output/backtest_history/results_v7B.json` / `results_v7C.json`（产出）
- [ ] `docs/features/qlib-talib-factors/backtest_report.md`（产出）

### 4.3 风险

1. **因子权重初始估计偏离实际** → 先跑等权版本，事后按单因子 IC 调权
2. **TA-Lib 装不上** → pandas 降级版本 ADX/MFI 速度慢约 3~5 倍，可接受
3. **B/C 组胜率未达标** → 如果 v7B 反而劣化，直接回滚保留 v6；v7C 劣化则保留 v7B
4. **回测耗时超预期** → checkpoint 保证随时可续跑

---

## 5. 下一步

- [x] 用户 review 方向 → **已确认（2026-04-20）**
- [ ] 实现 `factor_lib.py` + `talib_factors.py`
- [ ] L1 v7 通道接入 + checkpoint 机制
- [ ] 跑 B / C 两组 60 日回测
- [ ] 对比报告 + 决定保留哪组
- [ ] 通过则合入主线，成为 L1 v7；不通过则保留代码观察池，不改主线

### 成功后路径
如果 C 组 T+5 中位数胜率 ≥ 55%：
1. 将 `quant_score_v7C` 提升为默认 `quant_score`（v7 发布）
2. 归档 v6 baseline 到 `results_v6_baseline.json`
3. 开阶段 2：CDL 60 个烛线形态预筛 + 多窗口扩展
