# 四方法选股 - 三日跟踪复盘计划

> 基准日: 2026-04-24 (周五收盘)
> 跟踪窗口: **2026-04-27 周一 ~ 2026-04-29 周三**（T+1 至 T+3 交易日）
> 入场假设: 各方法选出股票在 **2026-04-27 开盘**等权买入

## 一、入选股票池（四维度 + 资金流维度）

| 维度 | 股票数 | 来源 CSV |
|---|---:|---|
| LBC Top 20（主力模型）| 20 | `output/lbc_history/lbc_signal_20260424.csv` |
| XG-bull Top 15（XG 触发）| 15 | `output/lbc_history/signal_xgbull_20260424.csv` |
| 双底前驱 Top 20（潜在形态）| 20 | `output/lbc_history/precursor_dblbtm_20260424.csv` |
| Chanlun 前驱 Top 20（下跌笔末端）| 20 | `output/lbc_history/precursor_chanlun_20260424.csv` |
| 去重合计 | ~70 | — |

## 二、每日跟踪指标

### 2.1 价格指标（从 Tushare EOD 拉取）
- `open_t+N` / `close_t+N` / `high_t+N` / `low_t+N` / `vol_t+N`
- 从 **entry_open = open[2026-04-27]** 计算：
  - `ret_close_t+N = (close[t+N] - entry_open) / entry_open × 100%`
  - `max_high_so_far = max(high[t+1..t+N]) / entry_open - 1`
  - `min_low_so_far = min(low[t+1..t+N]) / entry_open - 1`（记最大回撤）
  - `intra_day_swing = (high - low) / open × 100%`

### 2.2 主力资金流
- `daily_main_inflow = buy_lg + buy_elg - sell_lg - sell_elg` (万元)
- `cumulative_inflow = sum(daily_main_inflow)`

### 2.3 成功阈值（借鉴 LBC 训练标签）
| 阶段 | 满足条件 | 含义 |
|---|---|---|
| **达标 3 日**（硬标）| `max_close in [t+1..t+3] > entry × 1.03` **且** `min_low > entry × 0.95` | 3 日内 ≥3% 涨幅且未破 -5% |
| **软达标**（弱标）| `close[t+3] > entry` | 3 日收盘在水上 |
| **止损触发** | `low[t+N] < entry × 0.95` | 盘中破 -5% |
| **快速兑现** | `close[t+1] > entry × 1.05` | 首日 +5% 强势 |

## 三、每日执行流程

### 3.1 三个 EOD 检查点
| 日期 | 动作 | 产出 |
|---|---|---|
| 2026-04-27 周一 15:30 | 拉 T+1 数据 + 主力资金 → 增量更新 | `tracking_t1_20260427.csv` |
| 2026-04-28 周二 15:30 | 拉 T+2 数据 | `tracking_t2_20260428.csv` |
| 2026-04-29 周三 15:30 | 拉 T+3 数据 + **生成三日汇总报告** | `tracking_final_20260429.md` + `.docx` |

### 3.2 自动执行脚本
```bash
# 各日 15:30 后运行
python track_picks_daily.py --cutoff 20260424 --as-of 20260427
python track_picks_daily.py --cutoff 20260424 --as-of 20260428
python track_picks_daily.py --cutoff 20260424 --as-of 20260429 --generate-report
```

## 四、复盘分析维度

### 4.1 方法层面对比
对每个方法计算：
- **命中率**：`硬标达标数 / 总数`
- **T+3 收益均值**：`mean(ret_close_t+3)`
- **T+3 收益中位数**
- **峰值收益均值**：`mean(max_high_so_far_t+3)`
- **平均最大回撤**：`mean(min_low_so_far_t+3)`
- **胜率**（close > entry 的比例，T+1/T+2/T+3 各一组）
- **Sharpe 类指标**：`mean / std`

### 4.2 个股复盘
每只股票给出：
| 维度 | 内容 |
|---|---|
| 基础 | 代码 / 名称 / 收盘价（t+0, t+1, t+2, t+3）|
| 分类 | 所属方法 / 多方法共振标记 |
| 实际表现 | T+1/2/3 收盘收益率 / 最大盘中涨幅 / 最大盘中回撤 |
| 主力资金 | T+1/2/3 每日主力净流入 + 3 日累计 |
| 评级 | 🏆 达标（硬标） / ✅ 软达标 / ⚠️ 平平 / ❌ 止损 |
| 备注 | 模型入选理由与实际表现对照 |

### 4.3 交叉维度分析
- **三重共振股**（LBC ∩ XG ∩ 主力流入）vs 单一维度票 → 共振是否真有溢价？
- **双底形态完成度 vs 实际收益** → 完成度分数是否有预测力？
- **Chanlun proximity 1.0 vs <1.0** → 触底状态与反弹强度相关？
- **主力 3 日流入 > 0 的子集 vs 全部** → 资金确认是否提升命中率？

### 4.4 模型校准数据
- 每只股票记录 **预测概率 p vs 实际标签**，用于未来模型校准
- 建 `model_calibration_20260424.csv` 供后续 hard-negative mining 使用

## 五、最终汇总报告结构

报告文件: `docs/features/local-bottom-classifier/tracking/review_20260424_3day.md`
输出 Word: `D:/BaiduSyncdisk/2026-04/斑节虾/四方法跟踪复盘_20260424.docx`

**目录**:
1. 基准日与选股摘要
2. 每日 EOD 观察（T+1 / T+2 / T+3 独立页）
3. 方法对比总表（命中率 / 收益 / Sharpe）
4. Top 10 表现最佳 + Top 5 表现最差 + Why？
5. 三重共振股专项分析
6. 主力资金流预测力评估
7. 模型校准结论 & 下轮迭代建议

## 六、事后迭代方向

- **模型层**：用校准数据做 `train_end = 20260424` 重训 LBC-B
- **规则层**：如"双底 + 主力流入"子集命中率显著高于纯双底，升级 precursor 评分公式
- **共振层**：若三重共振（仅 603456 九洲药业）实际表现好，建立 "multi-signal confidence score"
- **Chanlun**：校准 delay 参数，用实际数据确认 "proximity = 1.0" 对应真实反弹概率

## 七、风险提示

1. **样本量**：70 只股票 × 3 天样本，统计显著性有限，结论仅供方法迭代参考
2. **不交易不试错**：本计划**仅做数据跟踪与复盘分析**，不假设真实交易
3. **市场环境**：跟踪期可能受宏观事件 / 板块轮动影响，需在报告中标注当期市场状态
4. **主力资金**：Tushare 主力分档数据有一定偏差，不构成绝对买卖依据

## 八、执行清单

- [ ] P1 写 `track_picks_daily.py`（追踪主脚本）— 今日可完成
- [ ] P2 2026-04-27 15:30 跑 T+1 追踪
- [ ] P3 2026-04-28 15:30 跑 T+2 追踪
- [ ] P4 2026-04-29 15:30 跑 T+3 追踪 + 出报告
- [ ] P5 生成 Word 复盘报告，拷到 `D:/BaiduSyncdisk/2026-04/斑节虾/`
