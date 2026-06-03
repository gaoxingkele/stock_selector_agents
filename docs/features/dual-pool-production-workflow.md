# Uptrend/Breakout 双池生产工作流

## 状态

当前双池模型用于 1h 级别实盘信号输出，不默认改变主链路排序：

- Uptrend Pool: 深跌反弹型，默认阈值 `config.uptrend_threshold = 0.75`
- Breakout Pool: 突破型，默认阈值 `config.breakout_threshold = 0.25`
- 主链路中 `uptrend_enabled=False`、`breakout_enabled=False`、`bonus=0.0`，启用后优先作为标签展示，不直接加权

## 核心证据

校验报告：`output/breakout_samples/validation_0522_to_0529.md`

实际校验窗口：

- 入场时间：2026-05-22 15:00
- 校验截止：2026-05-28 15:00
- 最长已验证 horizon：`T+20_4d`

关键结果：

| 池子 | 样本 | T+5_1d 胜率 | T+5_1d 中位 | T+5_1d 均值 | T+15_3d 中位 |
|---|---:|---:|---:|---:|---:|
| Uptrend | 150 | 63.3% | +1.71% | +1.91% | -4.61% |
| Breakout | 27 | 33.3% | -1.49% | -1.38% | -6.36% |

解释：

- Uptrend 是主池，T+5_1d 有明确短线 alpha。
- Breakout 是卫星池，高方差，少数大赢家可跑出，但整体 T+5_1d 不稳定。
- 两池持有到 T+15_3d 后都显著回撤，不能按中期趋势模型使用。
- 双池共识当前样本只有 3 只，不能自动视为更高仓位信号。

## 推荐执行纪律

1. 入场：报告生成时点，即信号所在 1h bar。
2. 目标退出：`T+5_1d`，约 1 个交易日后收盘。
3. 止损：`-3%`，与训练 entry 回撤定义对齐。
4. 仓位：Uptrend 主仓 70%，Breakout 卫星仓 30%。
5. 禁止把该信号当中期趋势信号持有到 `T+15_3d` 或更久。

## 生产命令

```bash
python predict_dual_today.py
python predict_dual_today.py --refresh
python predict_dual_today.py --target-date 20260529
python predict_dual_today.py --target-date 20260529 --skip-fundamentals
```

输出：

- `output/dual_picks/dual_picks_YYYYMMDD.md`
- `output/dual_picks/dual_picks_YYYYMMDD_uptrend.parquet`
- `output/dual_picks/dual_picks_YYYYMMDD_breakout.parquet`

脚本默认复用 `output/uptrend_samples/hourly/` 的 1h 缓存；只有加 `--refresh` 时才补数据。

## 主链路展示

启用 `config.uptrend_enabled` 或 `config.breakout_enabled` 后，`data_engine.py` 会在 L1 形态轮产生：

- `uptrend_prob`
- `uptrend_hit`
- `breakout_prob`
- `breakout_hit`

这些字段现在会通过 `main.py::cross_validate_with_l1()` 回填到 Borda 候选，并在文本报告、PDF 总览表和总览图片里显示为 `UT=...` / `BO=...`。

## 后续工程项

- 若新增第 3 个 1h 模型，再抽共享 `feature_extractor.py::extract_22_features(df)`。
- `UptrendPredictor.load_default()` 与 `BreakoutPredictor.load_default()` 已按模型路径做单例缓存，主链路逐票调用不会重复加载模型。
- 如果要让 1h 信号参与排序，应先做回测或实盘 A/B，再调 `uptrend_bonus` / `breakout_bonus`。
