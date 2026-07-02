# Code Review: FactorGCL 稀释调查(gated 救法 A/B) + C 前向管道激活 + wiki 演化约定

**分支**: `feat/factorgcl-dilution-and-forward-pipeline`
**日期**: 2026-07-02
**改动来源**: 未提交更改(工作树，本分支尚无 commit)

## 关联文档

- `docs/wiki/factorgcl-dilution-and-dynamic-weight-investigation.md`（本轮调查演化主记录）
- `docs/features/factorgcl-dilution/proposal/proposal.md`
- `docs/features/v10-dynamic-weight/proposal/proposal.md`
- memory: `factorgcl_dilution_diag`, `dynamic_weight_no_benefit`, `project_python_env`, `wiki_evolution_convention`
- `CLAUDE.md`（新增「方法演化 wiki」约定 + Python 版本同步 3.11.7）

## 改动概览

### 代码文件

| 文件 | 增/删 | 改动摘要 |
|------|:---:|------|
| `config.py` | +12 | 3 个 gated flag：`factorgcl_pattern_proxy`(救法) / `factorgcl_l2_quota` / `factorgcl_l1_footprint`(A/B 工具)，全默认关 |
| `factorgcl_l1.py` | +4/-1 | inject 新候选 pattern_score 由 0 改 `qs if proxy_on else 0`(gated，pattern 代理救回) |
| `historical_backtest.py` | +46 | L1 footprint 上限(l1_filter_at_date) + L2 配额上限(l2_score_and_rank)，均 gated env/config |
| `scheduler.py` | +96/-12 | C 管道：`factorgcl_score`(日度) + `weekly_maintain`(周度) 任务 + daemon 触发 + CLI；顶部 utf-8 reconfigure 修 gbk 崩溃 bug |
| `CLAUDE.md` | +24 | 「方法演化 wiki(强制)」约定；Python 版本 3.14→3.11.7 |

### 新增文件

- 实验脚本(A/B 证据)：`exp_factorgcl_l1_{dilution_diag,fourcell_ab,quota_ab,footprint_ab}.py`
- `register_c_tasks.ps1`（Windows 计划任务注册）
- `docs/wiki/`、`docs/features/{factorgcl-dilution,v10-dynamic-weight}/`

## Review 结果

### 1. 业务目标 — 通过
目标清晰：调查 FactorGCL 第三路候选层 +1.20% alpha 端到端稀释、验证 A 动态调权、激活 C 前向管道。
结论有据（wiki 完整记录），三条线处置明确。

### 2. 架构适配 — 通过
- gated 设计规范：所有生产改动 flag 默认关，flag-off 逐位零改动（已验证 config load 默认值）。
- `pattern_proxy` 放在共享的 `factorgcl_l1.inject_factorgcl_candidates`，data_engine(3957) + historical_backtest 都经它 → 生产/回测对齐。
- scheduler 复用 `_run_script` helper 编排现有脚本，不侵入模块内部。

### 3. Bug 检查 — 注意（1 项，非阻塞）
- **联动缺口**：`factorgcl_l2_quota` / `factorgcl_l1_footprint` 仅实现在 `historical_backtest`，
  **data_engine 生产路径未接**（违反 CLAUDE.md「回测对齐」约定的反向）。config 注释原暗示生产行为。
  - 影响：低——两 flag 默认 0，且 A/B 已证"混合"劣于纯集中 → 决定不生产化。
  - 处置：**已修正 config 注释**，明确标注"仅回测 A/B 工具，data_engine 未接，要生产化须同步补"。
- scheduler gbk 编码 bug（打印子进程 stderr 崩溃并吞真实报错）——**本轮已修**（顶部 utf-8 reconfigure），激活验证复现并确认修复。
- L1/L2 cap 循环逻辑正确（cap-source-fill）；L2 配额致组合缩水是真实实验结果非代码 bug。

### 4. 代码清晰度 — 通过
注释充分（每个 flag/分支标注诊断依据与 A/B 结论），命名清晰（`_fp`/`quota`/`proxy_on` 局部意义明确）。

### 5. KISS — 通过（1 小注意）
L1 footprint 与 L2 quota 是近乎相同的 cap-fill 循环（各 ~8 行），分处两函数、变量上下文不同，内联比抽helper更易读。可接受，不强制合并。

### 6. 单一职责 — 通过
scheduler `_run_script` / `task_factorgcl_score` / `task_weekly_maintain` 职责单一。gated 逻辑各自局部内聚。

### 7. 配置一致性 — 通过（修正后）
- config 3 flag 与代码读取一致（pattern_proxy 双路径生效；l2_quota/l1_footprint 已注明仅回测）。
- scheduler docstring/cron 示例与新增任务、CLI choices、daemon 触发时刻一致（5 任务齐全）。
- `register_c_tasks.ps1` 只注册 2 个 C 任务（factorgcl_score/weekly_maintain），与"激活 C"意图一致；未擅自注册有成本的 pre_market/post_market。

## 总结

改动质量良好，全部生产改动 gated 默认关、flag-off 零副作用，pattern_proxy 生产/回测对齐。
**无"问题"级阻塞**。唯一"注意"级发现（l2_quota/l1_footprint 仅回测未接 data_engine）已通过修正 config 注释消解误导，
且因决定不生产化而无功能风险。scheduler gbk bug 属本轮附带修复。可提交。

建议（非阻塞）：日后若真要生产化任一 cap，须同步补 data_engine 对应 L1/L2 并重跑对齐校验。
