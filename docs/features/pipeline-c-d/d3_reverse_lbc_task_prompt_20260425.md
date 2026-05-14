You are working in the repository D:\aicoding\stock_selector_agents.

Start Pipeline D3: Reverse LBC black-swan / sharp selloff identification.

Goal:
1. Train a classifier for "high probability of a large drawdown within the next 5 trading days".
2. Use the classifier as a veto/risk filter for D1/D2 recommendations.
3. Default label: entry at open[d+1], then min(low[d+1..d+5]) / open[d+1] - 1 <= -0.10. Prefer intraday low. If the existing data cannot support low-based labels, fall back to close-based labels and document the limitation.
4. Daily output path: output/lbc_history/reverse_lbc_signals_<cutoff>.csv.
5. Training report path: output/reverse_lbc_metrics.md. Report PR-AUC, P@top1%, P@top5%, and risk recall / false-kill rate inside D1 Meta candidates if possible.

Implementation guidance:
- Prefer reusing the existing LBC causal feature matrix output/bottom_features_B_36m.npz with its date/code arrays.
- Suggested new scripts:
  - build_reverse_lbc_labels.py: build D3 labels and save output/reverse_lbc_labels_36m.parquet or output/reverse_lbc_labels_36m.npz.
  - train_reverse_lbc.py: train a LightGBM risk classifier; save output/reverse_lbc_model.pkl and output/reverse_lbc_metrics.md.
  - predict_reverse_lbc_today.py: run cutoff-day inference and optionally merge risk_p into meta_signal_<cutoff>.csv.
- If existing data is enough, use it directly. Do not rerun long data fetching unless necessary.
- Keep the same time split as D1: train <= 20241231, val <= 20250630, test > 20250630.
- Avoid modifying generated D1/D2 result files. You are not alone in this codebase; do not revert edits made by others.
- If data is missing or the existing file format cannot directly support the target label, build the smallest runnable version first and clearly document limitations in the metrics report.

Completion criteria:
- Implement and run the runnable parts for label building, training, and 20260424 inference.
- Final response must list changed files, key metrics, artifact paths, and remaining risks.
