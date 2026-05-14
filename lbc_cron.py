#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LBC 日度定时任务
  - 每个交易日 15:30 自动运行
  - 调用 predict_bottom_today.py 生成 Top-20
  - 附带漂移监控指标写入 output/lbc_history/_summary.csv

Windows 计划任务：
  schtasks /create /tn "LBC Daily" /tr "python D:\\aicoding\\stock_selector_agents\\lbc_cron.py" /sc daily /st 15:30

Linux cron：
  30 15 * * 1-5  cd /path/to/stock_selector_agents && python lbc_cron.py
"""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).parent


def is_trading_day(now: datetime) -> bool:
    """粗判：周一到周五（不考虑节假日，真实上线需接交易所日历）"""
    return now.weekday() < 5


def main():
    now = datetime.now()
    if not is_trading_day(now):
        print(f"[LBC cron] {now:%Y-%m-%d} 非工作日，跳过")
        return

    # 运行 predict，默认今日 cutoff
    cmd = [sys.executable, str(BASE_DIR / "predict_bottom_today.py"),
           "--top-n", "20"]
    print(f"[LBC cron] 启动: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(BASE_DIR), capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    print(result.stdout[-2000:] if result.stdout else "")
    if result.returncode != 0:
        print(f"[LBC cron] 失败: rc={result.returncode}")
        print(result.stderr[-2000:] if result.stderr else "")
        sys.exit(result.returncode)

    print(f"[LBC cron] 完成 {now:%Y-%m-%d %H:%M:%S}")


if __name__ == "__main__":
    main()
