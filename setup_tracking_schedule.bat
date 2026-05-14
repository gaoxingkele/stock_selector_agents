@echo off
REM 设置 Windows 任务计划（无需 Claude）
REM 04-27 / 04-28 / 04-29 周一二三 15:32 自动跑追踪脚本

set PYEXE=python
set PROJECT=D:\aicoding\stock_selector_agents

REM === T+1 周一 ===
schtasks /create /tn "LBC_Tracking_T1" /sc once /sd 2026/04/27 /st 15:32 /tr "cmd /c cd /d %PROJECT% && %PYEXE% track_picks_daily.py --cutoff 20260424 --as-of 20260427 > output\tracking\t1_log.txt 2>&1" /f

REM === T+2 周二 ===
schtasks /create /tn "LBC_Tracking_T2" /sc once /sd 2026/04/28 /st 15:33 /tr "cmd /c cd /d %PROJECT% && %PYEXE% track_picks_daily.py --cutoff 20260424 --as-of 20260428 > output\tracking\t2_log.txt 2>&1" /f

REM === T+3 周三 + 出报告 ===
schtasks /create /tn "LBC_Tracking_T3_Final" /sc once /sd 2026/04/29 /st 15:34 /tr "cmd /c cd /d %PROJECT% && %PYEXE% track_picks_daily.py --cutoff 20260424 --as-of 20260429 --generate-report > output\tracking\t3_log.txt 2>&1" /f

echo.
echo === 已创建 3 个 Windows 计划任务 ===
schtasks /query /tn "LBC_Tracking_T1" /fo LIST | findstr "Status\|Next\|Task"
schtasks /query /tn "LBC_Tracking_T2" /fo LIST | findstr "Status\|Next\|Task"
schtasks /query /tn "LBC_Tracking_T3_Final" /fo LIST | findstr "Status\|Next\|Task"
echo.
echo 撤销命令: schtasks /delete /tn "LBC_Tracking_T1" /f
pause
