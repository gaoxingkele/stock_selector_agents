# 注册 C 前向管道的 Windows 计划任务（关机重启后仍在；当前用户登录时运行，无需管理员）
# 只注册产生【前向数据】的两个任务：factorgcl_score(日度) + weekly_maintain(周度)
#   factorgcl_score  工作日 17:00  全市场 FactorGCL 打分 → output/factorgcl_picks_<date>.md
#   weekly_maintain  周日   18:00  周度重训 + 刷 v10 权重 + forward_eval 前向裁决报告
# 用法: 在本项目目录用 anaconda python 所在环境的 PowerShell 跑:  .\register_c_tasks.ps1
# 卸载: Unregister-ScheduledTask -TaskName "StockSel_factorgcl_score","StockSel_weekly_maintain" -Confirm:$false

$ErrorActionPreference = "Stop"
$py  = "D:\anaconda3\python.exe"
$dir = "D:\aicoding\stock_selector_agents"

if (-not (Test-Path $py))  { throw "找不到解释器 $py" }
if (-not (Test-Path $dir)) { throw "找不到项目目录 $dir" }

$tasks = @(
    @{ Name = "StockSel_factorgcl_score"; Arg = "scheduler.py --task factorgcl_score";
       Trigger = (New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 17:00);
       Desc = "FactorGCL 日度全市场打分(前向数据)" },
    @{ Name = "StockSel_weekly_maintain"; Arg = "scheduler.py --task weekly_maintain";
       Trigger = (New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At 18:00);
       Desc = "周度重训 + 刷 v10 权重 + 前向裁决" }
)

$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
            -DontStopOnIdleEnd -MultipleInstances IgnoreNew

foreach ($t in $tasks) {
    $action = New-ScheduledTaskAction -Execute $py -Argument $t.Arg -WorkingDirectory $dir
    Register-ScheduledTask -TaskName $t.Name -Action $action -Trigger $t.Trigger `
        -Settings $settings -Description $t.Desc -Force | Out-Null
    Write-Output "已注册: $($t.Name)  [$($t.Desc)]"
}

Write-Output ""
Write-Output "== 已注册的 C 任务 =="
Get-ScheduledTask -TaskName "StockSel_*" |
    Select-Object TaskName, State,
        @{N='NextRun';E={ (Get-ScheduledTaskInfo $_.TaskName).NextRunTime }} |
    Format-Table -AutoSize
