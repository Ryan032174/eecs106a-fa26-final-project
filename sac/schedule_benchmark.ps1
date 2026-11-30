$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$taskName = 'EECS106A-SAC-Frozen-Benchmark'
$scriptPath = Join-Path $PSScriptRoot 'run_benchmark.ps1'
$planPath = Join-Path $PSScriptRoot 'logs\frozen_benchmark\plan.json'
if (-not (Test-Path -LiteralPath $planPath)) { throw 'Create and inspect sac/benchmark.py plan before scheduling.' }
$plan = Get-Content -LiteralPath $planPath -Raw | ConvertFrom-Json
$currentHost = [System.Net.Dns]::GetHostName().Split('.')[0].Replace('_', '').ToLowerInvariant()
if (-not $plan.execution_host -or $plan.execution_host -ne $currentHost) {
    throw "SAC plan must be created/reviewed on this machine ($currentHost); recorded host: $($plan.execution_host)."
}
Write-Host "SAC on $currentHost`: $($plan.jobs.Count) sequential runs, $($plan.total_transitions) transitions."
Write-Host 'At 5-7 hours per million transitions, the full 18M budget takes roughly 90-126 hours plus evaluation.'
$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$powershellPath = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$arguments = '-NoProfile -WindowStyle Hidden -File "' + $scriptPath + '"'
$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing) {
    if ($existing.Actions.Execute -ne $powershellPath -or $existing.Actions.Arguments -ne $arguments) {
        throw 'A different task already uses this name; it was not changed.'
    }
} else {
    $action = New-ScheduledTaskAction -Execute $powershellPath -Argument $arguments -WorkingDirectory $projectRoot
    $triggers = @((New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1)),
                  (New-ScheduledTaskTrigger -AtLogOn -User $identity))
    $principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Principal $principal `
        -Settings $settings -Description 'Six frozen-protocol SAC runs: two tasks, three seeds, 3M steps each; then shared evaluation.' | Out-Null
}
Start-ScheduledTask -TaskName $taskName
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
