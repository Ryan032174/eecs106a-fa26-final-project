param(
    [ValidateSet('plan', 'check', 'run')]
    [string]$Action = 'check',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$wslProject = '/mnt/' + $projectRoot.Substring(0, 1).ToLowerInvariant() + $projectRoot.Substring(2).Replace('\', '/')
$runnerArgs = @($Action)
if ($DryRun) { $runnerArgs += '--dry-run' }
& wsl.exe -d Ubuntu -- bash "$wslProject/residual_ppo/run_benchmark.sh" @runnerArgs
exit $LASTEXITCODE
