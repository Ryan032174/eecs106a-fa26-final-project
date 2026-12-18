$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$queueDirectory = Join-Path $projectRoot 'sac\logs\frozen_benchmark'
New-Item -ItemType Directory -Force -Path $queueDirectory | Out-Null
$wslProject = '/mnt/' + $projectRoot.Substring(0, 1).ToLowerInvariant() + $projectRoot.Substring(2).Replace('\', '/')
Set-Location -LiteralPath $projectRoot
& wsl.exe -d Ubuntu -- bash "$wslProject/sac/run_benchmark.sh" *> (Join-Path $queueDirectory 'queue_console.log')
exit $LASTEXITCODE
