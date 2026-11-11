$ErrorActionPreference = 'Stop'
$inferenceScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$inferenceRoot = 'H:\TandemDA_ThreeBranch_4Fold\reset_runs\grs_reset_parallel_20261007_v103\local_inference'
$inferenceScopePath = Join-Path $inferenceRoot 'active_scope.json'
if (Test-Path -LiteralPath $inferenceScopePath) {
    $inferenceActiveScope = Get-Content -LiteralPath $inferenceScopePath -Raw | ConvertFrom-Json
    if ($inferenceActiveScope.scope -eq 'focus_2026_c100') {
        throw 'Current user scope is seed2026 A_std/B/S15 at100percent coverage. Use start_focus.ps1.'
    }
}
$inferenceFirstPlan = Join-Path $inferenceRoot 'coverage_matrix_20261011_v1\plan.json'
$inferenceNextPlan = Join-Path $inferenceRoot 'coverage_matrix_20261011_v1_remaining\plan.json'
$inferenceLogRoot = Join-Path (Split-Path -Parent $inferenceNextPlan) 'session_logs'
New-Item -ItemType Directory -Path $inferenceLogRoot -Force | Out-Null
$inferenceSession = 1
do {
    $inferencePrefix = Join-Path $inferenceLogRoot ('queue-{0:D3}' -f $inferenceSession)
    $inferenceSession++
} while ((Test-Path -LiteralPath ($inferencePrefix + '.out')) -or (Test-Path -LiteralPath ($inferencePrefix + '.err')))
$inferenceArgs = @('-B', '-X', 'utf8', (Join-Path $inferenceScriptRoot 'queue_after.py'), '--first-plan', $inferenceFirstPlan, '--next-plan', $inferenceNextPlan)
$inferenceProcess = Start-Process -FilePath 'D:\Miniconda3\envs\biasnet\python.exe' -ArgumentList $inferenceArgs -WorkingDirectory $inferenceScriptRoot -WindowStyle Hidden -RedirectStandardOutput ($inferencePrefix + '.out') -RedirectStandardError ($inferencePrefix + '.err') -PassThru
[pscustomobject]@{QueuePID=$inferenceProcess.Id;Progress=(Join-Path $inferenceRoot 'coverage_matrix_all_20261011_progress.json');Log=($inferencePrefix + '.out');ErrorLog=($inferencePrefix + '.err')} | ConvertTo-Json
