param(
    [string]$Plan = 'H:\TandemDA_ThreeBranch_4Fold\reset_runs\grs_reset_parallel_20261007_v103\local_inference\coverage_matrix_20261011_v1\plan.json'
)
$ErrorActionPreference = 'Stop'
$inferencePlanPath = (Resolve-Path -LiteralPath $Plan).Path
$inferenceBatchRoot = Split-Path -Parent $inferencePlanPath
$inferenceScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$inferenceScopePath = Join-Path (Split-Path -Parent $inferenceBatchRoot) 'active_scope.json'
if (Test-Path -LiteralPath $inferenceScopePath) {
    $inferenceActiveScope = Get-Content -LiteralPath $inferenceScopePath -Raw | ConvertFrom-Json
    if ($inferenceActiveScope.scope -eq 'focus_2026_c100') {
        & (Join-Path $inferenceScriptRoot 'start_focus.ps1')
        return
    }
}
$inferencePython = 'D:\Miniconda3\envs\biasnet\python.exe'
$inferenceLogRoot = Join-Path $inferenceBatchRoot 'session_logs'
New-Item -ItemType Directory -Path $inferenceLogRoot -Force | Out-Null
$inferenceSessionIndex = 1
do {
    $inferencePrefix = Join-Path $inferenceLogRoot ('session-{0:D3}' -f $inferenceSessionIndex)
    $inferenceSessionIndex++
} while ((Test-Path -LiteralPath ($inferencePrefix + '.out')) -or (Test-Path -LiteralPath ($inferencePrefix + '.err')))
$inferenceArguments = @('-B', '-X', 'utf8', (Join-Path $inferenceScriptRoot 'batch.py'), 'run', '--plan', $inferencePlanPath)
$inferenceProcess = Start-Process -FilePath $inferencePython -ArgumentList $inferenceArguments -WorkingDirectory $inferenceScriptRoot -WindowStyle Hidden -RedirectStandardOutput ($inferencePrefix + '.out') -RedirectStandardError ($inferencePrefix + '.err') -PassThru
[pscustomobject]@{
    DriverPID = $inferenceProcess.Id
    Plan = $inferencePlanPath
    Progress = Join-Path $inferenceBatchRoot 'progress.json'
    Log = $inferencePrefix + '.out'
    ErrorLog = $inferencePrefix + '.err'
} | ConvertTo-Json
