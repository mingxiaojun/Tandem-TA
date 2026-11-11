$ErrorActionPreference = 'Stop'
$focusScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$focusBatchRoot = 'H:\TandemDA_ThreeBranch_4Fold\reset_runs\grs_reset_parallel_20261007_v103\local_inference\coverage_matrix_20261011_v1'
$focusLogRoot = Join-Path $focusBatchRoot 'session_logs'
$focusPlan = (Resolve-Path -LiteralPath (Join-Path $focusBatchRoot 'focus_plan.json')).Path
$focusMonitorScript = 'focus_wait.py'
if (Test-Path -LiteralPath (Join-Path $focusBatchRoot 'focus_recovery_receipt.json')) {
    $focusMonitorScript = 'focus_recover.py'
}
$focusSession = 1
do {
    $focusPrefix = Join-Path $focusLogRoot ('focus-{0:D3}' -f $focusSession)
    $focusSession++
} while ((Test-Path -LiteralPath ($focusPrefix + '.out')) -or (Test-Path -LiteralPath ($focusPrefix + '.err')))
$focusArgs = @('-B', '-X', 'utf8', (Join-Path $focusScriptRoot $focusMonitorScript), '--plan', $focusPlan)
$focusProcess = Start-Process -FilePath 'D:\Miniconda3\envs\biasnet\python.exe' -ArgumentList $focusArgs -WorkingDirectory $focusScriptRoot -WindowStyle Hidden -RedirectStandardOutput ($focusPrefix + '.out') -RedirectStandardError ($focusPrefix + '.err') -PassThru
[pscustomobject]@{MonitorPID=$focusProcess.Id;Plan=$focusPlan;Progress=(Join-Path $focusBatchRoot 'focus_progress.json');ErrorLog=($focusPrefix + '.err')} | ConvertTo-Json
