$ErrorActionPreference = 'Stop'
$runScripts = 'H:\TandemDA_ThreeBranch_4Fold\reset_local_inference_c100_bs3_20261012'
$resultRoot = 'H:\TandemDA_ThreeBranch_4Fold\reset_runs\grs_reset_parallel_20261007_v103\local_inference\coverage_matrix_20261011_v1'
$planPath = Join-Path $resultRoot 'all21_c100_batch3_plan_20261012.json'
if (-not (Test-Path -LiteralPath $planPath)) { throw 'Frozen all21 plan is missing.' }
$sessionRoot = Join-Path $resultRoot 'session_logs'
$sessionNumber = 1
do {
    $sessionPrefix = Join-Path $sessionRoot ('all21-controller-{0:D3}' -f $sessionNumber)
    $sessionNumber++
} while ((Test-Path -LiteralPath ($sessionPrefix + '.out')) -or (Test-Path -LiteralPath ($sessionPrefix + '.err')))
$launchArgs = @('-B', '-X', 'utf8', (Join-Path $runScripts 'all21_controller.py'), '--plan', $planPath)
$startedProcess = Start-Process -FilePath 'E:\miniconda\envs\pytorch\python.exe' -ArgumentList $launchArgs -WorkingDirectory $runScripts -WindowStyle Hidden -RedirectStandardOutput ($sessionPrefix + '.out') -RedirectStandardError ($sessionPrefix + '.err') -PassThru
$launchRecord = [pscustomobject]@{
    ControllerPID = $startedProcess.Id
    Plan = $planPath
    Progress = (Join-Path $resultRoot 'all21_c100_progress.json')
    StandardOutput = ($sessionPrefix + '.out')
    ErrorLog = ($sessionPrefix + '.err')
    StartedUTC = [DateTime]::UtcNow.ToString('o')
}
$launchRecord | ConvertTo-Json | Set-Content -LiteralPath ($sessionPrefix + '.launch.json') -Encoding utf8
$launchRecord | ConvertTo-Json
