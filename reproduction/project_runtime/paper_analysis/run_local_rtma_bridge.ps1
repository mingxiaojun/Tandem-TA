param(
    [string]$Python = "E:\miniconda\envs\pytorch\python.exe",
    [string]$ProjectRoot = "H:\TandemDA_ThreeBranch_4Fold",
    [string]$RunTag = "threebranch4_run01",
    [string]$RtmaRoot = "F:\data\RTMA"
)

$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$CacheDir = Join-Path $ProjectRoot "runs\$RunTag\paper_analysis_v1"
$OutputDir = Join-Path $CacheDir "local_rtma_bridge_v1"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable not found: $Python"
}
if (-not (Test-Path -LiteralPath $CacheDir -PathType Container)) {
    throw "Paper-analysis cache not found: $CacheDir"
}
if (-not (Test-Path -LiteralPath $RtmaRoot -PathType Container)) {
    throw "RTMA directory not found: $RtmaRoot"
}

& $Python (Join-Path $ScriptRoot "build_local_rtma_bridge.py") `
    --cache-dir $CacheDir `
    --rtma-root $RtmaRoot `
    --out-dir $OutputDir `
    --overwrite

if ($LASTEXITCODE -ne 0) {
    throw "RTMA bridge failed with exit code $LASTEXITCODE"
}

Write-Output "RTMA bridge complete: $OutputDir"
