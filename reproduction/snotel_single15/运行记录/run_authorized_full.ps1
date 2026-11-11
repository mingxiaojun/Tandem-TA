$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$records=$PSScriptRoot
$pythonExe='E:\miniconda\envs\pytorch\python.exe'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUNBUFFERED='1'
Set-Location -LiteralPath $root
$script:stageName='launch'
function Save-State([string]$stage,[string]$state) {
    $value=[ordered]@{status=$state;phase=$stage;updated_UTC=[DateTimeOffset]::UtcNow.ToString('o');pipeline_PID=$PID;python_executable=$pythonExe;output_directory=$root}
    [System.IO.File]::WriteAllText((Join-Path $records 'PIPELINE_STATUS.json'),($value | ConvertTo-Json -Depth 4),[System.Text.UTF8Encoding]::new($false))
}
function Invoke-Stage([string]$name,[string[]]$arguments) {
    $script:stageName=$name
    Save-State $name 'running'
    Write-Output ('STAGE_START=' + $name)
    & $pythonExe -B -u -X utf8 @arguments 2>&1 | Tee-Object -FilePath (Join-Path $records ($name + '.log')) -Append
    if ($LASTEXITCODE -ne 0) { throw ('Stage ' + $name + ' failed with exit code ' + $LASTEXITCODE) }
    Save-State $name 'complete'
}
try {
    $active=@(Get-CimInstance Win32_Process -Filter "name='python.exe' OR name='pythonw.exe'" | Where-Object { $_.CommandLine -match 'run_gpu.py|run_full_pipeline.py|single15_snotel_frozen.*run.py' })
    if ($active.Count -ne 0) { throw 'Another Single15 inference process is already active.' }
    Invoke-Stage 'verify_package' @('verify_package.py')
    Invoke-Stage 'check_inputs' @('check_inputs.py')
    Invoke-Stage 'check_gpu' @('check_gpu.py')
    Invoke-Stage 'pilot' @('run_gpu.py','pilot')
    Invoke-Stage 'confirm_frozen_settings' @((Join-Path $records 'confirm_frozen_settings.py'))
    Invoke-Stage 'full' @('run_gpu.py','full')
    Invoke-Stage 'aggregate' @('aggregate.py')
    Save-State 'compute_and_aggregate' 'complete_pending_independent_audit'
    Write-Output 'FULL_AND_AGGREGATION_COMPLETE'
} catch {
    Save-State $script:stageName 'failed'
    [System.IO.File]::WriteAllText((Join-Path $records 'PIPELINE_FAILURE.txt'),($_ | Out-String),[System.Text.UTF8Encoding]::new($false))
    Write-Error $_
    exit 1
}