param([string]$Number)
$ErrorActionPreference='Stop'
$env:PATH='D:\Miniconda3\envs\qh_weather_lab\Library\bin;D:\Miniconda3\envs\qh_weather_lab;' + $env:PATH
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
if ($Number -eq '4') {
  & 'D:\Miniconda3\envs\qh_weather_lab\python.exe' -u -X faulthandler (Join-Path $PSScriptRoot 'build_figure4.py')
} else {
  & 'D:\Miniconda3\envs\qh_weather_lab\python.exe' -u -X faulthandler (Join-Path $PSScriptRoot 'run_plot.py') $Number
}
exit $LASTEXITCODE
