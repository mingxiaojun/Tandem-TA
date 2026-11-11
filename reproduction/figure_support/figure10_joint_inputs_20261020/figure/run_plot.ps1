$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:PATH='D:\Miniconda3\envs\qh_weather_lab\Library\bin;D:\Miniconda3\envs\qh_weather_lab;' + $env:PATH
$env:GDAL_DATA='D:\Miniconda3\envs\qh_weather_lab\Library\share\gdal'
$env:PROJ_DATA='D:\Miniconda3\envs\qh_weather_lab\Library\share\proj'
& 'D:\Miniconda3\envs\qh_weather_lab\python.exe' (Join-Path $PSScriptRoot 'plot_figure10.py')
if ($LASTEXITCODE -ne 0) { throw 'Combined SNOTEL Figure 10 rendering failed' }
