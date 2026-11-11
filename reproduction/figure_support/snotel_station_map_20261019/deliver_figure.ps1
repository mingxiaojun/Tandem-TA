$ErrorActionPreference='Stop'
$taskDir=$PSScriptRoot
$destination='C:\Users\mingx\Desktop\AI资料同化\论文初稿\SNOTEL站点分布图_20261019'
if (Test-Path -LiteralPath $destination) { throw 'Output folder already exists; do not overwrite.' }
$audit=Get-Content -LiteralPath (Join-Path $taskDir 'figure_manifest.json') -Raw | ConvertFrom-Json
if ($audit.status -ne 'agent_visual_QA_passed') { throw 'Visual QA has not passed.' }
$files=@('SNOTEL_station_distribution.png','SNOTEL_station_distribution.pdf','SNOTEL_station_distribution.svg','SNOTEL_station_distribution.tiff','图注.txt','README.txt','plot_snotel_map.py','run_plot.ps1','source_audit.json','figure_manifest.json')
New-Item -ItemType Directory -Path $destination | Out-Null
New-Item -ItemType Directory -Path (Join-Path $destination 'source_data') | Out-Null
foreach($name in $files) { Copy-Item -LiteralPath (Join-Path $taskDir $name) -Destination (Join-Path $destination $name) }
foreach($name in @('snotel_stations.csv','terrain_plot_data.npz')) { Copy-Item -LiteralPath (Join-Path $taskDir ('source_data\'+$name)) -Destination (Join-Path $destination ('source_data\'+$name)); $files+=('source_data\'+$name) }
$hashes=[ordered]@{}
foreach($name in $files) {
    $srcHash=(Get-FileHash -LiteralPath (Join-Path $taskDir $name) -Algorithm SHA256).Hash.ToLowerInvariant()
    $dstHash=(Get-FileHash -LiteralPath (Join-Path $destination $name) -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($srcHash -ne $dstHash) { throw ('Copy verification failed: '+$name) }
    $hashes[$name]=$dstHash
}
$receipt=[ordered]@{status='pass';destination=$destination;files=$hashes;input_stations=528;holdout_stations=226;inserted_into_word=$false}
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $taskDir 'delivery_receipt.json') -Encoding utf8
$receipt | ConvertTo-Json -Depth 6
