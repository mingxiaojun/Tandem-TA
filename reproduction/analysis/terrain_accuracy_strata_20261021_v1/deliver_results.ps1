$ErrorActionPreference='Stop'
$resultsRoot=Split-Path -Parent $PSCommandPath
$receipt=Get-Content -LiteralPath (Join-Path $resultsRoot 'DELIVERY_RECEIPT.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($receipt.status -ne 'PASS') { throw 'Analysis QA incomplete' }
$paperRoot='C:\Users\mingx\Desktop\AI资料同化\论文初稿'
$destination=Join-Path $paperRoot '地形分组精度比较_20261021'
if (Test-Path -LiteralPath $destination) { throw 'Delivery folder already exists; preserve existing files' }
New-Item -ItemType Directory -Path $destination | Out-Null
$files=@('地形分组精度比较_结果与核查说明.txt','primary_relief_scores.csv','primary_relief_paired_intervals.csv','stratified_scores.csv','paired_RMSE_intervals.csv','scores_by_seed.csv','holdout_terrain_metadata.csv','candidate_group_support.csv','station_group_context.csv','controlled_comparison_audit.csv','actual_training_runs.csv','PROTOCOL_LOCKED.json','AGGREGATION_QA.json','CONTROLLED_COMPARISON_AUDIT.json','DELIVERY_RECEIPT.json')
$copied=@()
foreach ($name in $files) {
    $source=Join-Path $resultsRoot $name
    $target=Join-Path $destination $name
    Copy-Item -LiteralPath $source -Destination $target
    $a=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
    $b=(Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash
    if ($a -ne $b) { throw ('Hash mismatch: '+$name) }
    $copied += [ordered]@{name=$name;sha256=$a.ToLowerInvariant()}
}
$result=[ordered]@{status='PASS';destination=$destination;source=$resultsRoot;files=$copied;written_at=(Get-Date -Format o)}
$result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $resultsRoot 'DESKTOP_DELIVERY.json') -Encoding UTF8
$result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $destination 'PACKAGE_MANIFEST.json') -Encoding UTF8
$result | ConvertTo-Json -Depth 5
