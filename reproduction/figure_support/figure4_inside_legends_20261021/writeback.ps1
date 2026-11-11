$ErrorActionPreference = 'Stop'
$taskDir = Split-Path -Parent $PSCommandPath
$receipt = Get-Content -LiteralPath (Join-Path $taskDir 'build_receipt.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$qa = Get-Content -LiteralPath (Join-Path $taskDir 'visual_qa.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$item = $receipt.main
if ($qa.status -ne 'PASS' -or $qa.reviewed_exact_docx_sha256 -ne $item.output_sha256) { throw 'Exact deliverable QA incomplete' }
if ((Get-FileHash -LiteralPath $item.live_source -Algorithm SHA256).Hash.ToLowerInvariant() -ne $item.source_sha256) { throw 'Author source changed; reread before merge' }
if ((Get-FileHash -LiteralPath $item.output -Algorithm SHA256).Hash.ToLowerInvariant() -ne $item.output_sha256) { throw 'Staged version changed' }
$probe = [IO.File]::Open($item.live_source,[IO.FileMode]::Open,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
$probe.Dispose()
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$parent = Split-Path -Parent $item.live_source
$stem = [IO.Path]::GetFileNameWithoutExtension($item.live_source)
$backup = Join-Path $parent ($stem + '_备份_图4图例布局调整前_' + $stamp + '.docx')
if (Test-Path -LiteralPath $backup) { throw 'Backup path already exists' }
Copy-Item -LiteralPath $item.live_source -Destination $backup
if ((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash.ToLowerInvariant() -ne $item.source_sha256) { throw 'Backup verification failed' }
$bundle = Join-Path $parent '图4_图例与柱状图调整_20261021'
if (Test-Path -LiteralPath $bundle) { $bundle += '_' + $stamp }
New-Item -ItemType Directory -Path $bundle | Out-Null
$names = @('Figure04.png','Figure04.pdf','Figure04.svg','Figure04_preview.png','figure_manifest.json','figure04_data.npz','boxplot_data.npz','relief_four_methods.csv','relief_paired_intervals.csv','figure04_numeric_summary.json','图4图注.txt')
foreach ($name in $names) {
    $from = Join-Path (Join-Path $taskDir 'fig04') $name
    $to = Join-Path $bundle $name
    Copy-Item -LiteralPath $from -Destination $to
    if ((Get-FileHash -LiteralPath $from).Hash -ne (Get-FileHash -LiteralPath $to).Hash) { throw 'Figure copy mismatch' }
}
foreach ($name in @('visual_qa.json','更新说明.txt','build_figure4.py')) {
    Copy-Item -LiteralPath (Join-Path $taskDir $name) -Destination (Join-Path $bundle $name)
}
if ((Get-FileHash -LiteralPath $item.live_source -Algorithm SHA256).Hash.ToLowerInvariant() -ne $item.source_sha256) { throw 'Author source changed during backup' }
# Reuse verified Copy-Item plus hash verification after preserving original.
Copy-Item -LiteralPath $item.output -Destination $item.live_source -Force
if ((Get-FileHash -LiteralPath $item.live_source -Algorithm SHA256).Hash.ToLowerInvariant() -ne $item.output_sha256) { throw 'Writeback hash mismatch; original backup preserved' }
$result = [ordered]@{status='PASS';source=$item.live_source;backup=$backup;before_sha256=$item.source_sha256;after_sha256=$item.output_sha256;figure_directory=$bundle;page_count=29;changed_pages=@(16);written_at=(Get-Date -Format o)}
$result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $taskDir 'writeback_receipt.json') -Encoding UTF8
$result | ConvertTo-Json -Depth 5
