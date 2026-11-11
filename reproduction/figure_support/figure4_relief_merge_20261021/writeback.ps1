$ErrorActionPreference = 'Stop'
$taskDir = Split-Path -Parent $PSCommandPath
$receipt = Get-Content -LiteralPath (Join-Path $taskDir 'build_receipt.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$qa = Get-Content -LiteralPath (Join-Path $taskDir 'visual_qa.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($qa.status -ne 'PASS' -or $qa.reviewed_exact_docx_sha256 -ne $receipt.main.output_sha256) { throw 'Exact deliverable QA incomplete' }
$source = $receipt.main.live_source
$staged = $receipt.main.output
$currentHash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
$stagedHash = (Get-FileHash -LiteralPath $staged -Algorithm SHA256).Hash.ToLowerInvariant()
if ($currentHash -ne $receipt.main.source_sha256) { throw 'Author source changed; reread before merge' }
if ($stagedHash -ne $receipt.main.output_sha256) { throw 'Staged file differs from verified version' }
$probe = [IO.File]::Open($source, [IO.FileMode]::Open, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
$probe.Dispose()
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$parent = Split-Path -Parent $source
$backup = Join-Path $parent ('论文初稿完整版_统一修订版_20261016_备份_图4合并前_' + $stamp + '.docx')
if (Test-Path -LiteralPath $backup) { throw 'Backup already exists' }
Copy-Item -LiteralPath $source -Destination $backup
if ((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash.ToLowerInvariant() -ne $receipt.main.source_sha256) { throw 'Backup hash mismatch' }
if ((Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant() -ne $receipt.main.source_sha256) { throw 'Author source changed during backup' }
Copy-Item -LiteralPath $staged -Destination $source -Force
$finalHash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
if ($finalHash -ne $receipt.main.output_sha256) { throw 'Writeback hash mismatch; backup preserved' }
$figureDest = Join-Path $parent '图4_合并地形分组_20261021'
if (Test-Path -LiteralPath $figureDest) { $figureDest += '_' + $stamp }
New-Item -ItemType Directory -Path $figureDest | Out-Null
$figureSrc = Join-Path $taskDir 'figure4'
$files = @('Figure04.png','Figure04.pdf','Figure04.svg','Figure04_preview.png','图4图注.txt','primary_relief_scores.csv','primary_relief_paired_intervals.csv','figure_manifest.json')
foreach ($name in $files) {
    $from = Join-Path $figureSrc $name
    $to = Join-Path $figureDest $name
    Copy-Item -LiteralPath $from -Destination $to
    if ((Get-FileHash -LiteralPath $from).Hash -ne (Get-FileHash -LiteralPath $to).Hash) { throw 'Figure delivery mismatch' }
}
Copy-Item -LiteralPath (Join-Path $taskDir 'build_figure4.py') -Destination $figureDest
Copy-Item -LiteralPath (Join-Path $taskDir 'plot_new_row.py') -Destination $figureDest
Copy-Item -LiteralPath (Join-Path $taskDir 'visual_qa.json') -Destination $figureDest
$result = [ordered]@{status='PASS';delivered=$source;backup=$backup;figure_directory=$figureDest;before_sha256=$currentHash;after_sha256=$finalHash;page_count=$qa.page_count;original_panels_and_fonts_preserved=$true;written_at=(Get-Date -Format o)}
$result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskDir 'writeback_receipt.json') -Encoding UTF8
$result | ConvertTo-Json
