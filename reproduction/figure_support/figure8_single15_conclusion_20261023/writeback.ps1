$ErrorActionPreference='Stop'
$taskDir=$PSScriptRoot
$qa=Get-Content -LiteralPath (Join-Path $taskDir 'QA.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($qa.status -ne 'PASS') {throw 'Exact document and figure QA is required.'}
$build=Get-Content -LiteralPath (Join-Path $taskDir 'build_receipt.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$assets=Get-Content -LiteralPath (Join-Path $taskDir 'asset_build_receipt.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$paperDir='C:\Users\mingx\Desktop\AI资料同化\论文初稿'
$figureDir=Join-Path $paperDir '论文配图_RTMA_Single15_20261022'
$records=@()
foreach ($key in @('main','supp')) {
    $b=$build.$key
    if ([System.IO.Path]::GetDirectoryName([System.IO.Path]::GetFullPath($b.source)) -ne $paperDir) {throw 'Unexpected Word target.'}
    if ($qa.documents.$key.sha256 -ne $b.output_sha256) {throw 'QA belongs to a different document.'}
    $records += [pscustomobject]@{kind=$key;target=$b.source;output=$b.output;before_sha256=$b.source_sha256;after_sha256=$b.output_sha256;backup='';written=$false}
}
foreach ($b in $assets) {
    if ([System.IO.Path]::GetDirectoryName([System.IO.Path]::GetFullPath($b.source)) -ne $figureDir) {throw 'Unexpected figure target.'}
    $records += [pscustomobject]@{kind='asset';target=$b.source;output=$b.output;before_sha256=$b.sha256;after_sha256=$b.output_sha256;backup='';written=$false}
}
foreach ($entry in $records) {
    if ((Get-FileHash -LiteralPath $entry.target -Algorithm SHA256).Hash.ToLower() -ne $entry.before_sha256) {throw ('Source changed; rebase first: '+$entry.target)}
    if ((Get-FileHash -LiteralPath $entry.output -Algorithm SHA256).Hash.ToLower() -ne $entry.after_sha256) {throw 'Output changed after review.'}
    $probe=[System.IO.File]::Open($entry.target,[System.IO.FileMode]::Open,[System.IO.FileAccess]::ReadWrite,[System.IO.FileShare]::None)
    $probe.Dispose()
}
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$backupDir=Join-Path $paperDir ('备份\图8Single15与结论修订前_'+$stamp)
New-Item -ItemType Directory -Path $backupDir | Out-Null
$backupFigures=Join-Path $backupDir '配图'
New-Item -ItemType Directory -Path $backupFigures | Out-Null
foreach ($entry in $records) {
    $base=$backupDir
    if ($entry.kind -eq 'asset') {$base=$backupFigures}
    $entry.backup=Join-Path $base ([System.IO.Path]::GetFileName($entry.target))
    Copy-Item -LiteralPath $entry.target -Destination $entry.backup
    if ((Get-FileHash -LiteralPath $entry.backup -Algorithm SHA256).Hash.ToLower() -ne $entry.before_sha256) {throw 'Backup hash mismatch.'}
}
foreach ($entry in $records) {
    if ((Get-FileHash -LiteralPath $entry.target -Algorithm SHA256).Hash.ToLower() -ne $entry.before_sha256) {throw 'Source changed during backup.'}
    Copy-Item -LiteralPath $entry.output -Destination $entry.target -Force
    if ((Get-FileHash -LiteralPath $entry.target -Algorithm SHA256).Hash.ToLower() -ne $entry.after_sha256) {throw 'Write verification failed.'}
    $entry.written=$true
    @{status='IN_PROGRESS';files=$records;backup=$backupDir} | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $taskDir 'writeback_receipt.json') -Encoding UTF8
}
@{status='PASS';files=$records;backup=$backupDir} | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $taskDir 'writeback_receipt.json') -Encoding UTF8
Write-Output ('Updated '+$records.Count+' files. Backup: '+$backupDir)
