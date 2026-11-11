$ErrorActionPreference='Stop'
$taskDir=$PSScriptRoot
$build=Get-Content -LiteralPath (Join-Path $taskDir 'build_receipt.json') -Raw -Encoding utf8 | ConvertFrom-Json
$qa=Get-Content -LiteralPath (Join-Path $taskDir 'QA.json') -Raw -Encoding utf8 | ConvertFrom-Json
if ($qa.status -ne 'PASS') {throw 'Exact deliverables have not passed final QA.'}
$paperDir='C:\Users\mingx\Desktop\AI资料同化\论文初稿'
$keys=@('main','supp')
foreach ($key in $keys) {
    $b=$build.$key
    if ([System.IO.Path]::GetDirectoryName((Resolve-Path -LiteralPath $b.source).Path) -ne $paperDir) {throw 'Unexpected destination.'}
    if ((Get-FileHash -LiteralPath $b.output -Algorithm SHA256).Hash.ToLower() -ne $b.output_sha256) {throw 'Deliverable changed after QA.'}
    if ($qa.documents.$key.sha256 -ne $b.output_sha256) {throw 'QA belongs to another file.'}
    if ((Get-FileHash -LiteralPath $b.source -Algorithm SHA256).Hash.ToLower() -ne $b.source_sha256) {throw 'Author source changed; rebase before writing.'}
    $probe=[System.IO.File]::Open($b.source,[System.IO.FileMode]::Open,[System.IO.FileAccess]::ReadWrite,[System.IO.FileShare]::None)
    $probe.Dispose()
}
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$backupDir=Join-Path $paperDir ('备份\RTMA与Single15主配置修订前_'+$stamp)
New-Item -ItemType Directory -Path $backupDir | Out-Null
$records=@()
foreach ($key in $keys) {
    $b=$build.$key
    $backup=Join-Path $backupDir ([System.IO.Path]::GetFileName($b.source))
    Copy-Item -LiteralPath $b.source -Destination $backup
    if ((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash.ToLower() -ne $b.source_sha256) {throw 'Backup mismatch.'}
    $records += [pscustomobject]@{document=$key;target=$b.source;backup=$backup;before_sha256=$b.source_sha256;after_sha256=$b.output_sha256;written=$false}
}
$figureDir=Join-Path $paperDir '论文配图_RTMA_Single15_20261022'
if (Test-Path -LiteralPath $figureDir) {throw 'Figure destination already exists; do not overwrite.'}
New-Item -ItemType Directory -Path $figureDir | Out-Null
Copy-Item -LiteralPath (Join-Path $taskDir 'original_figures\image1.png') -Destination (Join-Path $figureDir 'Figure01.png')
for ($n=2;$n -le 10;$n++) {
    $num=$n.ToString('00')
    foreach ($ext in @('png','pdf','svg')) {
        $source=Join-Path $taskDir ('figures\fig'+$num+'\Figure'+$num+'.'+$ext)
        $target=Join-Path $figureDir ('Figure'+$num+'.'+$ext)
        Copy-Item -LiteralPath $source -Destination $target
        if ((Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash) {throw 'Figure copy mismatch.'}
    }
}
foreach ($name in @('图注与配图说明.txt','figure_manifest.json')) {Copy-Item -LiteralPath (Join-Path $taskDir $name) -Destination (Join-Path $figureDir $name)}
foreach ($entry in $records) {
    $b=$build.($entry.document)
    if ((Get-FileHash -LiteralPath $entry.target -Algorithm SHA256).Hash.ToLower() -ne $entry.before_sha256) {throw 'Original changed during backup.'}
    $probe=[System.IO.File]::Open($entry.target,[System.IO.FileMode]::Open,[System.IO.FileAccess]::ReadWrite,[System.IO.FileShare]::None)
    $probe.Dispose()
    Copy-Item -LiteralPath $b.output -Destination $entry.target -Force
    if ((Get-FileHash -LiteralPath $entry.target -Algorithm SHA256).Hash.ToLower() -ne $entry.after_sha256) {throw 'Write verification failed.'}
    $entry.written=$true
    @{documents=$records;figures=$figureDir;backup=$backupDir} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $taskDir 'writeback_receipt.json') -Encoding utf8
}
$note='RTMA与Single15修订记录_20261022.txt'
Copy-Item -LiteralPath (Join-Path $taskDir $note) -Destination (Join-Path $paperDir $note)
$records | ConvertTo-Json -Depth 6
Write-Output ('Figures: '+$figureDir)
Write-Output ('Backup: '+$backupDir)
