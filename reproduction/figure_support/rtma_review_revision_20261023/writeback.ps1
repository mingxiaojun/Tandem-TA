$ErrorActionPreference = 'Stop'
$taskDir = $PSScriptRoot
$paperDir = [System.IO.Path]::GetFullPath('C:\Users\mingx\Desktop\AI资料同化\论文初稿')
$plan = Get-Content -LiteralPath (Join-Path $taskDir 'delivery_plan.json') -Raw -Encoding utf8 | ConvertFrom-Json
$qa = Get-Content -LiteralPath (Join-Path $taskDir 'QA.json') -Raw -Encoding utf8 | ConvertFrom-Json
if ($qa.status -ne 'PASS' -or $plan.status -ne 'READY') { throw 'Final QA is incomplete.' }
$receiptPath = Join-Path $taskDir 'writeback_receipt.json'
if (Test-Path -LiteralPath $receiptPath) { throw 'A writeback receipt already exists; inspect it before any retry.' }
foreach ($entry in $plan.files) {
    $target = [System.IO.Path]::GetFullPath((Resolve-Path -LiteralPath $entry.target).Path)
    if (-not $target.StartsWith($paperDir + '\', [System.StringComparison]::OrdinalIgnoreCase)) { throw 'Unexpected target path.' }
    if ((Get-FileHash -LiteralPath $entry.source -Algorithm SHA256).Hash.ToLower() -ne $entry.after_sha256) { throw 'Candidate changed after final QA.' }
    if ((Get-FileHash -LiteralPath $entry.target -Algorithm SHA256).Hash.ToLower() -ne $entry.before_sha256) { throw 'Original changed; preserve and rebase first.' }
    if ($entry.kind -in @('main', 'supp')) {
        if ($qa.documents.($entry.kind).sha256 -ne $entry.after_sha256) { throw 'QA does not match the document.' }
        $probe = [System.IO.File]::Open($entry.target, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
        $probe.Dispose()
    }
}
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$backupDir = [System.IO.Path]::GetFullPath((Join-Path $paperDir ('备份\RTMA复核修订前_' + $stamp)))
if (-not $backupDir.StartsWith($paperDir + '\备份\', [System.StringComparison]::OrdinalIgnoreCase)) { throw 'Unexpected backup path.' }
if (Test-Path -LiteralPath $backupDir) { throw 'Backup directory already exists.' }
New-Item -ItemType Directory -Path $backupDir | Out-Null
$records = @()
foreach ($entry in $plan.files) {
    $backup = Join-Path $backupDir ([System.IO.Path]::GetFileName($entry.target))
    Copy-Item -LiteralPath $entry.target -Destination $backup
    if ((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash.ToLower() -ne $entry.before_sha256) { throw 'Backup verification failed.' }
    $records += [pscustomobject]@{kind=$entry.kind; target=$entry.target; source=$entry.source; backup=$backup; before_sha256=$entry.before_sha256; after_sha256=$entry.after_sha256; written=$false}
}
$receipt = @{status='BACKED_UP'; backup=$backupDir; files=$records}
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
foreach ($entry in $records) {
    if ((Get-FileHash -LiteralPath $entry.target -Algorithm SHA256).Hash.ToLower() -ne $entry.before_sha256) { throw 'Original changed after backup.' }
    $probe = [System.IO.File]::Open($entry.target, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    $probe.Dispose()
    Copy-Item -LiteralPath $entry.source -Destination $entry.target -Force
    if ((Get-FileHash -LiteralPath $entry.target -Algorithm SHA256).Hash.ToLower() -ne $entry.after_sha256) { throw 'Write verification failed.' }
    $entry.written = $true
    $receipt.status = 'WRITING'
    $receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
}
$receipt.status = 'PASS'
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptPath -Encoding utf8
Write-Output ('PASS: ' + $records.Count + ' files backed up, written, and hash-verified.')
Write-Output ('Backup: ' + $backupDir)
