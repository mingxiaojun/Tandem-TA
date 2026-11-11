$ErrorActionPreference='Stop'
$taskDir=$PSScriptRoot
$build=Get-Content -LiteralPath (Join-Path $taskDir 'build_receipt.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$qa=Get-Content -LiteralPath (Join-Path $taskDir 'final_qa.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$target=$build.main.source
$parent='C:\Users\mingx\Desktop\AI资料同化\论文初稿'
function Get-SharedHash([string]$Path) {
    $stream=[IO.File]::Open($Path,[IO.FileMode]::Open,[IO.FileAccess]::Read,([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
    try {$hash=[Security.Cryptography.SHA256]::Create();try {([BitConverter]::ToString($hash.ComputeHash($stream))).Replace('-','').ToLowerInvariant()}finally{$hash.Dispose()}}finally{$stream.Dispose()}
}
function Get-UnusedPath([string]$Path) {
    if (!(Test-Path -LiteralPath $Path)) {return $Path}
    $suffix=(Get-Date -Format 'HHmmssfff')+'-'+[Guid]::NewGuid().ToString('N').Substring(0,8)
    $stem=[IO.Path]::GetFileNameWithoutExtension($Path)
    $ext=[IO.Path]::GetExtension($Path)
    Join-Path ([IO.Path]::GetDirectoryName($Path)) ($stem+'_'+$suffix+$ext)
}
if ($qa.status -ne 'pass' -or !$qa.visual_qa_complete) {throw 'Final QA incomplete.'}
if ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($target)) -ne $parent) {throw 'Target directory mismatch.'}
if ($qa.output_sha256 -ne $build.main.output_sha256 -or (Get-SharedHash $build.main.output) -ne $qa.output_sha256) {throw 'Final output changed after QA.'}
if ((Get-SharedHash $target) -ne $build.main.source_sha256) {throw 'Author changes detected; remerge required.'}
$exclusive=[IO.File]::Open($target,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::None);$exclusive.Dispose()
$backup=Get-UnusedPath (Join-Path $parent '论文初稿完整版_统一修订版_20261016_备份_图10完整对照更新前_20261020.docx')
$figureDest=Get-UnusedPath (Join-Path $parent '图10_观测新息对照与双站网输入_20261020')
$figureSource=Join-Path $taskDir 'figure'
[IO.Directory]::CreateDirectory($figureDest)|Out-Null
[IO.Directory]::CreateDirectory((Join-Path $figureDest 'source_data'))|Out-Null
$files=@('Figure10.png','Figure10.pdf','Figure10.svg','Figure10.tiff','Figure10_caption.txt','README.txt','plot_figure10.py','run_plot.ps1','source_manifest.json','figure_manifest.json')
$files+=@(Get-ChildItem -LiteralPath (Join-Path $figureSource 'source_data') -File | ForEach-Object {'source_data\'+$_.Name})
$hashes=[ordered]@{}
foreach ($relative in $files) {
    $src=Join-Path $figureSource $relative
    $dst=Join-Path $figureDest $relative
    Copy-Item -LiteralPath $src -Destination $dst
    if ((Get-SharedHash $src) -ne (Get-SharedHash $dst)) {throw ('Figure copy mismatch: '+$relative)}
    $hashes[$relative]=Get-SharedHash $dst
}
$temp=Join-Path $parent ('.codex-figure10-controls-'+[Guid]::NewGuid().ToString('N')+'.tmp')
Copy-Item -LiteralPath $build.main.output -Destination $temp
if ((Get-SharedHash $temp) -ne $qa.output_sha256) {throw 'Staged output mismatch.'}
if ((Get-SharedHash $target) -ne $build.main.source_sha256) {throw 'Author changes detected immediately before replacement.'}
$exclusive=[IO.File]::Open($target,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::None);$exclusive.Dispose()
[IO.File]::Replace($temp,$target,$backup)
if ((Get-SharedHash $target) -ne $qa.output_sha256 -or (Get-SharedHash $backup) -ne $build.main.source_sha256) {throw 'Post-delivery hash mismatch.'}
$noteSource=Join-Path $taskDir '图10完整对照更新记录_20261020.txt'
$noteDest=Get-UnusedPath (Join-Path $parent '图10完整对照更新记录_20261020.txt')
Copy-Item -LiteralPath $noteSource -Destination $noteDest
if ((Get-SharedHash $noteSource) -ne (Get-SharedHash $noteDest)) {throw 'Revision note copy mismatch.'}
$receipt=[ordered]@{status='pass';timestamp=(Get-Date).ToString('o');main=$target;main_sha256=$qa.output_sha256;backup=$backup;backup_sha256=$build.main.source_sha256;figure_directory=$figureDest;figure_hashes=$hashes;revision_note=$noteDest;pages=33;figure10_page=25;layout='2 rows x 2 columns';background_and_zero_controls_retained=$true;analysis_seed_sd_shown=$true;map_data_and_physical_size_preserved=$true;original_font_sizes_preserved=$true;figures_1_to_9_unchanged=$true;formulas_tables_and_supplement_unchanged=$true;new_training_or_inference=$false;visual_qa=$true}
$receipt | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $taskDir 'delivery_receipt.json') -Encoding UTF8
$receipt | ConvertTo-Json -Depth 10
