$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

. (Join-Path $ProjectRoot "tools\Common.ps1")
$Python = Get-ProjectPython -ProjectRoot $ProjectRoot
$DataRoot = Get-PreferenceDataRoot -ProjectRoot $ProjectRoot
$DefaultInputRoot = Join-Path $DataRoot "your_raw_images"
$DefaultOutputRoot = Join-Path $DataRoot "personal_faces"
$Manifest = Join-Path $DefaultOutputRoot "manifest.csv"
$PersonalCheckpoint = Join-Path $ProjectRoot "outputs\face_regressor_personal\best.pt"
$FemaleCheckpoint = Join-Path $ProjectRoot "outputs\face_regressor_female\best.pt"
$RankOutputRoot = Join-Path $ProjectRoot "outputs\rankings"

Write-Host ""
Write-Host "Rank top faces on external pictures" -ForegroundColor Cyan
Write-Host ""

$inputRoot = Read-Host "Raw image folder if re-prepare is needed [$DefaultInputRoot]"
if ([string]::IsNullOrWhiteSpace($inputRoot)) {
    $inputRoot = $DefaultInputRoot
}

$prepare = "n"
if (-not (Test-Path -LiteralPath $Manifest)) {
    $prepare = "y"
} else {
    $prepare = Read-Host "Existing manifest found. Re-prepare faces? y/N"
}
if ($prepare.Trim().ToLowerInvariant() -eq "y") {
    if (-not (Test-Path -LiteralPath $inputRoot)) {
        throw "Input folder not found: $inputRoot"
    }
    & $Python -m scripts.prepare_personal_faces --input-root $inputRoot --output-root $DefaultOutputRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Face preparation failed."
    }
}

if (Test-Path -LiteralPath $PersonalCheckpoint) {
    $Checkpoint = $PersonalCheckpoint
    Write-Host "Using personal preference model." -ForegroundColor Green
} elseif (Test-Path -LiteralPath $FemaleCheckpoint) {
    $Checkpoint = $FemaleCheckpoint
    Write-Host "Personal model not found. Using public female base model." -ForegroundColor Yellow
} else {
    throw "No checkpoint found."
}
Write-Host "Checkpoint: $Checkpoint"

$topN = Read-Host "Top N? [50]"
if ([string]::IsNullOrWhiteSpace($topN)) {
    $topN = "50"
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$RunDir = Join-Path $RankOutputRoot ("top_" + $topN + "_" + $timestamp)
$OutputCsv = Join-Path $RunDir "ranking.csv"

& $Python -m scripts.rank_personal_faces --checkpoint $Checkpoint --manifest $Manifest --output-csv $OutputCsv --copy-dir $RunDir --top-n ([int]$topN)
if ($LASTEXITCODE -ne 0) {
    throw "Ranking failed. No result folder was created."
}
if (-not (Test-Path -LiteralPath $RunDir)) {
    throw "Ranking command finished, but result folder was not created: $RunDir"
}

$ResolvedTempRoot = Resolve-Path -LiteralPath $DefaultOutputRoot -ErrorAction SilentlyContinue
$ExpectedTempRoot = [System.IO.Path]::GetFullPath($DefaultOutputRoot)
if ($null -ne $ResolvedTempRoot -and $ResolvedTempRoot.Path -eq $ExpectedTempRoot) {
    Remove-Item -LiteralPath $ResolvedTempRoot.Path -Recurse -Force
    Write-Host "Deleted temporary ranking crops:" -ForegroundColor Yellow
    Write-Host $ResolvedTempRoot.Path
}

Write-Host ""
Write-Host "Done. Ranking output:" -ForegroundColor Green
Write-Host $RunDir
$HtmlGallery = Join-Path $RunDir "index.html"
if (Test-Path -LiteralPath $HtmlGallery) {
    Start-Process $HtmlGallery
} else {
    Start-Process explorer.exe -ArgumentList "`"$RunDir`""
}
