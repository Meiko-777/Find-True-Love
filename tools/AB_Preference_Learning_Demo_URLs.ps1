$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

. (Join-Path $ProjectRoot "tools\Common.ps1")
$Python = Get-ProjectPython -ProjectRoot $ProjectRoot
$Assets = Ensure-PublicFemaleAssets -ProjectRoot $ProjectRoot -Python $Python

$WebsitePoolRoot = Join-Path $Assets.DataRoot "website_face_training_pool"
$WebsiteManifest = Join-Path $WebsitePoolRoot "manifest.csv"
$MixedManifest = Join-Path $WebsitePoolRoot "mixed_with_30_percent_public.csv"
$Comparisons = Join-Path (Join-Path $Assets.DataRoot "preference_labels") "face_comparisons.csv"
$PersonalOutput = Join-Path $ProjectRoot "outputs\face_regressor_personal"

Write-Host ""
Write-Host "A/D preference learning - four demo websites" -ForegroundColor Cyan
Write-Host "This run will:" -ForegroundColor Cyan
Write-Host "  1) Visit every detected page of all four configured websites."
Write-Host "  2) Download new covers and retain every usable face crop."
Write-Host "  3) Mix all retained website faces with a random 30% of the public female gallery."
Write-Host "  4) Shuffle the mixed gallery and open the A/D selector."
Write-Host ""
Write-Host "TS-tagged listings remain excluded."
Write-Host "Eurogirls may open Chrome/Edge while loading every page."
Write-Host ""

& $Python -m scripts.prepare_multi_url_training_pool --output-root $WebsitePoolRoot
if ($LASTEXITCODE -ne 0) {
    throw "Four-site website training pool preparation failed."
}
if (-not (Test-Path -LiteralPath $WebsiteManifest)) {
    throw "Website manifest was not created: $WebsiteManifest"
}

& $Python -m scripts.build_mixed_preference_manifest `
    --website-manifest $WebsiteManifest `
    --public-manifest $Assets.GalleryManifest `
    --public-fraction 0.30 `
    --output-manifest $MixedManifest
if ($LASTEXITCODE -ne 0) {
    throw "Mixed website/public training gallery preparation failed."
}

$maxPairs = Read-Host "How many A/D pairs this session? [100]"
if ([string]::IsNullOrWhiteSpace($maxPairs)) {
    $maxPairs = "100"
}

& $Python -m scripts.label_preferences_ab `
    --manifest $MixedManifest `
    --comparisons $Comparisons `
    --component "face" `
    --max-pairs ([int]$maxPairs)
if ($LASTEXITCODE -ne 0) {
    throw "A/D preference labeling failed."
}

if (-not (Test-Path -LiteralPath $Comparisons)) {
    Write-Host "No comparisons saved yet. Personal-model training skipped." -ForegroundColor Yellow
    return
}

$trainNow = Read-Host "Train/update personal model now? Y/n"
if ([string]::IsNullOrWhiteSpace($trainNow) -or $trainNow.Trim().ToLowerInvariant() -eq "y") {
    & $Python -m scripts.train_personal_preference `
        --base-checkpoint $Assets.BaseCheckpoint `
        --comparisons $Comparisons `
        --output-dir $PersonalOutput
    if ($LASTEXITCODE -ne 0) {
        throw "Personal preference model training failed."
    }
}

Write-Host ""
Write-Host "Done. Personal model path:" -ForegroundColor Green
Write-Host (Join-Path $PersonalOutput "best.pt")
Write-Host "Website face manifest:"
Write-Host $WebsiteManifest
Write-Host "Current mixed manifest:"
Write-Host $MixedManifest
Write-Host "Cumulative comparisons:"
Write-Host $Comparisons
