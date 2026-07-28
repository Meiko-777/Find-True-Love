$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

. (Join-Path $ProjectRoot "tools\Common.ps1")
$Python = Get-ProjectPython -ProjectRoot $ProjectRoot
$Assets = Ensure-PublicFemaleAssets -ProjectRoot $ProjectRoot -Python $Python
$FemaleTrainingManifest = $Assets.GalleryManifest
$FaceTrainingPoolRoot = Join-Path $Assets.DataRoot "face_training_pool"
$FaceTrainingPoolManifest = Join-Path $FaceTrainingPoolRoot "manifest.csv"
$PreferenceLabelRoot = Join-Path $Assets.DataRoot "preference_labels"
$Comparisons = Join-Path $PreferenceLabelRoot "face_comparisons.csv"
$BaseCheckpoint = $Assets.BaseCheckpoint
$PersonalOutput = Join-Path $ProjectRoot "outputs\face_regressor_personal"

Write-Host ""
Write-Host "A/D preference learning - public female gallery" -ForegroundColor Cyan
Write-Host "Base gallery: $FemaleTrainingManifest"
Write-Host "Extra training pool: $FaceTrainingPoolManifest"
Write-Host ""
Write-Host "1) Start A/D preference training"
Write-Host "2) Add images into training set"
Write-Host ""

$action = Read-Host "Choose action [1]"
if ([string]::IsNullOrWhiteSpace($action)) {
    $action = "1"
}

if ($action.Trim() -eq "2") {
    $inputRoot = Read-Host "Folder containing raw images to add"
    if ([string]::IsNullOrWhiteSpace($inputRoot)) {
        throw "Input folder is required."
    }
    if (-not (Test-Path -LiteralPath $inputRoot)) {
        throw "Input folder not found: $inputRoot"
    }

    $component = Read-Host "Batch/component name [auto]"
    $deleteOriginals = Read-Host "Delete source image files after successful crop/save? Y/n"
    $deleteArgs = @()
    if ([string]::IsNullOrWhiteSpace($deleteOriginals) -or $deleteOriginals.Trim().ToLowerInvariant() -eq "y") {
        $deleteArgs = @("--delete-originals")
    }

    $addArgs = @("-m", "scripts.add_training_images", "--input-root", $inputRoot, "--pool-root", $FaceTrainingPoolRoot)
    if (-not [string]::IsNullOrWhiteSpace($component)) {
        $addArgs += @("--component", $component)
    }
    $addArgs += $deleteArgs

    & $Python @addArgs

    $startAfterAdd = Read-Host "Start A/D training now? Y/n"
    if (-not ([string]::IsNullOrWhiteSpace($startAfterAdd) -or $startAfterAdd.Trim().ToLowerInvariant() -eq "y")) {
        Write-Host "Images added. You can run this BAT again and choose 1 when ready." -ForegroundColor Green
        return
    }
} elseif ($action.Trim() -ne "1") {
    throw "Unknown action: $action"
}

$Manifests = @()
if (Test-Path -LiteralPath $FemaleTrainingManifest) {
    $Manifests += $FemaleTrainingManifest
} else {
    throw "Female training manifest not found: $FemaleTrainingManifest"
}
if (Test-Path -LiteralPath $FaceTrainingPoolManifest) {
    $Manifests += $FaceTrainingPoolManifest
}

$manifestArgs = @()
foreach ($item in $Manifests) {
    $manifestArgs += @("--manifest", $item)
}

$maxPairs = Read-Host "How many A/D pairs this session? [100]"
if ([string]::IsNullOrWhiteSpace($maxPairs)) {
    $maxPairs = "100"
}

$labelArgs = @("-m", "scripts.label_preferences_ab")
$labelArgs += $manifestArgs
$labelArgs += @("--comparisons", $Comparisons, "--component", "face", "--max-pairs", ([int]$maxPairs))
& $Python @labelArgs

if (-not (Test-Path -LiteralPath $Comparisons)) {
    Write-Host "No comparisons saved yet. Training skipped." -ForegroundColor Yellow
    return
}

$trainNow = Read-Host "Train/update personal model now? Y/n"
if ([string]::IsNullOrWhiteSpace($trainNow) -or $trainNow.Trim().ToLowerInvariant() -eq "y") {
    & $Python -m scripts.train_personal_preference --base-checkpoint $BaseCheckpoint --comparisons $Comparisons --output-dir $PersonalOutput
}

Write-Host ""
Write-Host "Done. Personal model path:" -ForegroundColor Green
Write-Host (Join-Path $PersonalOutput "best.pt")
Write-Host "Comparisons path:"
Write-Host $Comparisons
