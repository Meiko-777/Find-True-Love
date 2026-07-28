$ErrorActionPreference = "Stop"

function Get-PreferenceDataRoot {
    param([Parameter(Mandatory = $true)][string]$ProjectRoot)

    if (Test-Path -LiteralPath "E:\") {
        return "E:\preference_learning_data"
    }
    return (Join-Path $ProjectRoot "data")
}

function Get-ProjectPython {
    param([Parameter(Mandatory = $true)][string]$ProjectRoot)

    $python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $python)) {
        Write-Host "Python environment is missing. Creating it now..." -ForegroundColor Yellow
        & (Join-Path $ProjectRoot "scripts\setup_env.ps1") | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "Python environment setup failed."
        }
    }
    if (-not (Test-Path -LiteralPath $python)) {
        throw "Python venv not found after setup: $python"
    }
    return $python
}

function Ensure-PublicFemaleAssets {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [Parameter(Mandatory = $true)][string]$Python
    )

    $dataRoot = Get-PreferenceDataRoot -ProjectRoot $ProjectRoot
    $datasetRoot = Join-Path $dataRoot "SCUT-FBP5500"
    $galleryRoot = Join-Path $dataRoot "prepared_faces_female_relaxed"
    $galleryManifest = Join-Path $galleryRoot "manifest.csv"
    $baseCheckpoint = Join-Path $ProjectRoot "outputs\face_regressor_female\best.pt"

    if (-not (Test-Path -LiteralPath $galleryManifest)) {
        $datasetImage = Get-ChildItem -LiteralPath $datasetRoot -Recurse -File -Include *.jpg,*.jpeg,*.png -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($null -eq $datasetImage) {
            Write-Host "Public face dataset is missing. Downloading SCUT-FBP5500..." -ForegroundColor Yellow
            & $Python -m scripts.download_scut_fbp5500 --output-root $datasetRoot | Out-Host
            if ($LASTEXITCODE -ne 0) {
                throw "SCUT-FBP5500 download failed."
            }
        } else {
            Write-Host "Using existing public dataset: $datasetRoot" -ForegroundColor Green
        }

        Write-Host "Preparing the female AF/CF face gallery..." -ForegroundColor Yellow
        & $Python -m scripts.prepare_faces `
            --source-root $datasetRoot `
            --output-root $galleryRoot `
            --include-prefixes "AF,CF" `
            --min-confidence 0.35 `
            --min-face-fraction 0.01 `
            --max-yaw-proxy 0.90 `
            --min-blur-var 10 `
            --max-blockiness 38 | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "Female gallery preparation failed."
        }
    } else {
        Write-Host "Using existing female gallery: $galleryManifest" -ForegroundColor Green
    }

    if (-not (Test-Path -LiteralPath $baseCheckpoint)) {
        Write-Host "Female base model is missing. Training it from the public scores..." -ForegroundColor Yellow
        Write-Host "The pretrained timm/Hugging Face backbone is downloaded automatically if it is not cached."
        & $Python -m scripts.train_face_model `
            --manifest $galleryManifest `
            --output-dir (Split-Path -Parent $baseCheckpoint) `
            --epochs 30 `
            --batch-size 32 | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "Female base model training failed."
        }
    } else {
        Write-Host "Using existing female base model: $baseCheckpoint" -ForegroundColor Green
    }

    return [PSCustomObject]@{
        DataRoot = $dataRoot
        DatasetRoot = $datasetRoot
        GalleryRoot = $galleryRoot
        GalleryManifest = $galleryManifest
        BaseCheckpoint = $baseCheckpoint
    }
}
