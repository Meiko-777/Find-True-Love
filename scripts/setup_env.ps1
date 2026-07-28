$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

function Test-SupportedPython {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [string[]]$Arguments = @()
    )

    try {
        & $Command @Arguments -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, 12) else 1)" *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

function Find-SupportedPython {
    $candidates = @(
        [PSCustomObject]@{ Command = "py.exe"; Arguments = @("-3.12") },
        [PSCustomObject]@{ Command = "py.exe"; Arguments = @("-3.11") },
        [PSCustomObject]@{
            Command = (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe")
            Arguments = @()
        },
        [PSCustomObject]@{
            Command = (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe")
            Arguments = @()
        },
        [PSCustomObject]@{ Command = "python.exe"; Arguments = @() }
    )

    foreach ($candidate in $candidates) {
        if (Test-SupportedPython -Command $candidate.Command -Arguments $candidate.Arguments) {
            return $candidate
        }
    }
    return $null
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    $selected = Find-SupportedPython
    if ($null -eq $selected) {
        $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
        if ($null -eq $winget) {
            throw "Python 3.11/3.12 was not found and winget is unavailable. Install Python 3.12 from https://www.python.org/downloads/windows/ and run Environment_Setup.bat again."
        }

        Write-Host "Python 3.11/3.12 was not found. Installing Python 3.12 with winget..." -ForegroundColor Yellow
        & $winget.Source install `
            --exact `
            --id Python.Python.3.12 `
            --scope user `
            --silent `
            --accept-package-agreements `
            --accept-source-agreements `
            --disable-interactivity
        if ($LASTEXITCODE -ne 0) {
            throw "Python 3.12 installation failed with exit code $LASTEXITCODE."
        }
        $selected = Find-SupportedPython
        if ($null -eq $selected) {
            throw "Python was installed but is not visible yet. Restart Windows, then run Environment_Setup.bat again."
        }
    }

    Write-Host "Creating Python virtual environment..." -ForegroundColor Cyan
    & $selected.Command @($selected.Arguments) -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        throw "Virtual environment creation failed."
    }
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    throw "Virtual environment Python was not created: $VenvPython"
}

Write-Host "Installing/updating Python dependencies..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "pip upgrade failed."
}
& $VenvPython -m pip install -r requirements-torch-cu128.txt
if ($LASTEXITCODE -ne 0) {
    throw "PyTorch installation failed."
}
& $VenvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw "Project dependency installation failed."
}

Write-Host ""
Write-Host "Environment setup completed." -ForegroundColor Green
& $VenvPython -m scripts.check_cuda
