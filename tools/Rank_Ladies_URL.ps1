$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$DefaultUrl = "https://www.ladies.de/80809-muenchen/sex-anzeigen/alter:,28?umkreis=20"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python venv not found: $Python. Run scripts\setup_env.ps1 first."
}

Write-Host ""
Write-Host "Rank Ladies.de URL" -ForegroundColor Cyan
Write-Host "This downloads public listing cover images, keeps names/profile links, ranks faces, and creates an HTML gallery."
Write-Host ""

$Url = Read-Host "URL [$DefaultUrl]"
if ([string]::IsNullOrWhiteSpace($Url)) {
    $Url = $DefaultUrl
}

$Pages = Read-Host "Pages? 0=auto [0]"
if ([string]::IsNullOrWhiteSpace($Pages)) {
    $Pages = "0"
}

$TopN = Read-Host "Top N? [50]"
if ([string]::IsNullOrWhiteSpace($TopN)) {
    $TopN = "50"
}

& $Python -m scripts.rank_ladies_url --url $Url --pages ([int]$Pages) --top-n ([int]$TopN)
if ($LASTEXITCODE -ne 0) {
    throw "URL ranking failed."
}

$latest = Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "outputs\rankings") -Directory -Filter "ladies_url_top_*" |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if ($null -ne $latest) {
    $html = Join-Path $latest.FullName "index.html"
    Write-Host ""
    Write-Host "Done. HTML gallery:" -ForegroundColor Green
    Write-Host $html
    if (Test-Path -LiteralPath $html) {
        Start-Process $html
    } else {
        Start-Process explorer.exe -ArgumentList "`"$($latest.FullName)`""
    }
}
