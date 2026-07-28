$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

. (Join-Path $ProjectRoot "tools\Common.ps1")
$Python = Get-ProjectPython -ProjectRoot $ProjectRoot

Write-Host ""
Write-Host "Multi-site URL face ranking demo" -ForegroundColor Cyan
Write-Host "Supported demo sources:" -ForegroundColor Cyan
Write-Host "  1) Ladies.de"
Write-Host "  2) Rotelaterne.de"
Write-Host "  3) Eurogirlsescort.com via local Chrome"
Write-Host "  4) Erotik.markt.de"
Write-Host ""
Write-Host "The ranking uses your current personal model if it exists; otherwise it falls back to the female base model."
Write-Host "Eurogirls may briefly open a Chrome window to pass the Cloudflare page."
Write-Host ""

$TopN = Read-Host "Top N? [80]"
if ([string]::IsNullOrWhiteSpace($TopN)) {
    $TopN = "80"
}

& $Python -m scripts.rank_multi_url_demo --top-n ([int]$TopN) --require-all-sites
if ($LASTEXITCODE -ne 0) {
    throw "Multi-site URL ranking failed."
}

$latest = Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "outputs\rankings") -Directory -Filter "multi_url_top_*" |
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
