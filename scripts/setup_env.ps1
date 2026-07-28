$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

$PythonCommand = $null
$PythonArgs = @()
$BundledPython = "C:\Users\27969\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if (Test-Path -LiteralPath $BundledPython) {
  $PythonCommand = $BundledPython
} elseif ($null -ne (Get-Command py.exe -ErrorAction SilentlyContinue)) {
  $PythonCommand = "py.exe"
  $PythonArgs = @("-3")
} elseif ($null -ne (Get-Command python.exe -ErrorAction SilentlyContinue)) {
  $PythonCommand = "python.exe"
} else {
  throw "Python 3 was not found. Install Python 3.11 or 3.12 and run this BAT again."
}

& $PythonCommand @PythonArgs -m venv .venv
$Python = ".\.venv\Scripts\python.exe"

& $Python -m pip install --upgrade pip
& $Python -m pip install -r requirements-torch-cu128.txt
& $Python -m pip install -r requirements.txt

& $Python -m scripts.check_cuda
