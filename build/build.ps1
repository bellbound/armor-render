# Builds dist/Skyrim-Actor-Renderer-<version>.zip. Needs Python 3.12 or newer and Visual Studio's C++ tools (or -StockBootloader).
param([string]$Python = "python", [switch]$StockBootloader)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
$work = Join-Path $root "work\build"
$venv = Join-Path $work "venv"
if (-not (Test-Path "$venv\Scripts\python.exe")) { & $Python -m venv $venv; if ($LASTEXITCODE) { exit 1 } }
& "$venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r "$PSScriptRoot\requirements.txt"
if ($LASTEXITCODE) { exit 1 }
[string[]]$more = if ($StockBootloader) { "--stock-bootloader" } else { @() }
& "$venv\Scripts\python.exe" "$PSScriptRoot\build.py" @more
exit $LASTEXITCODE
