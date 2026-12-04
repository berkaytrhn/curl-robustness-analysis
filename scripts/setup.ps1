$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
# Keep large wheel downloads and unpacking on the project drive.
New-Item -ItemType Directory -Force .tmp, .cache | Out-Null
$env:TEMP = Join-Path (Get-Location) '.tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path (Get-Location) '.cache/pip'
if (-not (Test-Path .venv/Scripts/python.exe)) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
}
& ./.venv/Scripts/python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed' }
& ./.venv/Scripts/python.exe -m pip install -r requirements-windows.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& ./.venv/Scripts/python.exe -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency check failed' }
& ./.venv/Scripts/python.exe -m pip freeze | Set-Content -Encoding ascii requirements-windows-lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency lock export failed' }
Write-Host 'Setup complete. Run: powershell -ExecutionPolicy Bypass -File scripts/verify.ps1'
