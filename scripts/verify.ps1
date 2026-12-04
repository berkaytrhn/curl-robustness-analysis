$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:MUJOCO_GL = 'glfw'
$env:CUDA_VISIBLE_DEVICES = '0'
& ./.venv/Scripts/python.exe scripts/verify_runtime.py
if ($LASTEXITCODE -ne 0) { throw 'Runtime verification failed' }
