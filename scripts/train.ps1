param(
    [ValidateSet('cartpole', 'finger', 'walker')][string]$Domain = 'cartpole',
    [int]$Seed = 1,
    [int]$Steps = 500000,
    [int]$ReplayCapacity = 10000
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:MUJOCO_GL = 'glfw'
$env:CUDA_VISIBLE_DEVICES = '0'
$tasks = @{cartpole='swingup'; finger='spin'; walker='walk'}
$repeats = @{cartpole=8; finger=2; walker=2}
$runRoot = 'runs/train-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
Write-Host "Replay capacity: $ReplayCapacity (upstream default is 100000; this PC has about 16 GiB RAM)."
& ./.venv/Scripts/python.exe -u train.py --domain_name $Domain --task_name $tasks[$Domain] --action_repeat $repeats[$Domain] --seed $Seed --device cuda --num_train_steps $Steps --eval_freq 10000 --num_eval_episodes 10 --batch_size 128 --replay_buffer_capacity $ReplayCapacity --save_tb --save_model --work_dir $runRoot
if ($LASTEXITCODE -ne 0) { throw 'Training failed; inspect the output above' }
