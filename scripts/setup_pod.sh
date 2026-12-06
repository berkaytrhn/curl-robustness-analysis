#!/usr/bin/env bash
# Set up one rented Linux RTX 3060 pod with the software stack of proposal v2
# (Python 3.11, PyTorch 2.5.1+cu124, MuJoCo 3.1.6, dm-control 1.0.20, gym 0.21.0, NumPy 1.23.5).
# Run from the repository root on the pod:   bash scripts/setup_pod.sh
# (scripts/pod_start.sh calls it the first time; .venv/setup_ok marks a finished setup.)
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1/5 system packages (EGL for headless MuJoCo rendering)"
if command -v apt-get >/dev/null 2>&1; then
  SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  $SUDO apt-get update -y
  $SUDO apt-get install -y --no-install-recommends git curl procps libegl1 libgl1 libglib2.0-0 libgomp1 \
    ca-certificates
fi

echo "== 2/5 Python 3.11 virtual environment in .venv"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --quiet --user uv 2>/dev/null \
    || python3 -m pip install --quiet --break-system-packages uv 2>/dev/null \
    || curl -LsSf https://astral.sh/uv/install.sh | sh
fi
rm -rf .venv
uv venv --python 3.11 --seed .venv      # --seed puts pip inside the venv; uv fetches Python 3.11 if needed
PY=.venv/bin/python

echo "== 3/5 gym 0.21.0 (needs old pip/setuptools/wheel to build)"
$PY -m pip install --quiet "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4"
$PY -m pip install --quiet --no-build-isolation gym==0.21.0

echo "== 4/5 everything else, pinned to the pilot machine's pip freeze"
$PY -m pip install --quiet --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 \
    -r requirements-linux-lock.txt
$PY -m pip check || true   # gym 0.21 declares optional extras pip may complain about; read the output

echo "== 5/5 checks: CUDA, EGL rendering, versions"
export MUJOCO_GL=egl
$PY - <<'EOF'
import torch, numpy, mujoco, gym
from dm_control import suite
assert torch.cuda.is_available(), "CUDA not available"
img = suite.load("cartpole", "swingup").physics.render(100, 100)
assert img.std() > 0, "blank render: EGL is not working"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", numpy.__version__,
      "| mujoco", mujoco.__version__, "| gym", gym.__version__, "| render OK", img.shape)
EOF
mkdir -p runs/pods
{ echo "host: $(hostname)"; date -Is; nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv;
  $PY -m pip freeze; } > "runs/pods/env_$(hostname).txt"
date -Is > .venv/setup_ok
echo "Setup OK. Environment record: runs/pods/env_$(hostname).txt"
