#!/usr/bin/env bash
# Prepare an AWS NVIDIA GPU instance for the unified LeWM suite.
# Runs ON the instance (tools/aws/launch_gpu_eval.sh calls it):
#   cd ~/HPML-final-project && bash tools/aws/remote_setup.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
echo "[setup] Repository: $REPO_ROOT"

echo "[setup] GPU:"
nvidia-smi || echo "[setup] WARNING: nvidia-smi failed"

# Python 3.12: use the system one if present, else install it with uv.
PYTHON_BIN=""
if command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.12)"
else
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    echo "[setup] Installing uv with the official installer"
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  echo "[setup] Installing Python 3.12 with uv"
  uv python install 3.12
  PYTHON_BIN="$(uv python find 3.12)"
fi
echo "[setup] Python: $PYTHON_BIN"
"$PYTHON_BIN" --version

if [ ! -d .venv ]; then
  "$PYTHON_BIN" -m venv .venv
fi
VENV_PYTHON="$REPO_ROOT/.venv/bin/python"

echo "[setup] Installing lewm/requirements.txt"
"$VENV_PYTHON" -m pip install -r lewm/requirements.txt

# T09: CUTLASS headers (pinned tag) for the CUTLASS SIMT GEMM candidates of lewm/cutlass_gemm.py. Never fails the
# setup: without them those candidates are unavailable and everything else runs unchanged.
echo "[setup] Fetching CUTLASS headers (T09)"
bash "$REPO_ROOT/tools/aws/get_cutlass.sh" || echo "[setup] WARNING: get_cutlass.sh failed; CUTLASS candidates unavailable"

echo "[setup] Checking CUDA"
"$VENV_PYTHON" - <<'EOF'
import torch
assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'cuDNN', torch.backends.cudnn.version())
print('device', torch.cuda.get_device_name(0))
EOF

echo "[setup] Running lewm unit tests (fetches & SHA-256 checks weights + 96-episode cohort)"
(cd "$REPO_ROOT/lewm" && "$VENV_PYTHON" -m unittest test_lewm -v)

echo "[setup] Checking headless PushT simulator"
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy "$VENV_PYTHON" - <<'EOF'
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path('lewm').resolve()))
from simulator.adapter import create_simulator
import model as M

with np.load(M.asset('cohort/pusht_96_episode_evaluation_cohort.npz')) as data:
    states = data['states'].copy()
    raw_actions = data['raw_actions'].copy()
sim = create_simulator()
try:
    obs, info = sim.reset(states[0, 0], states[0, 25], seed=42)
    obs, reward, terminated, truncated, info = sim.step(raw_actions[0, 0])
finally:
    sim.close()
image = obs['pixels']
assert image.dtype == np.uint8 and image.shape == (224, 224, 3), f'Unexpected render: {image.dtype} {image.shape}'
print('simulator OK:', image.dtype, image.shape)
EOF

echo "[setup] Done"
