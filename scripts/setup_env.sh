#!/usr/bin/env bash
# Create .venv with Python 3.12, a CUDA build of PyTorch that matches this node's driver, and the
# benchmark's dependencies. No sudo needed. Safe to re-run.
# Override the automatic choice with e.g.:  TORCH_INDEX=cu130 bash scripts/setup_env.sh
set -euo pipefail

TORCH_VERSION="${TORCH_VERSION:-2.12.1}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
cd "$(dirname "$0")/.."

# 1. uv: a single-binary Python + package manager that installs into your home directory
if ! command -v uv >/dev/null 2>&1; then
  echo ">> installing uv into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2. Pick the PyTorch CUDA build from the highest CUDA version the driver supports
if [ -z "${TORCH_INDEX:-}" ]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "!! nvidia-smi not found: the NVIDIA driver is missing or not on PATH. See docs/H200.MD, Part 2." >&2
    exit 1
  fi
  DRIVER_CUDA=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -n1)
  if [ -z "$DRIVER_CUDA" ]; then
    echo "!! nvidia-smi ran but reported no CUDA version (driver problem). See docs/H200.MD, Part 2." >&2
    exit 1
  fi
  ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }
  if   ver_ge "$DRIVER_CUDA" 13.2; then TORCH_INDEX=cu132
  elif ver_ge "$DRIVER_CUDA" 13.0; then TORCH_INDEX=cu130
  elif ver_ge "$DRIVER_CUDA" 12.0; then TORCH_INDEX=cu126
  else
    echo "!! driver supports only CUDA $DRIVER_CUDA; PyTorch $TORCH_VERSION needs 12.x or newer. Update the driver (Part 2)." >&2
    exit 1
  fi
  echo ">> driver supports CUDA $DRIVER_CUDA -> PyTorch build $TORCH_INDEX"
fi

# 3. Python + virtual environment (keeps caches inside the project, away from small home quotas)
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
uv python install "$PYTHON_VERSION"
[ -d .venv ] || uv venv --python "$PYTHON_VERSION" .venv
# shellcheck disable=SC1091
source .venv/bin/activate

# 4. PyTorch first, from the matching index; then everything else from PyPI
uv pip install "torch==${TORCH_VERSION}" --index-url "https://download.pytorch.org/whl/${TORCH_INDEX}"
# everything else, pinned (requirements.txt), without its torch line so the CUDA build above is kept
uv pip install -r <(grep -v '^torch==' requirements.txt)
uv pip install -e . --no-deps          # safecache from src/

python - <<'EOF'
import torch
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda,
      "| GPU visible:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
EOF
echo ">> done. In every new shell:  source .venv/bin/activate && export HF_HOME=\$PWD/.hf"