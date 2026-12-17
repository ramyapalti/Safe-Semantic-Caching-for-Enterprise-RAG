#!/usr/bin/env bash
# Two virtualenvs on a CUDA VM (UNTESTED until run on the L4):
#   .venv        Hugging Face backend: your pinned PyTorch (scripts/setup_env.sh) + requirements-judge.txt
#   .venv-vllm   vLLM backend: vLLM brings its own pinned PyTorch, so it must NOT share an env with .venv
# Needs the NVIDIA driver (nvidia-smi works). No sudo. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"

echo ">> 1/3 HF env (.venv)"
bash scripts/setup_env.sh
source .venv/bin/activate
uv pip install -r requirements-judge.txt
deactivate

echo ">> 2/3 vLLM env (.venv-vllm)"
[ -d .venv-vllm ] || uv venv --python "${PYTHON_VERSION:-3.12}" .venv-vllm
source .venv-vllm/bin/activate
# uv pip install vllm
# VLLM_VERSION=0.34.0 pins the version the L4 runs used; unset installs the newest
uv pip install "vllm${VLLM_VERSION:+==$VLLM_VERSION}"
uv pip install scikit-learn scipy pandas tabulate pyyaml numpy huggingface_hub
python - <<'PY'
import torch, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__, "| GPU visible:", torch.cuda.is_available())
PY
deactivate

echo ">> 3/3 BGE-M3 (needed by eval_judge for the scorer): models/bge-m3"
if [ ! -d models/bge-m3 ]; then
  .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', local_dir='models/bge-m3', ignore_patterns=['onnx/*', '*.onnx'])"
fi
echo ">> done. Every shell:  export HF_HOME=\$PWD/.hf VLLM_WORKER_MULTIPROC_METHOD=spawn"
