#!/usr/bin/env bash
# One-time setup on the H200 node for h200/part3.py. No sudo. Safe to re-run.
#   .venv            CUDA PyTorch (scripts/setup_env.sh) + requirements-judge.txt
#   models/bge-m3    the embedding model (~2.3 GB)
#   .hf/             Hugging Face cache with Qwen/Qwen3-4B (~8 GB)
# Optional, for a second run with the vLLM backend:  bash scripts/setup_judge_envs.sh  (builds .venv-vllm)
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$PWD/.hf"

echo ">> GPU"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv

echo ">> 1/3 Python environment (.venv)"
bash scripts/setup_env.sh
source .venv/bin/activate
uv pip install -r requirements-judge.txt

echo ">> 2/3 BGE-M3 -> models/bge-m3"
if [ ! -d models/bge-m3 ]; then
  python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', local_dir='models/bge-m3', ignore_patterns=['onnx/*', '*.onnx'])"
fi

echo ">> 3/3 Qwen/Qwen3-4B -> .hf"
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B')"

echo ">> check"
python -u h200/part3.py --stages check --out results/h200_part3/setup_check
echo ">> setup done. Next: tmux new -s part3, then  bash h200/run_all.sh"
