#!/usr/bin/env bash
# GCP VM (GPU) version of scripts/run-experiments.ipynb for the `pipeline` branch. UNTESTED.
# Written against pipeline's layout: configs/default.yaml only (no gcp_*.yaml), requirements.txt, no setup_env.sh, no .venv helpers.
# scripts/experiments.py is NOT on the pipeline branch either: copy it into scripts/ first (it came in the teammate's repo.zip).
#   bash scripts/run_experiments_gcp.sh                       # validate, then warm,stream,traffic with Qwen/Qwen3-4B
#   PARTS=validate bash scripts/run_experiments_gcp.sh        # only the quick no-judge check
# Env: JUDGE (HF model id, default Qwen/Qwen3-4B), PARTS (default warm,stream,traffic),
#      CACHE (judge score cache; default results/experiments_cache on the VM disk, so a restart keeps it),
#      HF_TOKEN (export it yourself if the judge model is gated; never put it in this file)
# Notebook cells replaced: upload/unzip -> you are already in the repo; pip install -> .venv; Drive cache -> $CACHE;
# files.download -> zip + scp; display(Image) -> open the PNGs from results/experiments/figures after scp.
set -euo pipefail
cd "$(dirname "$0")/.."
JUDGE="${JUDGE:-Qwen/Qwen3-4B}"
PARTS="${PARTS:-warm,stream,traffic}"
CACHE="${CACHE:-results/experiments_cache}"
VENV="${VENV:-.venv}"
export HF_HOME="${HF_HOME:-$PWD/.hf}" TOKENIZERS_PARALLELISM=false
[ -f scripts/experiments.py ] || { echo "!! scripts/experiments.py is missing: copy it into scripts/ first"; exit 1; }
command -v nvidia-smi >/dev/null || { echo "!! nvidia-smi not found: this VM has no working NVIDIA driver"; exit 1; }
mkdir -p "$CACHE" results/experiments
exec > >(tee -a results/experiments/run_gcp.log) 2>&1
echo "start $(date -Is) judge=$JUDGE parts=$PARTS cache=$CACHE"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

# 1. environment: venv + requirements.txt + what Colab has preinstalled (matplotlib, pandas, scikit-learn) + tabulate
if [ ! -x "$VENV/bin/python" ]; then python3 -m venv "$VENV"; fi
PY="$VENV/bin/python"
$PY -c "import torch, transformers, sentence_transformers, faiss, yaml, tabulate, matplotlib, pandas, sklearn" 2>/dev/null || {
  $PY -m pip install -q --upgrade pip
  $PY -m pip install -q -r requirements.txt tabulate matplotlib pandas scikit-learn scipy
}
$PY -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU (CPU-only torch build or driver problem)'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

# 2. BGE-M3 locally (default.yaml expects models/bge-m3). The notebook pointed at the hub id instead; both work.
if [ ! -d models/bge-m3 ]; then
  $PY -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', local_dir='models/bge-m3', allow_patterns=['*.json','*.txt','*.model','*.safetensors','*.bin','tokenizer*','sentencepiece*'])"
fi
# a separate config instead of overwriting configs/default.yaml (the notebook did cp colab.yaml default.yaml)
CFG="configs/gcp.yaml"
sed 's|model_path:.*|model_path: models/bge-m3|' configs/default.yaml > "$CFG"

# 3. quick check first (no judge, a few minutes): does the simulator match run_stream?
$PY -u -m scripts.experiments --config "$CFG" --parts validate

# 4. everything else (GPU). Rerunnable: scored pairs are reused from $CACHE.
if [ "$PARTS" != "validate" ]; then
  $PY -u -m scripts.experiments --config "$CFG" --judge "$JUDGE" --parts "$PARTS" --cache-dir "$CACHE"
fi

# 5. figures are in results/experiments/figures; zip to copy to the laptop
zip -qr experiments.zip results/experiments 2>/dev/null || tar czf experiments.tgz results/experiments
ls results/experiments/figures 2>/dev/null || true
echo "done $(date -Is). On the laptop: gcloud compute scp <vm>:<repo>/experiments.zip ."
