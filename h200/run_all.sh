#!/usr/bin/env bash
# Every Part 3 experiment on the H200, then one archive to send back. See h200/README.md.
#   bash h200/run_all.sh                    # Hugging Face backend, bf16 (the main run)
#   BACKEND=vllm bash h200/run_all.sh       # optional second run with vLLM (needs .venv-vllm)
set -euo pipefail
cd "$(dirname "$0")/.."
BACKEND="${BACKEND:-hf}"
if [ "$BACKEND" = "vllm" ]; then
  source .venv-vllm/bin/activate
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  DTYPE="${DTYPE:-fp16}"
else
  source .venv/bin/activate
  DTYPE="${DTYPE:-bf16}"
fi
export HF_HOME="$PWD/.hf" TOKENIZERS_PARALLELISM=false
OUT="${OUT:-results/h200_part3/$(date +%Y-%m-%d_%H%M%S)_${BACKEND}-${DTYPE}}"
mkdir -p "$OUT"

echo ">> GPU right now (timings are only clean when nobody else is computing):"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

python -u -m scripts.cold_cache --out "$OUT" --backend "$BACKEND" --dtype "$DTYPE" \
  --stages "${STAGES:-check,prefill,timing,replay,live}" 2>&1 | tee "$OUT/run.log"

tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo ">> done. Send this file back: $PWD/$OUT.tar.gz"
