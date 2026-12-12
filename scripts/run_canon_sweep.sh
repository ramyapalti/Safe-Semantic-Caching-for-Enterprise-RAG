#!/usr/bin/env bash
# Judge on the 3 shortlisted scorers, canonical-cache protocol: models x precisions (UNTESTED on GPU).
#   bash scripts/run_canon_sweep.sh                        # default models and precisions
# Env: CFG (config), OUT (results folder), MODELS, PRECISIONS ("backend:quant ..."), GPU_UTIL, MAX_LEN
# L4:   CFG=configs/gcp_l4_149.yaml  OUT=results/gcp_l4_149/judge_canon  bash scripts/run_canon_sweep.sh
# H200: CFG=configs/gcp_h200.yaml    OUT=results/gcp_h200_149/judge_canon bash scripts/run_canon_sweep.sh
# Same 1555 (query, candidate) pairs for every model and precision. Log: <OUT>/../canon_sweep.log
set -uo pipefail
cd "$(dirname "$0")/.."
CFG="${CFG:-configs/gcp_l4_149.yaml}"
OUT="${OUT:-results/gcp_l4_149/judge_canon}"
MODELS="${MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen2.5-3B-Instruct}"
PRECISIONS="${PRECISIONS:-hf:none hf:int8 hf:nf4 vllm:none vllm:fp8}"
export HF_HOME="${HF_HOME:-$PWD/.hf}" VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
LOG="$(dirname "$OUT")/canon_sweep.log"
exec > >(tee -a "$LOG") 2>&1
T0=$SECONDS; stage() { echo "-- $1: $(( (SECONDS - T0) / 60 )) min since start"; }
echo "canon sweep start $(date -Is) config=$CFG out=$OUT models=[$MODELS] precisions=[$PRECISIONS]"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
FAILED=""
for M in $MODELS; do
  for P in $PRECISIONS; do
    B="${P%%:*}"; Q="${P##*:}"
    PY=".venv/bin/python"; [ "$B" = vllm ] && PY=".venv-vllm/bin/python"
    EXTRA=""; [ -n "${GPU_UTIL:-}" ] && EXTRA="--gpu-mem-util $GPU_UTIL"; [ -n "${MAX_LEN:-}" ] && EXTRA="$EXTRA --max-model-len $MAX_LEN"
    echo "== $M  $B/$Q =="
    # a failed run (for example out of memory) is logged and skipped, the sweep goes on
    $PY -m scripts.eval_judge_canon --config "$CFG" --device cuda:0 --out "$OUT" --model "$M" --backend "$B" --quant "$Q" \
        $EXTRA || FAILED="$FAILED $M:$B/$Q"
    stage "$M $B/$Q done"
  done
done
.venv/bin/python -m scripts.plot_judge_canon --dir "$OUT" || echo "!! plotting failed"
stage "TOTAL"
[ -n "$FAILED" ] && echo "!! failed runs:$FAILED"
echo "log: $LOG  results: $OUT  plots: $OUT/plots"
