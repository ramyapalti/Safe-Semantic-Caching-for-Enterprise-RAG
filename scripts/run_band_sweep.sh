#!/usr/bin/env bash
# Cosine-band profiling sweep: Qwen3 0.6B/1.7B/4B/8B x precisions (UNTESTED on GPU).
#   bash scripts/run_band_sweep.sh                         # default models and precisions
# Env: CFG (config), OUT (results folder), MODELS, PRECISIONS ("backend:quant ..."), EDGES, PER_CELL, PER_OTHER, GPU_UTIL, MAX_LEN
# L4:   CFG=configs/gcp_l4_149.yaml  OUT=results/gcp_l4_149/bands  bash scripts/run_band_sweep.sh
# H200: CFG=configs/gcp_h200_149.yaml OUT=results/gcp_h200_149/bands bash scripts/run_band_sweep.sh
# The same sampled pairs are used for every model and precision. Log: <OUT>/../bands_sweep.log
set -uo pipefail
cd "$(dirname "$0")/.."
CFG="${CFG:-configs/gcp_l4_149.yaml}"
OUT="${OUT:-results/gcp_l4_149/bands}"
MODELS="${MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B}"
PRECISIONS="${PRECISIONS:-hf:none hf:int8 hf:nf4 vllm:none vllm:fp8}"
EDGES="${EDGES:-0.80}"; PER_CELL="${PER_CELL:-400}"; PER_OTHER="${PER_OTHER:-200}"
export HF_HOME="${HF_HOME:-$PWD/.hf}" VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
LOG="$(dirname "$OUT")/bands_sweep.log"
exec > >(tee -a "$LOG") 2>&1
T0=$SECONDS; stage() { echo "-- $1: $(( (SECONDS - T0) / 60 )) min since start"; }
echo "band sweep start $(date -Is) config=$CFG out=$OUT edges=$EDGES per_cell=$PER_CELL models=[$MODELS] precisions=[$PRECISIONS]"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
FAILED=""
for M in $MODELS; do
  for P in $PRECISIONS; do
    B="${P%%:*}"; Q="${P##*:}"
    PY=".venv/bin/python"; [ "$B" = vllm ] && PY=".venv-vllm/bin/python"
    EXTRA=""; [ -n "${GPU_UTIL:-}" ] && EXTRA="--gpu-mem-util $GPU_UTIL"; [ -n "${MAX_LEN:-}" ] && EXTRA="$EXTRA --max-model-len $MAX_LEN"
    echo "== $M  $B/$Q =="
    # a failed run (for example out of memory) is logged and skipped, the sweep goes on
    $PY -m scripts.eval_judge_bands --config "$CFG" --device cuda:0 --out "$OUT" --model "$M" --backend "$B" --quant "$Q" \
        --edges $EDGES --per-cell "$PER_CELL" --per-other "$PER_OTHER" $EXTRA || FAILED="$FAILED $M:$B/$Q"
    stage "$M $B/$Q done"
  done
done
.venv/bin/python -m scripts.plot_bands --dir "$OUT" || echo "!! plotting failed"
stage "TOTAL"
[ -n "$FAILED" ] && echo "!! failed runs:$FAILED"
echo "log: $LOG  results: $OUT  plots: $OUT/plots"
