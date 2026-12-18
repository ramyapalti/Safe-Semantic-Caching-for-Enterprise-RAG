#!/usr/bin/env bash
# One model through scripts/diagnostic.py at every precision (UNTESTED until run on the L4).
# Protocol of diagnostic.py: warm cache (each phrasing is checked against all other phrasings), cosine + slot rule,
# then the judge on the question and on the cached answer. Different from run_judge_sweep.sh (cold-start streams,
# learned scorer); numbers from the two are not comparable. Also run by the `diagnostic` stage of jobs/run_all.sh.
#
#   bash scripts/run_diagnostic_sweep.sh Qwen/Qwen2.5-3B-Instruct
#   CFG=configs/gcp_l4.yaml bash scripts/run_diagnostic_sweep.sh Qwen/Qwen3-0.6B      # 53 questions
# Env: CFG (default configs/gcp_l4_149.yaml), MAX_LEN (vLLM prompt limit, default 2048: prompts include the answer),
#      RUN_BASELINES=1 also runs scripts/run_baselines.py once (cosine baselines through the cache streams; slow).
# Output: results/diagnose/<model>/<setup>/{summary.json, pairs.csv, missed.csv}; log results/diagnose/sweep_<model>.log
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
CFG="${CFG:-configs/gcp_l4_149.yaml}"
MAX_LEN="${MAX_LEN:-2048}"
NAME="$(basename "$MODEL")"
export HF_HOME="${HF_HOME:-$PWD/.hf}" VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
HF=".venv/bin/python -m"; VL=".venv-vllm/bin/python -m"

mkdir -p results/diagnose
LOG="results/diagnose/sweep_${NAME}.log"
exec > >(tee -a "$LOG") 2>&1
T0=$SECONDS; stage() { echo "-- $1: $(( (SECONDS - T0) / 60 )) min $(( (SECONDS - T0) % 60 )) s since start"; }
echo "diagnostic sweep start $(date -Is)  model=$MODEL  config=$CFG"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
.venv-vllm/bin/python -c "import pandas, sklearn, sentence_transformers" || { echo "!! .venv-vllm lacks pandas / scikit-learn / sentence-transformers"; exit 1; }

echo "== 0. baselines without a judge (cosine, cosine + slots, oracle ceiling) =="
$HF scripts.diagnostic --config "$CFG" --device cuda --tag "$NAME/baseline"

run() {   # run <backend> <quant> <python-runner...>
  local backend="$1" quant="$2"; shift 2
  echo "== judge: $backend $quant =="
  "$@" scripts.diagnostic --config "$CFG" --device cuda --judge "$MODEL" --backend "$backend" --quant "$quant" \
      --max-model-len "$MAX_LEN" --tag "$NAME/${backend}-${quant}"
  stage "$backend $quant done"
}
for Q in none int8 nf4; do run hf $Q $HF; done
for Q in none fp8; do run vllm $Q $VL; done

if [ "${RUN_BASELINES:-0}" = "1" ]; then
  echo "== cosine baselines through the cache streams (scripts/run_baselines.py) =="
  $HF scripts.run_baselines --config "$CFG" --tag "diagnose_baselines"
  stage "run_baselines done"
fi

$HF scripts.summarize_diagnostic results/diagnose | tee "results/diagnose/summary_${NAME}.txt"
stage "TOTAL (diagnostic sweep finished)"
echo "log: $LOG    table: results/diagnose/summary.md"
