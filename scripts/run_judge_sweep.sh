#!/usr/bin/env bash
# One model through the whole judge sweep on one GPU (UNTESTED until run on the L4).
#   bash scripts/run_judge_sweep.sh Qwen/Qwen2.5-1.5B-Instruct
# Env: CFG (config), OUT (results folder), SCORER (scorer json, supplies the hi thresholds),
#      AWQ_MODEL / GPTQ_MODEL (pre-quantized repos, optional)
# 53 questions (default):  bash scripts/run_judge_sweep.sh Qwen/Qwen2.5-1.5B-Instruct
# 149 questions:           CFG=configs/gcp_l4_149.yaml OUT=results/gcp_l4_149/judge SCORER=configs/scorers/learned_149.json \
#                            bash scripts/run_judge_sweep.sh Qwen/Qwen2.5-1.5B-Instruct
# Everything printed is also saved to <results folder>/sweep_<model>.log, with the time of each stage and the total.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
CFG="${CFG:-configs/gcp_l4.yaml}"
OUT="${OUT:-results/gcp_l4/judge}"
SCORER="${SCORER:-configs/scorers/learned_all.json}"
export HF_HOME="${HF_HOME:-$PWD/.hf}" VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
HF=".venv/bin/python -m"; VL=".venv-vllm/bin/python -m"
COMMON="--config $CFG --device cuda:0 --out $OUT --scorer $SCORER"
mkdir -p "$OUT"
LOG="$(dirname "$OUT")/sweep_$(basename "$MODEL").log"
exec > >(tee -a "$LOG") 2>&1                       # keep everything that is printed
T0=$SECONDS; stage() { echo "-- $1: $(( (SECONDS - T0) / 60 )) min $(( (SECONDS - T0) % 60 )) s since start"; }
echo "sweep start $(date -Is)  model=$MODEL  config=$CFG  scorer=$SCORER  out=$OUT"
if [ ! -f "$SCORER" ]; then echo "scorer $SCORER missing: training it"; $HF scripts.train_scorer --config "$CFG" --device cuda:0 --out "$SCORER"; fi

nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv   # is the GPU shared?
mkdir -p "$(dirname "$OUT")"
$HF scripts.check_env --config "$CFG" 2>&1 | tee "$(dirname "$OUT")/check_env.txt" || echo "!! check_env reported problems (see above)"

echo "== 0. parity spike: vLLM must match HF before anything else =="
SP="$(dirname "$OUT")/spike/$(basename "$MODEL")"   # one folder per model
$HF scripts.judge_parity_spike run --config "$CFG" --backend hf   --model "$MODEL" --out "$SP/hf.json"
$VL scripts.judge_parity_spike run --config "$CFG" --backend vllm --model "$MODEL" --out "$SP/vllm.json"
$HF scripts.judge_parity_spike compare "$SP/hf.json" "$SP/vllm.json" | tee "$SP/compare.txt"
grep -q '"PASS": true' "$SP/compare.txt" || echo "!! parity FAILED: fix the vLLM path before trusting vllm rows"

stage "parity done"
echo "== 1. full-precision reference (hf fp16) and bitsandbytes =="
for Q in none int8 nf4; do $HF scripts.eval_judge $COMMON --model "$MODEL" --backend hf --quant $Q; done

stage "hf runs done"
echo "== 2. vLLM: fp16 and fp8 =="
for Q in none fp8; do $VL scripts.eval_judge $COMMON --model "$MODEL" --backend vllm --quant $Q; done

ALSO=""
if [ -n "${AWQ_MODEL:-}" ];  then $VL scripts.eval_judge $COMMON --model "$AWQ_MODEL"  --backend vllm --quant awq;  ALSO="$ALSO $AWQ_MODEL";  fi
if [ -n "${GPTQ_MODEL:-}" ]; then $VL scripts.eval_judge $COMMON --model "$GPTQ_MODEL" --backend vllm --quant gptq; ALSO="$ALSO $GPTQ_MODEL"; fi

stage "vllm runs done"
echo "== 3. agreement / quality / outcome / cost table =="
$HF scripts.eval_judge_quant --config "$CFG" --device cuda:0 --scorer "$SCORER" --dir "$OUT" --model "$MODEL" $ALSO
stage "TOTAL (sweep finished)"
echo "log: $LOG    results: $OUT    table: $OUT/summary_$(echo "$MODEL" | tr / _).md"
