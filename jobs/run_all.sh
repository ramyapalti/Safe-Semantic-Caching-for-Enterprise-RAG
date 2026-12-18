#!/usr/bin/env bash
# Every judge-branch benchmark on the shared H200, 149-question set, then one report. Run inside tmux or with nohup:
#   cd ~/safecache && nohup bash jobs/run_all.sh > run_all.out 2>&1 &
#   QUICK=1 bash jobs/run_all.sh                 # ~20-30 min smoke test: 1 seed, 1 judge model -> results/h200_149_quick
#   bash jobs/run_all.sh judge report            # only some stages (in the order given)
#   FORCE=1 bash jobs/run_all.sh baseline        # re-run a stage already marked done
#   CPU_ONLY=1 bash jobs/run_all.sh              # no GPU (grader quickstart): downloads BGE-M3 once, then every configs/experiments/*.yaml
#                                                # with --cpu-only (replays the committed H200 embeddings and judge
#                                                # scores into results/h200_149/{warm,cold}), then the report and the
#                                                # static dashboard. Same numbers as the H200 run.
#
# Stages (default order):
#   preflight  nvidia-smi, package versions, check_env, unit tests                         (always runs)
#   baseline   none / exact / cosine sweep, 5 seeds x 8 thresholds, precision parity, hard negatives, plots
#   profile    hit-path stage timings (embed / lookup / recheck), torch.profiler traces (Perfetto), roofline points
#              for the encoder and the judge, measured GPU peaks                       (report: bottleneck evidence)
#   scorer     learned scorer: eval_scorers, LTT calibration, train, held-out runs, learned streams,
#              canonical-cache scorer shortlist (eval_scorers_canon + plots), scorer comparison (stream vs warm)
#   canon      judge on the 3 shortlisted scorers, canonical cache: models x {hf fp16/int8/nf4, vllm fp16/fp8},
#              Qwen3-8B, pre-quantized AWQ / GPTQ checkpoints (same as scripts/run_canon_sweep.sh), then the
#              team's "Part C" analysis (docs/L4_SWEEP_COMMANDS.md): canon_heldout, plot_canon_*, best-config
#              table, policy variants, blend floor
#   bands      judge quality per cosine band (low vs high cosine), models x precisions (scripts/run_band_sweep.sh)
#   diagnostic warm-cache cosine + slots + judge, one model at every precision (scripts/run_diagnostic_sweep.sh)
#   judge      stream protocol (eval_judge): HF-vs-vLLM parity, hf fp16/int8/nf4, vLLM fp16/fp8, quant table, held out
#   scaling    lookup latency vs cache size (10k-1M) and BGE-M3 throughput vs batch / precision
#   cachebench semantic-cache suite: workload regimes with oracle safety labels (zipf, near-miss, document drift,
#              ACL / revocation, mixed) + metrics over every stream (family-bootstrap CIs, held-out operating
#              points at 1/2/5% wrong, McNemar vs cosine, latency tails, net savings, warm-up, wrong-hit causes)
#   report     jobs/make_report.py -> <results>/report/REPORT.md + figures              (always runs)
#   dashboard  jobs/export_dashboard.py -> <results>/dashboard/ static export (W&B upload is done on the laptop)
#   pack       ~/h200_149_results.tgz with results + logs, ready to scp back               (always runs)
#   (pipeline  old pipeline-branch stage; not in the default list any more: the judge branch is the one we run)
#
# Each step's output goes to <logs>/<stage>.log; a failed step is recorded and the run moves on.
# <logs>/stages.csv and steps.csv hold timings; <logs>/gpu_monitor.csv samples the GPU every second.
# Env: JUDGE_MODELS (stream judge), CANON_MODELS / CANON_PRECISIONS / CANON_BIG (8B, its own precisions),
#      CANON_PREQUANT (AWQ/GPTQ repos), BAND_MODELS / BAND_PRECISIONS, DIAG_MODEL / DIAG_PRECISIONS, PROFILE_JUDGE, SEEDS, PY / VPY (interpreters),
#      BASE_CFG (config the run extends, default h200_shared_149.yaml); PIPE* only for the old pipeline stage.
set -uo pipefail
shopt -s nullglob
MAIN="$(cd "$(dirname "$0")/.." && pwd)"
cd "$MAIN"

QUICK="${QUICK:-0}"
FORCE="${FORCE:-0}"
PIPE="${PIPE:-$HOME/safecache-pipeline}"
PY="${PY:-$MAIN/.venv/bin/python}"
VPY="${VPY:-$MAIN/.venv-vllm/bin/python}"
BASE_CFG="${BASE_CFG:-h200_shared_149.yaml}"   # what the per-run config extends (tests point this elsewhere)
export PYTHONPATH="$MAIN/src:$MAIN${PYTHONPATH:+:$PYTHONPATH}"   # safecache lives in src/
export HF_HOME="${HF_HOME:-$MAIN/.hf}" VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$MAIN/.cache/vllm}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

if [ "${CPU_ONLY:-0}" = 1 ]; then
  # Rebuild every table and figure from committed embeddings and judge scores; GPU-only steps are listed as skipped.
  [ -x "$PY" ] || PY=python
  RES=results/h200_149
  set -e
  if [ ! -f models/bge-m3/colbert_linear.pt ]; then   # BGE-M3 with its sparse/ColBERT heads (~2.3 GB, once)
    echo ">> downloading BAAI/bge-m3 -> models/bge-m3"
    "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', local_dir='models/bge-m3', ignore_patterns=['onnx/*', '*.onnx'])"
  fi
  "$PY" -m scripts.run_experiment configs/experiments/*.yaml --cpu-only
  "$PY" jobs/make_report.py --res "$RES" --logs logs/h200_149 --l4 results/gcp_l4_149 --h200-53 results/h200/cuda_fp32_torch
  "$PY" jobs/export_dashboard.py --res "$RES" --logs logs/h200_149
  echo "report: $RES/report/REPORT.md   dashboard: $RES/dashboard/index.html"
  exit 0
fi

if [ "$QUICK" = 1 ]; then
  TAG=h200_149_quick
  SEEDS="${SEEDS:-0}"
  THRESHOLDS="0.70 0.80 0.85 0.90 0.95"
  JUDGE_MODELS="${JUDGE_MODELS:-Qwen/Qwen2.5-1.5B-Instruct}"
  PIPE_THRESHOLDS="0.60,0.87"
  PIPE_JUDGE_TS="1e-8 0.5"
  SPLIT_SEEDS="0"
  SCALING_ARGS="--sizes 10000 100000 --search-dtypes fp32 bf16 --embed-dtypes fp32 bf16 --embed-batches 1 32 --cpu-embed-batches 1"
  REGIME_ARGS="--thresholds 0.85 --zipf-n 500"
  CANON_MODELS="${CANON_MODELS:-Qwen/Qwen3-0.6B}"
  CANON_PRECISIONS="${CANON_PRECISIONS:-hf:none vllm:fp8}"
  CANON_BIG="${CANON_BIG-}"
  CANON_PREQUANT="${CANON_PREQUANT-}"
  BAND_MODELS="${BAND_MODELS:-Qwen/Qwen3-0.6B}"
  BAND_PRECISIONS="${BAND_PRECISIONS:-hf:none vllm:fp8}"
  BAND_ARGS="--edges 0.80 --per-cell 100 --per-other 50"
  DIAG_MODEL="${DIAG_MODEL:-Qwen/Qwen3-0.6B}"
  DIAG_PRECISIONS="${DIAG_PRECISIONS:-hf:none vllm:fp8}"
  PROFILE_ARGS="${PROFILE_ARGS-"--queries 100 --encoder-batches 1 32 --judge-quants none nf4 --judge-batches 1 16"}"
else
  TAG=h200_149
  SEEDS="${SEEDS:-0 1 2 3 4}"
  THRESHOLDS="0.70 0.75 0.80 0.85 0.90 0.92 0.95 0.98"
  JUDGE_MODELS="${JUDGE_MODELS:-Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen3-0.6B}"
  PIPE_THRESHOLDS="0.60,0.70,0.80,0.85,0.87,0.90,0.95"
  PIPE_JUDGE_TS="1e-8 1e-6 1e-4 1e-2 0.5"
  SPLIT_SEEDS="0 1 2"
  SCALING_ARGS="--sizes 10000 100000 1000000"   # 10M vectors = ~41 GB fp32: more than the ~24 GB left free
  REGIME_ARGS="--thresholds 0.80 0.85 0.90 --zipf-n 1000"
  ALLP="hf:none hf:int8 hf:nf4 vllm:none vllm:fp8"
  CANON_MODELS="${CANON_MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen2.5-3B-Instruct}"   # = the L4 list
  CANON_PRECISIONS="${CANON_PRECISIONS:-$ALLP}"
  # 8B: vLLM fp16 (~16 GB weights) cannot fit the 0.11 share; HF fp16 needs ~17 GB of the ~24 GB free (skipped if not)
  CANON_BIG="${CANON_BIG-Qwen/Qwen3-8B=hf:nf4,hf:int8,vllm:fp8,hf:none}"
  # pre-quantized checkpoints (docs/L4_SWEEP_COMMANDS.md B3b): each is its own repo, compared with its base model
  CANON_PREQUANT="${CANON_PREQUANT-Qwen/Qwen3-4B-AWQ=vllm:awq Qwen/Qwen3-8B-AWQ=vllm:awq Qwen/Qwen2.5-3B-Instruct-AWQ=vllm:awq Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4=vllm:gptq Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8=vllm:gptq}"
  BAND_MODELS="${BAND_MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B}"
  BAND_PRECISIONS="${BAND_PRECISIONS:-$ALLP}"
  BAND_ARGS="--edges 0.80 --per-cell 400 --per-other 200"
  DIAG_MODEL="${DIAG_MODEL:-Qwen/Qwen3-4B}"
  DIAG_PRECISIONS="${DIAG_PRECISIONS:-$ALLP}"
  PROFILE_ARGS="${PROFILE_ARGS-}"
fi
PROFILE_JUDGE="${PROFILE_JUDGE:-Qwen/Qwen2.5-1.5B-Instruct}"
CAPS="0.02 0.05 0.10"
PIPE_JUDGE="${PIPE_JUDGE:-Qwen/Qwen3-4B}"
PIPE_JUDGE_T="${PIPE_JUDGE_T:-9.970206771292517e-09}"   # judge-min threshold the pipeline team picked (diagnostic q4b)
SCORER="${SCORER-configs/scorers/learned_149.json}"                     # committed 149-question scorer, same one the L4 runs used
RES="results/$TAG"
LOGS="logs/$TAG"
# STAGES="${*:-preflight baseline scaling scorer judge pipeline cachebench report pack}"
STAGES="${*:-preflight baseline profile scorer canon bands diagnostic judge scaling cachebench report dashboard pack}"

# One config per run so QUICK results never mix with the full run.
CFG="configs/_run_$TAG.yaml"
# printf 'extends: %s\npaths:\n  results: %s\n' "$BASE_CFG" "$RES" > "$CFG"
# cuda:0 explicitly: several judge-branch scripts never pick CUDA on "auto"
printf 'extends: %s\nruntime:\n  device: cuda:0\npaths:\n  results: %s\n' "$BASE_CFG" "$RES" > "$CFG"

mkdir -p "$LOGS/.done" "$RES"
exec > >(tee -a "$LOGS/run_all.log") 2>&1
[ -f "$LOGS/stages.csv" ] || echo "stage,start,end,seconds,status,gpu_used_before_mb,gpu_util_before_pct" > "$LOGS/stages.csv"
[ -f "$LOGS/steps.csv" ]  || echo "stage,step,end,seconds,rc" > "$LOGS/steps.csv"

# ---------------------------------------------------------------- helpers
gpu_q() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' '; }

MON_PID=""
if command -v nvidia-smi >/dev/null 2>&1; then
  [ -f "$LOGS/gpu_monitor.csv" ] || echo "timestamp,memory_used_mb,memory_total_mb,util_pct,power_w" > "$LOGS/gpu_monitor.csv"
  nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw \
             --format=csv,noheader,nounits -l 1 >> "$LOGS/gpu_monitor.csv" 2>/dev/null &
  MON_PID=$!
fi
trap '[ -n "$MON_PID" ] && kill "$MON_PID" 2>/dev/null' EXIT

CUR=""; STAGE_FAIL=0
step() {   # step <name> <command...>: run, log, time, record the exit code, never abort the run
  local name="$1"; shift
  echo ""; echo ">>> [$CUR/$name] $(date '+%F %T')  $*"
  local t0=$SECONDS
  "$@" 2>&1 | tee -a "$LOGS/$CUR.log"
  local rc=${PIPESTATUS[0]}
  echo "<<< [$CUR/$name] rc=$rc  $((SECONDS - t0)) s"
  echo "$CUR,$name,$(date -Is),$((SECONDS - t0)),$rc" >> "$LOGS/steps.csv"
  [ "$rc" -eq 0 ] || STAGE_FAIL=1
  return "$rc"
}

vllm_fits() {   # is there room for vLLM's share of the card right now?
  local util free total need
  util=$("$PY" -c "from safecache.config import load_config; print(load_config('$CFG')['judge']['gpu_memory_utilization'])")
  free=$(gpu_q memory.free); total=$(gpu_q memory.total)
  need=$(awk -v u="$util" -v t="$total" 'BEGIN { printf "%d", u * t + 2048 }')
  if [ "${free:-0}" -lt "$need" ]; then
    echo "!! vLLM needs ~$need MB (share $util of $total MB + 2 GB margin) but only $free MB is free: skipping."
    echo "!! lower judge.gpu_memory_utilization in configs/h200_shared_149.yaml or wait for the other job."
    STAGE_FAIL=1
    return 1
  fi
}

inpipe() { (cd "$PIPE" && "$@"); }
to_file() { local out="$1"; shift; "$@" > "$out"; local rc=$?; cat "$out"; return $rc; }

run_stage() {
  local s="$1"
  if ! declare -F "stage_$s" >/dev/null; then echo "!! unknown stage '$s'"; return; fi
  case "$s" in preflight|report|dashboard|pack) ;; *)
    if [ -f "$LOGS/.done/$s" ] && [ "$FORCE" != 1 ]; then echo "== skip $s (done before; FORCE=1 re-runs it)"; return; fi ;;
  esac
  CUR="$s"; STAGE_FAIL=0
  local mem0 util0 start t0
  mem0=$(gpu_q memory.used); util0=$(gpu_q utilization.gpu); start=$(date -Is); t0=$SECONDS
  echo ""; echo "==================== stage $s  $start  (GPU: ${mem0:-?} MB used, ${util0:-?}% busy)"
  if [ "${util0:-0}" -gt 10 ] 2>/dev/null; then
    echo "!! GPU already ${util0}% busy (another user's job): timings from this stage will be noisy"
  fi
  "stage_$s"
  local status=OK
  [ "$STAGE_FAIL" -eq 0 ] || status=FAIL
  echo "$s,$start,$(date -Is),$((SECONDS - t0)),$status,${mem0:-},${util0:-}" >> "$LOGS/stages.csv"
  [ "$status" = OK ] && touch "$LOGS/.done/$s"
  echo "==================== stage $s $status in $(( (SECONDS - t0) / 60 )) min $(( (SECONDS - t0) % 60 )) s"
}

# ---------------------------------------------------------------- stages
stage_preflight() {
  step nvidia_smi nvidia-smi
  step versions bash -c "'$PY' -m pip list 2>/dev/null || uv pip list --python '$PY'"
  step check_env "$PY" -m scripts.check_env --config "$CFG"
  step tests "$PY" -m pytest -q tests
}

stage_baseline() {
  # shellcheck disable=SC2086
  step sweep "$PY" -m scripts.run_baselines --config "$CFG" --seeds $SEEDS --thresholds $THRESHOLDS --workers 1
  step precision_parity "$PY" -m scripts.precompute_embeddings --config "$CFG" --dtypes fp32 tf32 bf16 fp16
  # the sweep writes to $RES/<device>_<dtype>_<store>/ (cuda_fp32_torch on the H200): use the newest one
  local SW
  SW=$(ls -t "$RES"/*/*_baseline_summary.csv 2>/dev/null | grep -v /pipeline/ | head -n1)
  if [ -z "$SW" ]; then echo "!! no sweep summary: skipping hard negatives and plots"; STAGE_FAIL=1; return; fi
  SW=$(dirname "$SW")
  step hard_negatives "$PY" -m scripts.analyze_hard_negatives --config "$CFG" \
       --runs "$SW/*_cosine_t*_s*.json" --out "$RES/hard_negatives"
  step plots "$PY" -m scripts.make_plots --results "$SW" --hn "$RES/hard_negatives"
}

stage_scaling() {
  # shellcheck disable=SC2086
  step scaling "$PY" -m scripts.bench_scaling --config "$CFG" $SCALING_ARGS
}

stage_profile() {
  # numbers + traces only; open traces/*.json in https://ui.perfetto.dev
  # shellcheck disable=SC2086
  step profile "$PY" -m scripts.profile_hit_path --config "$CFG" --device cuda:0 --judge-model "$PROFILE_JUDGE" \
       --out "$RES/profile" $PROFILE_ARGS
}

judge_runs() {   # judge_runs <module> <out> <models> <precisions> [extra args...]: one step per model x precision
  local mod="$1" out="$2" models="$3" precs="$4"; shift 4
  local M P B Q py
  for M in $models; do
    for P in ${precs//,/ }; do
      B="${P%%:*}"; Q="${P##*:}"; py="$PY"
      if [ "$B" = vllm ]; then vllm_fits || continue; py="$VPY"; fi
      step "$(basename "$M")_${B}_$Q" "$py" -m "$mod" --config "$CFG" --device cuda:0 --out "$out" \
           --model "$M" --backend "$B" --quant "$Q" "$@"
    done
  done
}

stage_canon() {
  # same runs as scripts/run_canon_sweep.sh, one logged + timed step per (model, precision)
  local OUT="$RES/judge_canon" spec
  mkdir -p "$OUT"
  judge_runs scripts.eval_judge_canon "$OUT" "$CANON_MODELS" "$CANON_PRECISIONS"
  for spec in $CANON_BIG $CANON_PREQUANT; do judge_runs scripts.eval_judge_canon "$OUT" "${spec%%=*}" "${spec#*=}"; done
  # step plot "$PY" -m scripts.plot_judge_canon --dir "$OUT"     (removed on the judge branch: replaced by Part C)
  canon_analysis "$OUT"
}

canon_analysis() {   # the team's Part C (docs/L4_SWEEP_COMMANDS.md C1): CPU only, rebuilt from the judged pairs
  local D="$1" C="configs/local_149.yaml" S
  step heldout "$PY" -m scripts.canon_heldout --config "$C" --dir "$D"
  for S in plot_canon_curves plot_canon_quant plot_canon_latency; do step "$S" "$PY" -m "scripts.$S" --dir "$D"; done
  step plot_canon_top "$PY" -m scripts.plot_canon_top --dir "$D" --top 3 --models 2
  step best_config "$PY" -m scripts.table_canon_best_config --config "$C" --dir "$D"
  step variants "$PY" -m scripts.eval_canon_variants --config "$C" --dir "$D" --tags vllm-none-fp16 vllm-fp8-fp16
  step floor "$PY" -m scripts.eval_canon_floor --config "$C" --dir "$D" --tags vllm-none-fp16 vllm-fp8-fp16
  if compgen -G "$D/*_vllm-awq*_canon.json" >/dev/null || compgen -G "$D/*_vllm-gptq*_canon.json" >/dev/null; then
    for S in plot_canon_curves plot_canon_quant plot_canon_latency plot_canon_top; do
      step "${S}_quant" "$PY" -m "scripts.$S" --dir "$D" --group quant
    done
    step best_config_quant "$PY" -m scripts.table_canon_best_config --config "$C" --dir "$D" --group quant
  fi
}

stage_bands() {
  # same runs as scripts/run_band_sweep.sh (identical sampled pairs for every model and precision)
  local OUT="$RES/bands"
  mkdir -p "$OUT"
  # shellcheck disable=SC2086
  judge_runs scripts.eval_judge_bands "$OUT" "$BAND_MODELS" "$BAND_PRECISIONS" $BAND_ARGS
  step plot "$PY" -m scripts.plot_bands --dir "$OUT"
}

stage_diagnostic() {
  # same runs as scripts/run_diagnostic_sweep.sh. diagnostic.py writes to a hard-coded results/diagnose:
  # point that at this run's folder (a real folder already there is kept as results/diagnose_before_<date>)
  mkdir -p "$RES/diagnose"
  if [ -d results/diagnose ] && [ ! -L results/diagnose ]; then mv results/diagnose "results/diagnose_before_$(date +%F_%H%M)"; fi
  ln -sfn "$MAIN/$RES/diagnose" results/diagnose
  local NAME P B Q py
  NAME=$(basename "$DIAG_MODEL")
  step baseline "$PY" -m scripts.diagnostic --config "$CFG" --device cuda --tag "$NAME/baseline"
  for P in $DIAG_PRECISIONS; do
    B="${P%%:*}"; Q="${P##*:}"; py="$PY"
    if [ "$B" = vllm ]; then vllm_fits || continue; py="$VPY"; fi
    step "${B}_$Q" "$py" -m scripts.diagnostic --config "$CFG" --device cuda --judge "$DIAG_MODEL" --backend "$B" \
         --quant "$Q" --max-model-len 2048 --tag "$NAME/${B}-$Q"
  done
  step summary to_file "$RES/diagnose/summary_${NAME}.txt" "$PY" -m scripts.summarize_diagnostic "$RES/diagnose"
}

stage_scorer() {
  local s   # loop variable below: must not overwrite run_stage's stage name
  mkdir -p "$RES/scorers"
  step eval_scorers "$PY" -m scripts.eval_scorers --config "$CFG" --device cuda:0 --out "$RES/scorers"
  step calibrate_ltt "$PY" -m scripts.calibrate_ltt --config "$CFG" --device cuda:0 --out "$RES/ltt"
  step train_scorer "$PY" -m scripts.train_scorer --config "$CFG" --device cuda:0 --out "$RES/scorers/learned_149_h200.json"
  # shellcheck disable=SC2086
  step holdout "$PY" -m scripts.run_learned_holdout --config "$CFG" --device cuda:0 --split-seeds $SPLIT_SEEDS \
       --out "$RES/learned"
  for cap in $CAPS; do
    for s in $SEEDS; do
      step "learned_c${cap}_s$s" "$PY" -m scripts.run_bench --config "$CFG" --name "learned_c${cap}_s$s" --mode learned \
           --queries "data/processed/bench149_seed$s.jsonl" --model "$SCORER" --cap "$cap"
    done
  done
  # canonical-cache protocol (the shortlist the canon judge stage builds on) and stream-vs-warm scorer comparison
  step scorers_canon "$PY" -m scripts.eval_scorers_canon --config "$CFG" --device cuda:0 --out "$RES/scorers_canon"
  step scorers_canon_plots "$PY" -m scripts.plot_scorers --dir "$RES/scorers_canon"
  step scorer_compare "$PY" -m scripts.eval_scorer_compare --config "$CFG" --device cuda:0 --out "$RES/scorer_compare"
}

stage_judge() {
  local J="$RES/judge"
  mkdir -p "$J"
  for M in $JUDGE_MODELS; do
    local b SP
    b=$(basename "$M"); SP="$RES/spike/$b"; mkdir -p "$SP"
    step "spike_hf_$b" "$PY" -m scripts.judge_parity_spike run --config "$CFG" --backend hf --model "$M" --out "$SP/hf.json"
    if vllm_fits; then
      step "spike_vllm_$b" "$VPY" -m scripts.judge_parity_spike run --config "$CFG" --backend vllm --model "$M" --out "$SP/vllm.json"
      step "spike_compare_$b" to_file "$SP/compare.txt" "$PY" -m scripts.judge_parity_spike compare "$SP/hf.json" "$SP/vllm.json"
    fi
    for Q in none int8 nf4; do
      step "hf_${Q}_$b" "$PY" -m scripts.eval_judge --config "$CFG" --device cuda:0 --out "$J" --scorer "$SCORER" \
           --model "$M" --backend hf --quant "$Q"
    done
    for Q in none fp8; do
      vllm_fits || continue
      step "vllm_${Q}_$b" "$VPY" -m scripts.eval_judge --config "$CFG" --device cuda:0 --out "$J" --scorer "$SCORER" \
           --model "$M" --backend vllm --quant "$Q"
    done
    step "quant_table_$b" "$PY" -m scripts.eval_judge_quant --config "$CFG" --device cuda:0 --scorer "$SCORER" \
         --dir "$J" --model "$M"
    local SUM="$J/summary_${M//\//_}.csv" PAR=()
    [ -f "$SP/vllm.json" ] && PAR=(--parity "$SP/hf.json" "$SP/vllm.json")
    [ -f "$SUM" ] && step "plots_$b" "$PY" -m scripts.plot_judge --summary "$SUM" "${PAR[@]}" --out "$RES/plots/$b"
  done
  # shellcheck disable=SC2086
  step heldout "$PY" -m scripts.eval_judge_heldout --config "$CFG" --device cuda:0 --dir "$J" --scorer "$SCORER" \
       --model $JUDGE_MODELS --out "$RES"
  step plots_all "$PY" -m scripts.plot_judge --dir "$J" --summary "$J"/summary_*.csv --spike "$RES"/spike/*/hf.json \
       --out "$RES/plots/all_models"
}

stage_pipeline() {
  if [ ! -d "$PIPE/safecache" ]; then echo "!! no pipeline copy at $PIPE (jobs/setup_server.sh unpacks it)"; STAGE_FAIL=1; return; fi
  [ -e "$PIPE/models" ] || ln -s "$MAIN/models" "$PIPE/models"
  # the pipeline scripts write to a hard-coded results/: point it into this run's results folder
  if [ -d "$PIPE/results" ] && [ ! -L "$PIPE/results" ]; then mv "$PIPE/results" "$PIPE/results_committed"; fi
  mkdir -p "$MAIN/$RES/pipeline"
  ln -sfn "$MAIN/$RES/pipeline" "$PIPE/results"
  local PSEEDS JSPECS="" t
  PSEEDS=$(echo $SEEDS | tr ' ' ,)
  for t in $PIPE_JUDGE_TS; do JSPECS="$JSPECS,slots+judge-min:$PIPE_JUDGE@$t"; done

  # offline (warm cache) experiments.  --device cuda (not cuda:0): the pipeline judge runs fp16 only on "cuda"
  step diag_q4b inpipe "$PY" -m scripts.diagnostic --judge "$PIPE_JUDGE" --device cuda --tag q4b
  [ "$QUICK" = 1 ] || step diag_q17b inpipe "$PY" -m scripts.diagnostic --judge Qwen/Qwen3-1.7B --device cuda --tag q17b
  step verifiers inpipe "$PY" -m scripts.eval_verifiers --device cuda
  step eval_final inpipe "$PY" -m scripts.eval_final --judge "$PIPE_JUDGE"
  step probes to_file "$MAIN/$RES/pipeline/probes.txt" inpipe "$PY" -m scripts.eval_probes --verifiers none,slots,slots+ans

  # streams: judge threshold sweep first, main sweep last (make_plots reads the newest summary)
  step stream_judge_thresholds inpipe "$PY" -m scripts.run_baselines --seeds "$PSEEDS" --thresholds 0.60 \
       --verifiers "${JSPECS#,}" --device cuda
  step stream_sweep inpipe "$PY" -m scripts.run_baselines --seeds "$PSEEDS" --thresholds "$PIPE_THRESHOLDS" \
       --verifiers "none,slots,slots+judge-min:$PIPE_JUDGE@$PIPE_JUDGE_T" --device cuda
  # the pipeline copy of analyze_hard_negatives crashes on questions without paraphrases: use the fixed one here,
  # writing where the pipeline's analyze_diff_types / make_plots look (results/hard_negatives)
  step hard_negatives "$PY" -m scripts.analyze_hard_negatives --config "$CFG" \
       --runs "$RES/pipeline/*_cosine_t*_none_s*.json" --out "$RES/pipeline/hard_negatives"
  step diff_types inpipe "$PY" -m scripts.analyze_diff_types --batch latest
  step plots inpipe "$PY" -m scripts.make_plots
  step plot_stream_verifiers inpipe "$PY" -m scripts.plot_stream_verifiers

  # adapter research track (appends to runs.csv: start clean)
  rm -f "$MAIN/$RES/pipeline/adapter/runs.csv"
  local s   # loop variable: must not overwrite run_stage's stage name
  for s in $SEEDS; do step "adapter_s$s" inpipe "$PY" -m scripts.train_adapter --seed "$s"; done
  step adapter_summary to_file "$MAIN/$RES/pipeline/adapter_summary.txt" inpipe "$PY" -m scripts.summarize_adapter
}

stage_cachebench() {
  # 1. workload regimes through the real cache (GPU encoder; exits 2 if a stale/unauthorized answer is served)
  # shellcheck disable=SC2086
  step regimes "$PY" -m scripts.bench_regimes --config "$CFG" --seeds $SEEDS --scorer "$SCORER" --caps 0.05 $REGIME_ARGS
  # 2. one measurement suite over every stream run so far (CPU)
  local SW RUNS=()
  SW=$(ls -t "$RES"/*/*_baseline_summary.csv 2>/dev/null | grep -v /pipeline/ | head -n1)
  [ -n "$SW" ] && RUNS+=("cosine=$(dirname "$SW")/*_cosine_t*_s*.json")
  compgen -G "$RES/*_learned_c*_s*.json" >/dev/null && RUNS+=("learned=$RES/*_learned_c*_s*.json")
  # pipeline-branch streams (only there if the old pipeline stage was run)
  # compgen -G "$RES/pipeline/*_cosine_t*_slots_s*.json" >/dev/null && RUNS+=("slots=$RES/pipeline/*_cosine_t*_slots_s*.json")
  # compgen -G "$RES/pipeline/*_slots_judge-min*_s*.json" >/dev/null && \
  #   RUNS+=("slots+judge=$RES/pipeline/*_cosine_t*_slots_judge-min*_s*.json")
  if [ ${#RUNS[@]} -eq 0 ]; then echo "!! no stream runs to score yet"; STAGE_FAIL=1; return; fi
  step metrics "$PY" -m scripts.cache_metrics --config "$CFG" --out "$RES/cache_metrics" --runs "${RUNS[@]}"
}

stage_report() {
  step report "$PY" jobs/make_report.py --res "$RES" --logs "$LOGS" --l4 results/gcp_l4_149 --h200-53 results/h200/cuda_fp32_torch
}

stage_dashboard() {
  # static export (<results>/dashboard/); the public W&B project is filled from the laptop (no API key on the server)
  step export "$PY" jobs/export_dashboard.py --res "$RES" --logs "$LOGS"
}

stage_pack() {
  step pack tar -czf "$HOME/${TAG}_results.tgz" "$RES" "$LOGS"
  echo "copy back from the laptop:  scp <user>@<server>:~/${TAG}_results.tgz ."
}

# ---------------------------------------------------------------- main
echo "run_all start $(date -Is)  stages: $STAGES  quick=$QUICK  config=$CFG  results=$RES"
# echo "judge models: $JUDGE_MODELS | pipeline judge: $PIPE_JUDGE @ $PIPE_JUDGE_T | seeds: $SEEDS"
echo "canon: [$CANON_MODELS] x [$CANON_PRECISIONS] + [$CANON_BIG] + [$CANON_PREQUANT] | bands: [$BAND_MODELS] | diagnostic: $DIAG_MODEL"
echo "stream judge: [$JUDGE_MODELS] | seeds: $SEEDS"
T_ALL=$SECONDS
for s in $STAGES; do run_stage "$s"; done
echo ""; echo "run_all finished in $(( (SECONDS - T_ALL) / 60 )) min. Stage summary:"
column -s, -t < "$LOGS/stages.csv" 2>/dev/null || cat "$LOGS/stages.csv"
echo "report: $RES/report/REPORT.md"
