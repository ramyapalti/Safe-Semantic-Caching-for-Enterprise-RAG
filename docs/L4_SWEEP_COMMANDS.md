# Judge sweep (canonical cache): setup and run commands only
Part A = L4 VM, Part B = H200 (own VM), Part B2 = shared H200. Precisions: hf fp16/int8/nf4, vllm fp16/fp8. Untested on GPU.
Details and caveats: `docs/RUN_EXPERIMENTS.md` section O. Do not compare L4 and H200 latencies; agreement and accuracy transfer.

## 0. On the laptop, once: push the new code (both parts need it)
These files are untracked on the laptop; the VMs cannot pull them until they are committed and pushed.
```bash
git add safecache/verify.py scripts/eval_judge_canon.py scripts/eval_scorer_compare.py scripts/eval_scorers_canon.py \
        scripts/plot_judge_canon.py scripts/plot_scorers.py scripts/run_canon_sweep.sh
git commit -m "canonical-cache judge sweep"
git push origin judge
```

---

# PART A: L4 (24 GB), models Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen2.5-3B-Instruct

## A1. Setup on the L4 VM, once
```bash
cd ~/Safe-Semantic-Caching-for-RAG
git switch judge && git pull
nvidia-smi                                   # must show the L4
bash scripts/setup_judge_envs.sh             # builds .venv and .venv-vllm, downloads BGE-M3 (20-40 min, once)
ls safecache/verify.py scripts/eval_judge_canon.py scripts/run_canon_sweep.sh \
   data/processed/miss_answers_149.jsonl models/bge-m3 >/dev/null && echo "files ok"
```
No token is needed for these four models. For a gated model only: `export HF_TOKEN=hf_xxx` (same terminal, never in a file).

## A2. Smoke test (about 3 min)
```bash
tmux new -s canon                            # reattach later: tmux attach -t canon
export CFG=configs/gcp_l4_149.yaml OUT=results/gcp_l4_149/judge_canon
MODELS=Qwen/Qwen3-0.6B PRECISIONS="hf:none vllm:fp8" bash scripts/run_canon_sweep.sh
```

## A3. The sweep (one run after the other; a failed run is skipped and listed at the end)
```bash
# all four models x all five precisions (about 1-2 h, estimate)
time bash scripts/run_canon_sweep.sh

# or one model at a time
MODELS=Qwen/Qwen3-0.6B bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen3-1.7B bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen3-4B bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen2.5-3B-Instruct bash scripts/run_canon_sweep.sh

# or by precision (fast vLLM first, slow bitsandbytes later)
PRECISIONS="vllm:fp8 vllm:none" bash scripts/run_canon_sweep.sh
PRECISIONS="hf:none hf:int8 hf:nf4" bash scripts/run_canon_sweep.sh

# unattended (survives logout)
nohup bash scripts/run_canon_sweep.sh > canon_nohup.log 2>&1 &
tail -f results/gcp_l4_149/canon_sweep.log
```
The L4 runs one sweep at a time (vLLM takes 80% of the memory). If a vLLM run runs out of memory: `GPU_UTIL=0.70 MAX_LEN=1024 PRECISIONS="vllm:none vllm:fp8" bash scripts/run_canon_sweep.sh`. No 8B on the L4.

## A3b. Pre-quantized weights on vLLM (AWQ / GPTQ), optional, untested
`vllm:fp8` already quantizes the fp16 checkpoint when it loads. AWQ and GPTQ need a checkpoint that was quantized beforehand, so each run uses a different repo name: run them separately from the main sweep, one `PRECISIONS` per command. Repos that exist on the Hub (checked): `Qwen/Qwen3-4B-AWQ`, `Qwen/Qwen3-8B-AWQ`, `Qwen/Qwen3-0.6B-GPTQ-Int8`, `Qwen/Qwen3-1.7B-GPTQ-Int8`, `Qwen/Qwen2.5-3B-Instruct-AWQ`, `-GPTQ-Int4`, `-GPTQ-Int8`, `Qwen/Qwen2.5-1.5B-Instruct-AWQ`. No Qwen3 AWQ for 0.6B/1.7B and no Qwen3-4B GPTQ-Int8.
```bash
MODELS="Qwen/Qwen3-4B-AWQ Qwen/Qwen2.5-3B-Instruct-AWQ" PRECISIONS="vllm:awq" bash scripts/run_canon_sweep.sh
MODELS="Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4" PRECISIONS="vllm:gptq" bash scripts/run_canon_sweep.sh
MODELS="Qwen/Qwen3-0.6B-GPTQ-Int8 Qwen/Qwen3-1.7B-GPTQ-Int8 Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8" PRECISIONS="vllm:gptq" bash scripts/run_canon_sweep.sh
```
Each repo is a different model name, so its results and judged-pair cache are separate and it shows up as its own entry in the plot. Compare it with the fp16 and fp8 runs of the base model (same scores should be close). Each download is a few GB, so check `df -h /` first.

## A4. Results, plot, bring back
```bash
ls results/gcp_l4_149/judge_canon/plots/                 # judge_canon.png is written at the end
.venv/bin/python -m scripts.plot_judge_canon --dir results/gcp_l4_149/judge_canon      # redo the plot
# on the VM: commit the results folder to a results branch, not to `judge`
git switch -c results-l4-canon && git add -f results/gcp_l4_149 && git commit -m "L4 canon sweep results" && git push origin results-l4-canon
git switch judge
# on the laptop
git fetch && git checkout origin/results-l4-canon -- results/gcp_l4_149
```
Files: `results/gcp_l4_149/judge_canon/*_canon.json` (one per run), `cache_*.json` (keep, never delete), `results/gcp_l4_149/canon_sweep.log`.

---

# PART B: H200 on its own VM (whole card, 141 GB), Qwen3 0.6B / 1.7B / 4B / 8B and Qwen2.5-3B-Instruct

## B1. Setup on the H200 VM, once
```bash
cd ~/Safe-Semantic-Caching-for-RAG
git switch judge && git pull
nvidia-smi                                   # must show the H200
bash scripts/setup_judge_envs.sh             # .venv + .venv-vllm + BGE-M3 (20-40 min, once)
ls safecache/verify.py scripts/eval_judge_canon.py scripts/run_canon_sweep.sh configs/gcp_h200.yaml \
   data/processed/miss_answers_149.jsonl models/bge-m3 >/dev/null && echo "files ok"
```

## B2. Smoke test (about 3 min)
```bash
tmux new -s canon
export CFG=configs/gcp_h200.yaml OUT=results/gcp_h200_149/judge_canon
MODELS=Qwen/Qwen3-0.6B PRECISIONS="hf:none vllm:fp8" bash scripts/run_canon_sweep.sh
```

## B3. The sweep
```bash
# all five models x all five precisions (8B fp16 about 16 GB: fits the whole H200; HF int8/nf4 are slow, as on the L4)
time MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen2.5-3B-Instruct" bash scripts/run_canon_sweep.sh

# or one model at a time
MODELS=Qwen/Qwen3-8B bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen3-4B bash scripts/run_canon_sweep.sh

# or by precision
PRECISIONS="vllm:fp8 vllm:none" bash scripts/run_canon_sweep.sh
PRECISIONS="hf:none hf:int8 hf:nf4" bash scripts/run_canon_sweep.sh

# unattended
nohup env MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B" bash scripts/run_canon_sweep.sh > canon_nohup.log 2>&1 &
tail -f results/gcp_h200_149/canon_sweep.log
```
(`MODELS` default in the script is the L4 list of four; set it as above to add 8B.) Optional latency under real load needs the GPU idle: check `nvidia-smi` shows no other jobs before timing runs.

## B3b. Pre-quantized weights on vLLM (AWQ / GPTQ), optional, untested
Same idea as A3b: `vllm:fp8` already quantizes at load time, AWQ and GPTQ need a checkpoint quantized beforehand, so each run uses its own repo name and its own `PRECISIONS`. Run after the main sweep (B3), with `CFG=configs/gcp_h200.yaml OUT=results/gcp_h200_149/judge_canon` exported as in B2. On the whole H200 the 8B AWQ also fits. Check `df -h /` first (each repo is a few GB).
```bash
# 4-bit AWQ: Qwen3 4B and 8B, Qwen2.5 3B
MODELS="Qwen/Qwen3-4B-AWQ Qwen/Qwen3-8B-AWQ Qwen/Qwen2.5-3B-Instruct-AWQ" PRECISIONS="vllm:awq" bash scripts/run_canon_sweep.sh
# GPTQ int4 and int8 (Qwen2.5 3B)
MODELS="Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8" PRECISIONS="vllm:gptq" bash scripts/run_canon_sweep.sh
# optional: GPTQ-Int8 of the small Qwen3 models (weak judges, low priority)
MODELS="Qwen/Qwen3-0.6B-GPTQ-Int8 Qwen/Qwen3-1.7B-GPTQ-Int8" PRECISIONS="vllm:gptq" bash scripts/run_canon_sweep.sh
```
Compare each with the fp16 and fp8 runs of its base model (`Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen2.5-3B-Instruct`). Repos that exist (checked): Qwen3-4B-AWQ, Qwen3-8B-AWQ, Qwen3-0.6B/1.7B-GPTQ-Int8, Qwen2.5-3B-Instruct AWQ / GPTQ-Int4 / GPTQ-Int8. There is no Qwen3 AWQ for 0.6B/1.7B and no Qwen3-4B GPTQ-Int8. Latencies from the H200 are not comparable with the L4.

## B4. Results, plot, bring back
```bash
.venv/bin/python -m scripts.plot_judge_canon --dir results/gcp_h200_149/judge_canon
git switch -c results-h200-canon && git add -f results/gcp_h200_149 && git commit -m "H200 canon sweep results" && git push origin results-h200-canon
git switch judge
# on the laptop
git fetch && git checkout origin/results-h200-canon -- results/gcp_h200_149
```
Files: `results/gcp_h200_149/judge_canon/*_canon.json`, `cache_*.json`, `results/gcp_h200_149/canon_sweep.log`.

---

# PART B2: shared team H200 (about 15 GB share, the config `h200_shared.yaml`)
Use only if you do not have your own H200 VM. 8B fp16 will not fit the share; keep to four-bit/fp8 for 8B.
```bash
export CFG=configs/h200_shared.yaml OUT=results/h200_shared_149/judge_canon
nvidia-smi                                                       # see what the others are using first
MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen2.5-3B-Instruct" bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen3-8B PRECISIONS="hf:nf4 vllm:fp8" bash scripts/run_canon_sweep.sh
```
Latencies on a shared GPU are noisy; each result JSON records the GPU utilization before timing.
