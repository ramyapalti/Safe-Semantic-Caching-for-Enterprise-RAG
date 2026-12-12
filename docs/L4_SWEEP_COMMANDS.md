# L4 judge sweep: setup and run commands only
Models: Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen2.5-3B-Instruct. Precisions: hf fp16/int8/nf4, vllm fp16/fp8. Untested on the L4.
Details and caveats: `docs/RUN_EXPERIMENTS.md` section O.

## 0. On the laptop, once: push the new code
These files are untracked on the laptop; the VM cannot pull them until they are committed and pushed.
```bash
git add safecache/verify.py scripts/eval_judge_canon.py scripts/eval_scorer_compare.py scripts/eval_scorers_canon.py \
        scripts/plot_judge_canon.py scripts/plot_scorers.py scripts/run_canon_sweep.sh
git commit -m "canonical-cache judge sweep"
git push origin judge
```

## 1. On the VM, once: setup
```bash
cd ~/Safe-Semantic-Caching-for-RAG
git switch judge && git pull
nvidia-smi                                   # must show the L4
bash scripts/setup_judge_envs.sh             # builds .venv and .venv-vllm, downloads BGE-M3 (20-40 min, once)
ls safecache/verify.py scripts/eval_judge_canon.py scripts/run_canon_sweep.sh \
   data/processed/miss_answers_149.jsonl models/bge-m3 >/dev/null && echo "files ok"
```
No token is needed for these four models. For a gated model only: `export HF_TOKEN=hf_xxx` (same terminal, never in a file).

## 2. Smoke test (about 3 min)
```bash
tmux new -s canon                            # reattach later: tmux attach -t canon
export CFG=configs/gcp_l4_149.yaml OUT=results/gcp_l4_149/judge_canon
MODELS=Qwen/Qwen3-0.6B PRECISIONS="hf:none vllm:fp8" bash scripts/run_canon_sweep.sh
```

## 3. The sweep (one run after the other; a failed run is skipped and listed at the end)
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
Never run two sweeps at once on the one L4. If a vLLM run runs out of memory: `GPU_UTIL=0.70 MAX_LEN=1024 PRECISIONS="vllm:none vllm:fp8" bash scripts/run_canon_sweep.sh`.

## 4. Results and plot
```bash
ls results/gcp_l4_149/judge_canon/plots/                 # judge_canon.png is written at the end
.venv/bin/python -m scripts.plot_judge_canon --dir results/gcp_l4_149/judge_canon      # redo the plot
```
Files: `results/gcp_l4_149/judge_canon/*_canon.json` (one per run), `cache_*.json` (keep), `results/gcp_l4_149/canon_sweep.log`.

## 5. Bring results back
```bash
# on the VM: commit the results folder to a results branch, not to `judge`
git switch -c results-l4-canon && git add -f results/gcp_l4_149 && git commit -m "L4 canon sweep results" && git push origin results-l4-canon
git switch judge
# on the laptop
git fetch && git checkout origin/results-l4-canon -- results/gcp_l4_149
```
