# Part 3 on the H200: cold start and limited cache, with real GPU latency

This folder runs every Part 3 experiment from the architecture deck (`docs/safecache_architecture_draft.pptx`) on the H200, so the deck can show H200 latency instead of laptop latency.

What it runs:

- Two setups.
  - Baseline: cosine top 5, then the Qwen3-4B judge. This is the company's current design.
  - Ours: cosine top 5, then the slot rules, then the Qwen3-4B judge.
- Four spot-check options for each setup.
  - None.
  - Random: run RAG again on 2% of hits.
  - Sure but alone: run RAG again when the judge score is above 0.9 and at least 2 of the top 3 candidates score below 0.5.
  - Judge unsure: run RAG again when the judge score is below 0.01.
- Two workloads.
  - The 460-query streams, where the cache starts empty and has no size limit (seeds 0, 1 and 2).
  - 5,000 queries where some questions are much more popular than others, with the cache holding 10%, 25% or 50% of the questions.

It needs about 11 GB of GPU memory and about 1 hour. Nothing needs sudo.

## Steps

### 1. Get the code (once)

```bash
git clone -b sv-main https://github.com/Sentarian/Safe-Semantic-Caching-for-RAG.git ~/safecache
cd ~/safecache
```

If you already have a clone: `git fetch && git switch sv-main && git pull`.

The question files and streams are in git (`data/processed/`), so no data needs to be copied.

### 2. Set up (once, about 15 minutes)

```bash
bash h200/setup.sh
```

This builds `.venv` with a CUDA build of PyTorch, downloads BGE-M3 to `models/bge-m3` and Qwen3-4B to `.hf/`, and runs a GPU check. Qwen3-4B is public, so no Hugging Face token is needed. The last lines print the GPU, how much memory is free, and whether someone else is computing on it.

### 3. Check that the GPU is quiet

The H200 is shared. Another user's server holds most of its memory. Our timings are only clean while that server is idle.

```bash
nvidia-smi
```

Look at `GPU-Util`. Start when it shows 0% or close to it. Do not stop or restart processes that are not yours.

### 4. Run everything (about 1 hour)

```bash
tmux new -s part3
bash h200/run_all.sh
```

To leave it running: press `Ctrl-b`, then `d`. To come back: `tmux attach -t part3`.

The last line prints the file to send back, for example:

```
>> done. Send this file back: /home/.../results/h200_part3/2026-12-16_101500_hf-bf16.tar.gz
```

### 5. Send the result back

Send that one `.tar.gz` file to Shubham (a few MB). Everything needed is inside it.

## Optional: a second run with vLLM

This gives the judge latency with the vLLM engine as well. Ramya's L4 tests found vLLM 1.2 to 1.8 times faster than Hugging Face for the 4B judge (51 and 34 ms per call against 63 ms).

```bash
bash scripts/setup_judge_envs.sh          # once: builds .venv-vllm
BACKEND=vllm bash h200/run_all.sh
```

vLLM takes a fixed share of GPU memory: 0.11 of the H200, about 16 GB. If it fails to start because memory is short, run `nvidia-smi` and try again when more memory is free.

## What the run produces

Everything goes to `results/h200_part3/<date>_<backend>/`:

| File | What it holds |
|---|---|
| `env.json` | GPU, driver, package versions, and who else was using the GPU at the start |
| `judge_cache/` | The judge's P(Yes) for every pair a run can ask about, scored on the H200 |
| `timing.csv`, `timing.json` | Latency of one query at a time: embedding, cosine top 5 at three cache sizes, and the judge per candidate (p50, p95, p99) |
| `replay_summary.md`, `replay_runs.csv` | Correct and wrong hits for every setup, spot check and workload, using the H200 judge scores |
| `agreement.json` | How often the H200 judge scores fall on the other side of a threshold than the laptop's |
| `live_summary.md`, `live_queries.csv` | Real time per query, with every judge call made on the GPU while the queries run: hit latency, miss overhead, embedding, search and judge time |
| `run.log` | The full console output |

## If something goes wrong

- **The run stopped partway.** Rerun only the stages that are left, writing into the same folder:
  `OUT=results/h200_part3/<the folder> STAGES=replay,live bash h200/run_all.sh`.
  The stages, in order, are `check,prefill,timing,replay,live`.
- **Out of GPU memory.** The other server may have grown. Check `nvidia-smi` and try again later.
- **"someone else is computing on the GPU" warning.** The run continues, but the timings will be noisy. If possible, rerun `STAGES=timing,live` into the same folder when the GPU is quiet.
- **Anything else.** Send `run.log` to Shubham.

## Notes for reading the results

- The judge thresholds (1e-8 for ours, 3e-8 for the baseline) were chosen on the laptop (Apple M5, bf16). Very small probabilities can shift on another GPU. `agreement.json` shows how often that happens, and `replay_summary.md` shows what it does to accuracy.
- RAG is not run. A miss, or a spot-checked query, also pays the company's RAG time on top of the overhead measured here. The time saved in the replay assumes 3 seconds per RAG call until we have the company's number.
- In the live stage, the min prompt makes two forward passes: the question prompt in both orders as one batch of 2, then the answer prompt. Nothing is reused across queries.
- The code is in `scripts/cold_cache.py` (it was `h200/part3.py`). Accuracy can be recomputed later without a GPU, from the judge cache in the results: `python -m scripts.cold_cache --stages replay --out <the folder> --device cpu`. Other setups, top-k and spot checks: see `python -m scripts.cold_cache --help`.
