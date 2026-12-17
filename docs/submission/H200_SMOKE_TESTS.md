# H200 smoke tests: does every script run on a CUDA GPU?

Private checklist (this folder is gitignored). The aim is only to confirm that each GPU script **starts, runs and
writes its output** on the H200. Runs use small models and small inputs, so the numbers will NOT match the
committed results. Do not commit anything these runs write.

**Total time: about 2 to 2.5 hours**, of which about 30 minutes is unattended (step 2). On a busy shared H200,
add 30 to 50%.

| # | What | Covers | Time |
|---|---|---|---|
| 0 | Separate clone and environment | – | 10 min |
| 1 | Unit tests and environment check | `tests/`, `check_env` | 3 min |
| 2 | `QUICK=1 bash jobs/run_all.sh` | 30+ scripts: baseline, profile, scorer, canon (HF + vLLM fp8), bands, diagnostic, judge, scaling, cachebench, report, dashboard | 20–30 min |
| 3 | W3 prompt variants (`h200_experiments`) | never run on any GPU so far | 10–15 min |
| 4 | W6 checks × judge (`warm_ablation --judges`) | already passed on the Mac GPU | 2–3 min |
| 5 | C3 cold cache: HF bf16, int8, nf4 | int8/nf4 cannot run on a Mac | 15–20 min |
| 6 | C3 cold cache: vLLM fp8 | vLLM cannot run on a Mac | 8–10 min |
| 7 | Pre-quantized AWQ / GPTQ judges | left out of the quick run | 10 min |
| 8 | Scripts outside `run_all.sh`: end-to-end, generation, frames, pipeline-branch scripts | | 30–40 min |

Already checked on the Mac GPU (MPS) with Qwen3-0.6B, so steps 4 and 5 (HF bf16) only confirm them on CUDA:
- W6 `warm_ablation --judges` ran to completion.
- C3 `cold_cache` passed every stage: setup check, prefill, timing, replay and live.

Every config and CPU path was also replayed on the laptop with `--cpu-only`, and the numbers matched.

---

## 0. Separate clone (keeps `~/safecache` and its results untouched), 10 min

Reuse the environments and models already on the server through symlinks:

```bash
cd ~ && git clone -b gpu-pipeline https://github.com/Sentarian/Safe-Semantic-Caching-for-RAG safecache-smoke
cd ~/safecache-smoke
for d in .venv .venv-vllm models .hf; do ln -s ~/safecache/$d $d; done   # skip any that do not exist
export PYTHONPATH=$PWD/src:$PWD HF_HOME=$PWD/.hf
source .venv/bin/activate
S=~/smoke && mkdir -p $S
nvidia-smi    # check that the card is mostly free before starting
```

If `~/safecache` has no environments, run `bash jobs/setup_server.sh` instead. It takes 30–60 minutes and
downloads about 60 GB of models; `SKIP_DOWNLOADS=1` skips the judge models, which then download on first use.

A small helper that records pass/fail per check:

```bash
ok() { name=$1; shift; t0=$(date +%s); "$@" > $S/$name.log 2>&1; rc=$?; \
       echo "$name rc=$rc $(( $(date +%s)-t0 ))s" | tee -a $S/summary.txt; }
```

## 1. Tests and environment, 3 min

```bash
ok pytest    python -m pytest -q tests
ok check_env python -m scripts.check_env
```
Pass: 35 tests pass, and `check_env` lists the GPU.

## 2. The quick run of everything in `jobs/run_all.sh`, 20–30 min

```bash
QUICK=1 bash jobs/run_all.sh > $S/run_all_quick.out 2>&1
awk -F, 'NR>1 && $5!=0' logs/h200_149_quick/steps.csv     # prints only failed steps; empty = all passed
```

This runs one seed with small judges (Qwen3-0.6B, Qwen2.5-1.5B), HF fp16 plus vLLM fp8 and nf4 in the profiler.
It writes to `results/h200_149_quick/` and `logs/h200_149_quick/`, never to the committed `results/h200_149/`.

Scripts it calls:
- **baseline:** `run_baselines`, `precompute_embeddings`, `analyze_hard_negatives`, `make_plots`
- **scaling:** `bench_scaling`
- **profile:** `profile_hit_path`
- **canon:** `run_canon_sweep.sh`, `eval_judge_canon`, `plot_judge_canon`, `canon_heldout`, `plot_canon_top`,
  `table_canon_best_config`, `eval_canon_variants`, `eval_canon_floor`
- **bands:** `run_band_sweep.sh`, `eval_judge_bands`, `plot_bands`
- **diagnostic:** `run_diagnostic_sweep.sh`, `diagnostic`, `summarize_diagnostic`
- **scorer:** `eval_scorers`, `calibrate_ltt`, `train_scorer`, `run_learned_holdout`, `run_bench`, `eval_scorers_canon`,
  `plot_scorers`, `eval_scorer_compare`
- **judge:** `judge_parity_spike` (HF vs vLLM), `eval_judge`, `eval_judge_quant`, `eval_judge_heldout`, `plot_judge`
- **cachebench:** `bench_regimes`, `cache_metrics`
- then `make_report` and `export_dashboard`

`vllm_fits` skips the vLLM steps if the shared card has no room; the log then says so. Not a failure, but rerun
later if you want vLLM covered here.

## 3. W3: judge prompt variants, judge sizes, phrasings stored (`h200_experiments`), 10–15 min

Never run on a GPU in this repo, so this is the most important check. Small version:

```bash
ok w3 python -u -m scripts.h200_experiments --config configs/h200_shared_149.yaml --judge Qwen/Qwen3-0.6B \
      --sizes Qwen/Qwen3-0.6B,Qwen/Qwen3-1.7B --parts checks,sizes,phrasings --seeds 0 \
      --bench-n 20 --lookup-max 100000 --cache-dir $S/w3_judge_cache
ls results/h200_pipeline_suite/figures results/h200_pipeline_suite/summary.json
```
Pass: rc=0, `summary.json` and figures are written.

The full version is
`python -m scripts.run_experiment configs/experiments/w3_prompt_variants.yaml`
(Qwen3-4B, sizes 1.7B/4B/8B), about 1 hour.

## 4. W6: checks × judge (`warm_ablation`), 2–3 min

```bash
ok w6 python -m scripts.warm_ablation --config configs/h200_shared_149.yaml --device cuda --dtype bf16 \
      --judges Qwen/Qwen3-0.6B --out $S/w6
```
Pass: rc=0, and a table per check (fam_auto, slots+fam_oracle, slots+fam_auto) ending with `wrote .../<timestamp>/`.

## 5. C3: cold cache on the GPU with HF, three precisions, 15–20 min

Small: 1 seed, 1,500 Zipf queries, so the Zipf accuracy (counted after the first 1,000 queries) is not NaN.

```bash
for q in none int8 nf4; do
  ok c3_hf_$q python -u -m scripts.cold_cache --config h200/config.yaml \
      --stages check,prefill,timing,replay,live --device cuda --model Qwen/Qwen3-0.6B --backend hf --dtype bf16 \
      --quant $q --timing-samples 50 --seeds 0 --zipf-queries 1500 --live-zipf-queries 300 --live-spots none \
      --out $S/c3_hf_$q
done
ok c3_plot python -m scripts.plot_cold --runs $S/c3_hf_none $S/c3_hf_nf4 --out $S/c3_plots
```
Pass: each run writes `env.json`, `timing.json`, `replay_summary.md`, `live_runs.csv`. The plot step writes PNGs.

The `check` stage stops a run if less than about 11 GB of the GPU is free. That is on purpose: wait and rerun.

## 6. C3 with vLLM fp8, 8–10 min (the vLLM environment)

```bash
deactivate; source .venv-vllm/bin/activate
ok c3_vllm_fp8 python -u -m scripts.cold_cache --config h200/config.yaml \
    --stages check,prefill,timing,replay,live --device cuda --model Qwen/Qwen3-0.6B --backend vllm --dtype fp16 \
    --quant fp8 --gpu-memory-utilization 0.11 --timing-samples 50 --seeds 0 --zipf-queries 1500 \
    --live-zipf-queries 300 --live-spots none --out $S/c3_vllm_fp8
```
Pass: same files as step 5. vLLM takes 1–2 minutes to start.

## 7. Pre-quantized AWQ / GPTQ judges, 10 min (still in `.venv-vllm`)

The quick run leaves these out.

```bash
ok awq  python -m scripts.eval_judge_canon --config configs/h200_shared_149.yaml --device cuda:0 \
        --model Qwen/Qwen3-4B-AWQ --backend vllm --dtype fp16 --quant awq --gpu-mem-util 0.11 \
        --scorers cosine --top-k 3 --out $S/canon_awq
ok gptq python -m scripts.eval_judge_canon --config configs/h200_shared_149.yaml --device cuda:0 \
        --model Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 --backend vllm --dtype fp16 --quant gptq --gpu-mem-util 0.11 \
        --scorers cosine --top-k 3 --out $S/canon_gptq
deactivate; source .venv/bin/activate
```
Pass: a `*_canon.json` in each out folder.

## 8. Scripts that `run_all.sh` does not call, 30–40 min

Each is a small run. Outputs land in the clone (`results/...`, `data/generated/`), never in `~/safecache`.

**Cold-cache simulator.** It scores missing judge pairs with Qwen3-4B one at a time, about 3 minutes.

```bash
ok end_to_end python -m scripts.end_to_end --config configs/h200_shared_149.yaml --device cuda \
     --setups scorer+family_auto starship204 --seeds 0 --queries 500
```

**Data generation**, with the small model. It writes to `data/generated/`, which is gitignored.

```bash
ok gen_paraphrases python -m scripts.generate_paraphrases --config configs/h200_shared_149.yaml \
     --model Qwen/Qwen3-0.6B --device cuda --n 2
ok gen_families python -m scripts.generate_families --config configs/h200_shared_149.yaml \
     --model Qwen/Qwen3-0.6B --device cuda --passages 3 --out $S/families.jsonl
```

**Frame extraction.**

```bash
ok frames      python -m scripts.eval_frames      --model Qwen/Qwen3-0.6B --device cuda
ok pair_frames python -m scripts.eval_pair_frames --model Qwen/Qwen3-0.6B --device cuda --pairs 20
```

**Pipeline-branch scripts.** These read `configs/default.yaml` and the 53-question legacy data.

```bash
ok experiments python -u -m scripts.experiments --judge Qwen/Qwen3-0.6B --parts validate,warm --seeds 0
ok verifiers   python -m scripts.eval_verifiers --device cuda
ok eval_final  python -m scripts.eval_final --judge Qwen/Qwen3-0.6B --folds 2
ok probes      python -m scripts.eval_probes --verifiers none,slots,slots+ans
ok adapter     python -m scripts.train_adapter --epochs 2 --folds 2
ok adapter_sum python -m scripts.summarize_adapter
```

**Diff types.** It needs `results/hard_negatives/` first.

```bash
ok hardneg   python -m scripts.analyze_hard_negatives --config configs/h200_shared_149.yaml \
               --out results/hard_negatives
ok difftypes python -m scripts.analyze_diff_types --batch latest
```

`plot_stream_verifiers` only plots the stream runs of the old pipeline stage (`bash jobs/run_all.sh pipeline`,
which needs the separate `~/safecache-pipeline` copy). Leave it out unless that copy exists.

## Reading the result

```bash
cat $S/summary.txt                      # one line per check: name, rc, seconds
grep -v "rc=0" $S/summary.txt           # only the failures
tail -30 $S/<name>.log                  # the error of one failure
```

Bring back `$S/summary.txt` plus the log of any failure, not the results. When done, remove the clone:
`rm -rf ~/safecache-smoke ~/smoke`. The `rm` follows no symlinks, so the shared environments stay.

## Cannot be checked anywhere but a CUDA GPU
- vLLM fp16/fp8/AWQ/GPTQ (steps 2, 6, 7)
- bitsandbytes int8/nf4 (steps 2, 5)
- `torch.profiler` CUDA traces and the GPU memory peaks in `profile_hit_path` (step 2)
