# Commands

Every command that produces a reported number or figure, in the order of the performance workflow. Run them from the repository root with the environment from the README (`source .venv/bin/activate`). Each section names its inputs, outputs and plots.

Most experiments are YAML files in `configs/experiments/`, run by one generic runner:

```bash
python -m scripts.run_experiment configs/experiments/<name>.yaml            # run one experiment
python -m scripts.run_experiment configs/experiments/*.yaml --cpu-only      # all of them; GPU steps are skipped
python -m scripts.run_experiment configs/experiments/w2_families_judge.yaml --dry-run     # print the commands only
python -m scripts.run_experiment configs/experiments/w1_scorer_families.yaml --set top_k=5 # change a variable
```

Each run writes `experiment_run.json` (commands, exit codes, times) into its output folder. The commands each config runs are listed below, so any single step can be run by hand.

## 0. Everything at once

| Command | What it does | Needs |
|---|---|---|
| `CPU_ONLY=1 bash jobs/run_all.sh` | every `configs/experiments/*.yaml` with `--cpu-only`, then the report and the static dashboard | CPU, ~7 min (+ one 2.3 GB model download) |
| `bash jobs/setup_server.sh` | GPU server: `.venv`, `.venv-vllm`, BGE-M3 | GPU server |
| `bash jobs/run_all.sh` | the full H200 run: preflight, baseline, profile, scorer, canon, bands, diagnostic, judge, scaling, cachebench, report, dashboard | H200, ~1.5 h |
| `QUICK=1 bash jobs/run_all.sh` | smoke test of the GPU paths (1 seed, small models) into `results/h200_149_quick` | GPU, ~30 min |
| `bash jobs/run_all.sh canon report` | only some stages, in the order given (`FORCE=1` re-runs a finished stage) | GPU |
| `bash h200/run_all.sh` | cold cache on the GPU (prefill judge scores, timings, replay, live replay) | GPU, ~1 h |

## 1. Data pipeline

Inputs: raw documents in `data/raw` (not committed). Outputs in `data/processed/` (committed).

```bash
python -m scripts.ingest                 # data/raw -> docs.jsonl
python -m scripts.list_docs              # list documents to write questions from
python -m scripts.make_acl               # acl.jsonl: 3 test users, pricing / market scopes
python -m scripts.check_questions        # every question's sources exist and are readable
python -m scripts.generate_families --config configs/local_149.yaml --check   # generate look-alike families with an LLM (GPU); --check drops ones the model calls wrong
python -m scripts.make_bench --src data/processed/miss_answers_149.jsonl --seed 0 --out data/processed/bench149_seed0.jsonl   # 460-query stream (run_baselines rebuilds seeds 0-4)
python -m scripts.generate_paraphrases --config configs/local_149.yaml   # optional: extra paraphrases with a local LLM (configs/local_149_aug.yaml)
```

How the question set grew (provenance only): `scripts/append_questions.py`, `scripts/patch_benchmark.py`.

## 2. Measure and profile (both baselines)

| Command | Output | Plots |
|---|---|---|
| `python -m scripts.check_env` | environment and GPU check | |
| `python -m scripts.profile_hit_path --config <cfg> --device cuda:0 --judge-model Qwen/Qwen2.5-1.5B-Instruct` | `results/<run>/profile/`: stage timings, `torch.profiler` traces, roofline points | report section 12 |
| `python -m scripts.precompute_embeddings --config <cfg> --dtypes fp32 tf32 bf16 fp16` | `results/<run>/embeddings/*.npz` (reused by every CPU replay) | |
| `python -m scripts.bench_scaling --config <cfg> --sizes 10000 100000 1000000` | lookup latency against cache size, encoder throughput | report section 4 |

Open a trace in https://ui.perfetto.dev.

## 3. Baseline 1 and improvements: warm cache

The cache holds the 149 canonical questions; the 311 paraphrases are the queries. Every result is held out over 5 look-alike-family folds, at 1/2/5% wrong hits.

### W0. Baseline 1: cosine, top-3 (`w0_baseline_cosine_top3.yaml`, CPU)

```bash
python -m scripts.eval_scorers_canon --config configs/experiments/w0_baseline_cosine_top3.yaml --device cpu --scorers cosine --top-k 3 --ce none --out results/h200_149/warm/w0_baseline_cosine_top3
python -m scripts.plot_scorers --dir results/h200_149/warm/w0_baseline_cosine_top3
```
Output: `summary.json` (recall, in-sample and held-out correct/wrong per cap). Plots: `plots/scorers_{bars,frontier,cosine}.png`.

### W1. Scorer families (`w1_scorer_families.yaml`, CPU)

```bash
python -m scripts.eval_scorers_canon --config configs/experiments/w1_scorer_families.yaml --device cpu --scorers all --top-k 3 --select-top 2 --select-cap 0.02 --out results/h200_149/warm/w1_scorer_families
python -m scripts.plot_scorers --dir results/h200_149/warm/w1_scorer_families
```
`--scorers` takes names, `all`, `shortlist` or `@file.json`, mixed with commas; `--top-k` any k ≤ 5. `--select-top 2` writes `top_scorers.json` (the two best at the 2% cap), which W2 reads. Scorer names: `python -c "from scripts.scorer_registry import ALL; print(ALL)"`.

### W2. Best families + LLM judge, top-5 and top-3 (`w2_families_judge.yaml`, CPU from saved judge scores)

```bash
python -m scripts.canon_heldout --config configs/experiments/w2_families_judge.yaml --dir results/h200_149/judge_canon --scorers cosine,cosine+slots,@results/h200_149/warm/w1_scorer_families/top_scorers.json --top-k 5 --models Qwen3-0.6B Qwen3-1.7B Qwen2.5-3B-Instruct Qwen3-4B --tags vllm-none-fp16 --out results/h200_149/warm/w2_families_judge/top5
# same with --top-k 3 --out .../top3
python -m scripts.plot_families_judge --csv results/h200_149/warm/w2_families_judge/top5/heldout.csv results/h200_149/warm/w2_families_judge/top3/heldout.csv --model Qwen3-4B --tag vllm-none-fp16 --out results/h200_149/warm/w2_families_judge/families_judge_Qwen3-4B.png
```
Output: `heldout.csv` (model, precision, method = scorer / judge / blend / band / scorer+judge, cap, correct, wrong, judge calls, scorer, top_k).

New judge scores (GPU) come from `scripts.eval_judge_canon`:
```bash
python -m scripts.eval_judge_canon --config <cfg> --device cuda:0 --out results/h200_149/judge_canon --model Qwen/Qwen3-4B --backend hf --quant none --scorers shortlist --top-k 5
```

### W3. Prompt variants, judge sizes, phrasings stored per question (`w3_prompt_variants.yaml`, GPU)

```bash
python -m scripts.h200_experiments --config configs/experiments/w3_prompt_variants.yaml --judge Qwen/Qwen3-4B --parts checks,sizes,phrasings --cache-dir results/h200_pipeline_suite/judge_cache
```
Output: `results/h200_pipeline_suite/`; plots by `scripts/plot_clear.py`. Not run yet (no GPU time).

### W4. Judge quantization sweep (`w4_judge_quantization.yaml`; GPU sweep, CPU tables)

GPU sweep (all models × HF fp16/int8/nf4, vLLM fp16/fp8, AWQ/GPTQ): `bash jobs/run_all.sh canon` or `bash scripts/run_canon_sweep.sh`. Tables and plots from the saved scores:
```bash
python -m scripts.canon_heldout --config configs/experiments/w4_judge_quantization.yaml --dir results/h200_149/judge_canon
python -m scripts.plot_canon_curves  --dir results/h200_149/judge_canon      # held-out curves
python -m scripts.plot_canon_quant   --dir results/h200_149/judge_canon      # accuracy per precision
python -m scripts.plot_canon_latency --dir results/h200_149/judge_canon      # latency / TTFT per precision
python -m scripts.plot_canon_top     --dir results/h200_149/judge_canon --top 3 --models 2
python -m scripts.table_canon_best_config --config configs/experiments/w4_judge_quantization.yaml --dir results/h200_149/judge_canon
# the same five with --group quant for the AWQ / GPTQ checkpoints
```

### W5. Blend vs band vs P(Yes) floor (`w5_blend_band.yaml`, CPU)

```bash
python -m scripts.eval_canon_variants --config configs/experiments/w5_blend_band.yaml --dir results/h200_149/judge_canon --tags vllm-none-fp16 vllm-fp8-fp16
python -m scripts.eval_canon_floor    --config configs/experiments/w5_blend_band.yaml --dir results/h200_149/judge_canon --tags vllm-none-fp16 vllm-fp8-fp16
python -m scripts.plot_bands --dir results/h200_149/bands
python -m scripts.fit_gate3_config --config configs/experiments/w5_blend_band.yaml --dir results/h200_149/judge_canon --model Qwen3-4B --tag vllm-none-fp16 --cap 0.02 --out results/h200_149/warm/w5_blend_band/gate3_Qwen3-4B_vllm-none-fp16.json
```
Output: the fitted blend (a, threshold) and band (lo, hi, τ, K) constants with in-sample and held-out accuracy.

### W6. Checks ablation (`w6_checks_ablation.yaml`; no-judge part on CPU)

```bash
python -m scripts.warm_ablation --config configs/experiments/w6_checks_ablation.yaml --no-judge --out results/h200_149/warm/w6_checks_ablation
python -m scripts.warm_ablation --config configs/experiments/w6_checks_ablation.yaml --judges Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B --out results/h200_149/warm/w6_checks_ablation   # GPU
```
Output: `<stamp>/summary.{csv,md}`: slots / automatic or oracle look-alike check / learned scorer × judge, held out.

### W7. Trade-offs

`python jobs/make_report.py ...` (section 13) writes `baseline_vs_optimized.csv` and `tradeoff_latency_memory_vs_correct.png` from the canon sweep and the profile.

## 4. Baseline 2 and improvements: cold cache

The cache starts empty. bench = 460-query streams; zipf = 5,000 queries with popularity shifts and a size limit.

### C0. Baseline 2: cosine, top-3, threshold sweep (`c0_baseline_cosine_top3.yaml`, CPU with H200 embeddings)

```bash
python -m scripts.run_baselines --config configs/experiments/c0_baseline_cosine_top3.yaml --device cpu --store torch --seeds 0 1 2 3 4 --thresholds 0.7 0.75 0.8 0.85 0.87 0.9 0.92 0.95 0.98 --embeddings results/h200_149/embeddings/cuda_fp32.npz --workers 1
python -m scripts.make_plots --results results/h200_149/cold/c0_baseline_cosine_top3
```
The `.npz` file is not in this public repository, because it was computed from the confidential questions. `scripts.precompute_embeddings` writes it.

Output: per-run JSON (every query), `<stamp>_baseline_summary.csv`. Plots: `figures/1–8_*.png`.

### C1. Families with and without the judge, top-5 and top-3 (`c1_families_judge.yaml`, CPU replay)

```bash
python -m scripts.cold_cache --config configs/experiments/c1_families_judge.yaml --stages replay --device cpu --judge-cache results/h200_part3/2026-12-15_233245_hf-bf16/judge_cache/Qwen_Qwen3-4B_hf-none-bf16.json --setups cosine@0.87,cosine+slots@0.87,scorer+family_auto,scorer+slots+family_auto,baseline,judge4B@2%,ours --spots none --top-k 5 --out results/h200_149/cold/c1_families_judge/top5
# same with --top-k 3 --out .../top3
python -m scripts.plot_cold --runs results/h200_149/cold/c1_families_judge/top5 results/h200_149/cold/c1_families_judge/top3 --out results/h200_149/cold/c1_families_judge/plots
```
`--setups` takes any names from `NAMED` in `scripts/cold_cache.py`; `--extra-setups` adds to the default pair (`baseline`, `ours`). Output: `replay_runs.csv`, `replay_summary.md`, `agreement.json`. Plots: `cold_bench.png`, `cold_capacity.png`.

### C2. Cache hold %, eviction policies, spot checks (`c2_capacity_spotchecks.yaml`, CPU)

```bash
python -m scripts.cache_capacity --config configs/local_149.yaml --device cpu --fractions 0.1 0.25 0.5 --audit-rates 0.0 0.02 --out results/h200_149/cold/c2_capacity_spotchecks/policies
python -m scripts.cold_cache --config configs/experiments/c2_capacity_spotchecks.yaml --stages replay --device cpu --judge-cache results/h200_part3/2026-12-15_233245_hf-bf16/judge_cache/Qwen_Qwen3-4B_hf-none-bf16.json --setups baseline,ours --fractions 0.1 0.25 0.5 --out results/h200_149/cold/c2_capacity_spotchecks/judge_spotchecks
python -m scripts.plot_cold --runs results/h200_149/cold/c2_capacity_spotchecks/judge_spotchecks --policies results/h200_149/cold/c2_capacity_spotchecks/policies --out results/h200_149/cold/c2_capacity_spotchecks/plots
```
Spot checks (`--spots`): none, random 2%, sure but alone, judge unsure. Plots: `cold_spotchecks.png`, `cold_policies_*.png`, `cold_capacity.png`.

### C3. Judge precision, latency, TTFT, memory (`c3_judge_precision_latency.yaml`, GPU)

```bash
python -m scripts.cold_cache --config configs/experiments/c3_judge_precision_latency.yaml --stages check,prefill,timing,replay,live --device cuda --backend hf --dtype bf16 --quant none --out results/h200_149/cold/c3_judge_precision_latency/run_hf
python -m scripts.plot_cold --runs results/h200_149/cold/c3_judge_precision_latency/run_hf --out results/h200_149/cold/c3_judge_precision_latency/run_hf/plots
```
Other precisions: `--set quant=nf4`, `--set quant=int8`; vLLM: `BACKEND=vllm bash h200/run_all.sh`. On a CPU, the config plots the two committed H200 runs (`results/h200_part3/*`): `cold_latency.png` (p50/p95 per stage, live ms per query for hits and misses, peak GPU memory).

## 5. Report and dashboard

```bash
python jobs/make_report.py --res results/h200_149 --logs logs/h200_149 --h200-53 results/h200/cuda_fp32_torch
python jobs/export_dashboard.py --res results/h200_149 --logs logs/h200_149                              # static export
python jobs/export_dashboard.py --res results/h200_149 --logs logs/h200_149 --wandb <project> --entity <team>   # + W&B
```
Outputs: `results/h200_149/report/REPORT.md` (+ `tables/*.csv`, `figures/*.png`), `results/h200_149/dashboard/index.html`.

## 6. Tests

```bash
pytest -q          # 37 tests
```
