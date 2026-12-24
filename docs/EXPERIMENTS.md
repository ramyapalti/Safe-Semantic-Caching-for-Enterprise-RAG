# Experiment map

How the project structure (data pipeline → two baselines → improvements → trade-offs) maps to configs, scripts and results. Commands for each row: [COMMANDS.md](../COMMANDS.md). Status: **done** means results are committed and rebuild on a CPU with `CPU_ONLY=1 bash jobs/run_all.sh`.

## Data pipeline

| Step | Scripts | Output | Status |
|---|---|---|---|
| Documents, ACLs | `ingest`, `make_acl`, `list_docs` | `data/processed/{docs,acl}.jsonl` | done |
| Questions, look-alike families | `check_questions`, `generate_families`, `append_questions`, `patch_benchmark` | `data/processed/miss_answers_149.jsonl` | done |
| Query streams | `make_bench` | `data/processed/bench149_seed{0..4}.jsonl` | done |
| Extra paraphrases | `generate_paraphrases` | `configs/local_149_aug.yaml` streams | script only |

## Measure and profile (both protocols)

| What | Script | Results | Status |
|---|---|---|---|
| Hit-path stages, traces, roofline | `profile_hit_path` | `results/h200_149/profile/` | done (H200) |
| Lookup vs cache size, encoder throughput | `bench_scaling` | `results/h200_149/scaling/` | done (H200) |
| Embeddings for CPU replays | `precompute_embeddings` | `results/h200_149/embeddings/` (vectors not in the public repository) | done (H200) |

## Baseline 1: warm cache

Cache = 149 canonical questions; queries = 311 paraphrases; held out over 5 look-alike-family folds; caps 1/2/5% wrong.

| # | Experiment | Config | Main script | Results | Status |
|---|---|---|---|---|---|
| W0 | **Baseline: cosine, top-3** | `w0_baseline_cosine_top3.yaml` | `eval_scorers_canon` | `results/h200_149/warm/w0_*` | done |
| W1 | Scorer families (14), top-2 selected | `w1_scorer_families.yaml` | `eval_scorers_canon --select-top 2` | `warm/w1_*` | done |
| W2 | Top families + LLM judge, top-5 and top-3 | `w2_families_judge.yaml` | `canon_heldout`, `plot_families_judge` | `warm/w2_*` | done (from H200 judge scores) |
| W3 | Prompt variants, judge sizes, phrasings stored | `w3_prompt_variants.yaml` | `h200_experiments` | `results/h200_pipeline_suite/` | needs a GPU, not run |
| W4 | Judge quantization (HF fp16/int8/nf4, vLLM fp16/fp8, AWQ/GPTQ) | `w4_judge_quantization.yaml` | `eval_judge_canon` (GPU), `canon_heldout`, `plot_canon_*` | `results/h200_149/judge_canon/` | done (H200, L4) |
| W5 | Blend vs band vs P(Yes) floor | `w5_blend_band.yaml` | `eval_canon_variants`, `eval_canon_floor`, `fit_gate3_config` | `warm/w5_*`, `judge_canon/` | done |
| W6 | Checks ablation (slots, look-alike checks, scorer) × judge | `w6_checks_ablation.yaml` | `warm_ablation` | `warm/w6_*` | no-judge part done; judge part needs a GPU |
| W7 | Trade-offs: latency, TTFT, memory vs correct | (report) | `make_report` section 13 | `report/tables/baseline_vs_optimized.csv` | done |

Headline (Qwen3-4B judge, 2% budget, top-3): cosine 29.3% → cosine+slots 49.8% → cosine+slots + judge 75.6% correct.

## Baseline 2: cold cache

The cache starts empty. bench = 460-query streams; zipf = 5,000 queries with popularity shifts and a size limit.

| # | Experiment | Config | Main script | Results | Status |
|---|---|---|---|---|---|
| C0 | **Baseline: cosine, top-3**, threshold sweep | `c0_baseline_cosine_top3.yaml` | `run_baselines`, `make_plots` | `results/h200_149/cold/c0_*` | done (H200 embeddings) |
| C1 | Families with and without the judge, top-5 and top-3 | `c1_families_judge.yaml` | `cold_cache --stages replay`, `plot_cold` | `cold/c1_*` | done (H200 judge scores) |
| C2 | Cache hold % (10/25/50%), eviction policies, spot checks | `c2_capacity_spotchecks.yaml` | `cache_capacity`, `cold_cache`, `plot_cold --policies` | `cold/c2_*` | done |
| C3 | Judge precision: latency, TTFT, live per-query time, memory | `c3_judge_precision_latency.yaml` | `cold_cache --stages check,prefill,timing,replay,live` | `results/h200_part3/*` (HF bf16, vLLM fp16), plots in `cold/c3_*` | done (H200); other precisions need a GPU |

Headline (bench, top-3): cosine ≥ 0.87 18.4% correct / 13.3% wrong → cosine+slots + Qwen3-4B judge 55.2% / 3.5%.

The cold simulator supports cosine, slot rules, the learned scorer and the automatic look-alike check (`NAMED` in `scripts/cold_cache.py`), not all 14 warm-cache families. Blend/band policies and judge quantization inside the cold cache are not run (stretch items).

## Checks that tie the CPU replays to the GPU runs

- C0 top-3 equals the H200 top-5 baseline (`results/h200_149/cuda_fp32_torch`) hit for hit on all 50 shared (mode, threshold, seed) rows.
- C2's replay equals `results/h200_part3/2026-12-15_233245_hf-bf16/replay_summary.md` (bench and zipf).
- W1's 14 families equal the H200 `scorers_canon/summary.json`; W2 at top-5 equals the H200 `heldout.csv` (max difference 0).
- W5's fitted constants equal the L4 ones (blend a = 0.25, t ≈ 0.597; band 0.519–0.877, τ 0.05, K 3).
- A fresh clone rebuilds every summary table identically (`CPU_ONLY=1 bash jobs/run_all.sh`).
