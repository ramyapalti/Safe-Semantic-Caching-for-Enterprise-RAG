# SafeCache on the H200: results report

Generated 2026-12-17 20:16 from `results/h200_149` and `logs/h200_149` by `jobs/make_report.py`. Tables are also saved as CSV in `tables/`.

## Summary: baselines and the best improvement
Warm: held-out correct and wrong hits as % of queries at a 2% wrong-hit budget (5 folds by look-alike family). Cold: % of all queries on the 460-query streams, mean over seeds. Details in sections A and B.

| protocol | role | setup | correct % | wrong % | judge calls / query |
|---|---|---|---|---|---|
| warm (canonical cache, 311 paraphrases) | baseline 1 | cosine, top-3 | 29.3 | 2.9 | 0.0 |
| warm (canonical cache, 311 paraphrases) | best improvement | cosine+slots + Qwen3-4B judge (blend), top-3 | 75.6 | 1.9 | 1.7 |
| cold (empty cache, 460-query streams) | baseline 2 | cosine @ 0.87, top-3 | 18.4 | 13.3 | 0.0 |
| cold (empty cache, 460-query streams) | best improvement | cosine+slots + Qwen3-4B judge, top-3 | 55.2 | 3.5 | 0.9 |

## 0. Headline: correct vs unsafe answers, every method on the same streams
Best correct-hit share with mean wrong share under each cap. Settings are picked on the same streams they are scored on, so this is optimistic; the held-out table below (section 8b) is the one to quote.

| method | wrong_cap | best_setting | correct | wrong |
|---|---|---|---|---|
| cosine (baseline) | 2% | t=0.98 | 0.002 | 0.000 |
| cosine (baseline) | 5% | t=0.95 | 0.047 | 0.027 |
| learned scorer | 2% | cap 2% | 0.000 | 0.000 |
| learned scorer | 5% | cap 5% | 0.144 | 0.031 |

![frontier](figures/frontier_all_methods.png)

Held-out version (the number to quote): setting picked on half the question families, scored on the other half, 200 random splits; `budget_violated` = share of splits whose test wrong share exceeded the budget.

| method | wrong_budget | test_correct | test_correct_lo | test_correct_hi | test_wrong | budget_violated | most_picked |
|---|---|---|---|---|---|---|---|
| cosine | 0.010 | 0.003 | 0.000 | 0.006 | 0.001 | 0.025 | cosine_t0.98 |
| cosine | 0.020 | 0.015 | 0.000 | 0.066 | 0.010 | 0.275 | cosine_t0.98 |
| cosine | 0.050 | 0.057 | 0.025 | 0.122 | 0.036 | 0.220 | cosine_t0.95 |
| learned | 0.010 | 0.006 | 0.000 | 0.152 | 0.002 | 0.040 | learned_c0.02 |
| learned | 0.020 | 0.029 | 0.000 | 0.176 | 0.009 | 0.190 | learned_c0.02 |
| learned | 0.050 | 0.139 | 0.000 | 0.255 | 0.032 | 0.075 | learned_c0.05 |

## A. Warm cache: Baseline 1 (cosine, top-3) and improvements
Cache = the 149 canonical questions; queries = 311 paraphrases. Held-out: the operating point is picked on 4 of 5 look-alike-family folds and scored on the 5th. Cells are % of queries.

### A0–A1. Baseline and scorer families (W0, W1; top-3, no judge)
`cosine` is Baseline 1. The two best at the 2% budget feed the judge (`top_scorers.json`).

| scorer | recall@3 % | correct@1% | wrong@1% | correct@2% | wrong@2% | correct@5% | wrong@5% |
|---|---|---|---|---|---|---|---|
| cosine+slots | 97.1 | 29.6 | 1.6 | 49.8 | 2.3 | 69.5 | 5.1 |
| learned LR+slots | 97.1 | 18.3 | 1.0 | 43.7 | 2.3 | 65.3 | 4.8 |
| learned +ColBERT+slots | 97.1 | 27.0 | 1.0 | 43.4 | 1.9 | 65.0 | 5.1 |
| learned dense-only feats | 97.1 | 32.5 | 1.3 | 37.3 | 1.6 | 64.0 | 5.1 |
| ColBERT+slots | 97.1 | 17.7 | 1.6 | 34.4 | 2.6 | 50.5 | 5.1 |
| cross-encoder+slots | 97.1 | 11.9 | 1.3 | 30.9 | 2.6 | 47.9 | 6.1 |
| cosine | 97.1 | 19.9 | 1.6 | 29.3 | 2.9 | 56.3 | 5.1 |
| centred cosine | 97.1 | 18.3 | 1.6 | 28.0 | 3.2 | 52.1 | 4.8 |
| cross-encoder | 97.1 | 11.3 | 1.6 | 19.9 | 1.6 | 39.5 | 6.1 |
| ColBERT | 97.1 | 14.1 | 1.0 | 19.0 | 2.9 | 39.9 | 4.8 |
| learned LR | 97.1 | 9.3 | 1.9 | 17.7 | 1.9 | 44.1 | 4.8 |
| learned +ColBERT | 97.1 | 11.3 | 1.9 | 17.0 | 2.3 | 43.1 | 4.5 |
| sparse (wJaccard) | 97.1 | 8.4 | 1.9 | 12.2 | 4.2 | 20.3 | 6.4 |
| learned no-slot-feat | 97.1 | 9.0 | 1.9 | 12.2 | 1.9 | 34.7 | 5.1 |

![scorer families](figures/w1_scorer_families_plots_scorers_frontier.png)

### A2. Scorer + judge (W2, Qwen3-4B vLLM fp16, top-5)
`scorer+judge` = blend or band, whichever wins on the training folds.

| scorer | method | correct@1% | correct@2% | correct@5% |
|---|---|---|---|---|
| cosine | judge | 29.3 | 61.1 | 61.1 |
| cosine | scorer | 19.9 | 29.6 | 56.6 |
| cosine | scorer+judge | 50.8 | 68.2 | 80.7 |
| cosine+slots | judge | 29.3 | 61.1 | 61.1 |
| cosine+slots | scorer | 29.6 | 49.8 | 69.8 |
| cosine+slots | scorer+judge | 63.0 | 75.6 | 83.3 |
| learned LR+slots | judge | 29.3 | 61.1 | 61.1 |
| learned LR+slots | scorer | 18.6 | 43.7 | 65.3 |
| learned LR+slots | scorer+judge | 63.0 | 66.2 | 82.0 |

### A2. Scorer + judge (W2, Qwen3-4B vLLM fp16, top-3)
`scorer+judge` = blend or band, whichever wins on the training folds.

| scorer | method | correct@1% | correct@2% | correct@5% |
|---|---|---|---|---|
| cosine | judge | 29.3 | 61.1 | 61.1 |
| cosine | scorer | 19.9 | 29.6 | 56.6 |
| cosine | scorer+judge | 50.8 | 68.2 | 80.7 |
| cosine+slots | judge | 29.3 | 61.1 | 61.1 |
| cosine+slots | scorer | 29.6 | 49.8 | 69.5 |
| cosine+slots | scorer+judge | 62.1 | 75.6 | 83.3 |
| learned LR+slots | judge | 29.3 | 61.1 | 61.1 |
| learned LR+slots | scorer | 18.3 | 44.1 | 65.3 |
| learned LR+slots | scorer+judge | 63.0 | 66.2 | 82.3 |

![families with and without the judge](figures/w2_families_judge_families_judge_Qwen3-4B.png)

### A3. Prompt variants and stored phrasings (W3)
Needs a GPU (`configs/experiments/w3_prompt_variants.yaml`); see section 7 when it has run.

### A4. Judge quantization (W4): sections 9 and 13 below (`results/h200_149/judge_canon`).

### A5. Blend vs band operating point (W5)
Judge Qwen/Qwen3-4B (vllm-none-fp16), cosine+slots (BGE-M3 dense cosine, candidate dropped when the slot rule fires), wrong-hit cap 2%.

| policy | a | threshold | floor | correct_pct | wrong_pct | judge_calls_per_query | heldout_correct_pct | lo | hi | tau | K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blend | 0.250 | 0.597 | 0.000 | 73.633 | 1.608 | 2.463 | 73.633 |  |  |  |  |
| band |  |  |  | 61.415 | 1.929 | 1.296 | 60.450 | 0.519 | 0.877 | 0.050 | 3.000 |

### A6. Checks ablation without a judge (W6, held-out)
`fam_oracle` uses the true look-alike families (an upper bound); `fam_auto` finds them automatically.

| filter | learned scorer | correct@1% | correct@2% | correct@5% |
|---|---|---|---|---|
| fam_auto | False | 2.4 | 3.5 | 11.5 |
| fam_auto | True | 8.7 | 22.8 | 37.0 |
| fam_oracle | False | 63.5 | 80.7 | 91.1 |
| fam_oracle | True | 77.4 | 83.3 | 90.9 |
| none | False | 1.3 | 2.4 | 7.4 |
| none | True | 5.2 | 17.2 | 26.7 |
| slots | False | 20.9 | 24.6 | 40.9 |
| slots | True | 20.4 | 30.6 | 53.5 |
| slots+fam_auto | False | 20.6 | 23.9 | 49.8 |
| slots+fam_auto | True | 25.9 | 38.7 | 59.8 |
| slots+fam_oracle | False | 63.7 | 80.7 | 90.6 |
| slots+fam_oracle | True | 77.0 | 83.9 | 91.5 |

## B. Cold cache: Baseline 2 (cosine, top-3) and improvements
The cache starts empty and fills as queries miss. bench = 460-query streams (every phrasing once); zipf = 5,000 queries with popularity shifts and a size limit, counted after the first 1,000.

### B0. Baseline 2: cosine threshold sweep, top-3 (C0, 5 seeds)

| threshold | correct % | wrong % |
|---|---|---|
| 0.70 | 34.5 | 37.9 |
| 0.75 | 33.5 | 30.3 |
| 0.80 | 28.9 | 24.7 |
| 0.85 | 21.0 | 17.0 |
| 0.87 | 18.1 | 13.8 |
| 0.90 | 12.2 | 10.2 |
| 0.92 | 9.6 | 6.3 |
| 0.95 | 4.7 | 2.7 |
| 0.98 | 0.2 | 0.0 |

![cosine sweep](figures/figures_2_precision_vs_coverage.png)

### B1–B2. Families with and without the judge (C1, bench, top-5, 3 seeds)
No judge: `cosine@0.87`, `cosine+slots@0.87`, learned `scorer` with the automatic look-alike check (`family_auto`). With the Qwen3-4B judge (min of both prompts): `baseline` = cosine + judge, `judge4B@2%` = the same with a stricter P(Yes) threshold, `ours` = cosine + slots + judge.

| setup | correct % | wrong % | judge calls / query | saved s / query |
|---|---|---|---|---|
| cosine@0.87 | 18.41 | 13.33 | 0.00 | 0.55 |
| cosine+slots@0.87 | 22.39 | 3.62 | 0.00 | 0.67 |
| scorer+family_auto | 19.93 | 3.69 | 0.00 | 0.60 |
| scorer+slots+family_auto | 30.43 | 4.42 | 0.00 | 0.91 |
| baseline | 51.96 | 5.65 | 1.11 | 1.50 |
| judge4B@2% | 43.70 | 2.61 | 1.41 | 1.24 |
| ours | 55.51 | 3.69 | 0.99 | 1.62 |

### B1–B2. Families with and without the judge (C1, bench, top-3, 3 seeds)
No judge: `cosine@0.87`, `cosine+slots@0.87`, learned `scorer` with the automatic look-alike check (`family_auto`). With the Qwen3-4B judge (min of both prompts): `baseline` = cosine + judge, `judge4B@2%` = the same with a stricter P(Yes) threshold, `ours` = cosine + slots + judge.

| setup | correct % | wrong % | judge calls / query | saved s / query |
|---|---|---|---|---|
| cosine@0.87 | 18.41 | 13.33 | 0.00 | 0.55 |
| cosine+slots@0.87 | 22.39 | 3.62 | 0.00 | 0.67 |
| scorer+family_auto | 19.85 | 3.77 | 0.00 | 0.60 |
| scorer+slots+family_auto | 30.51 | 4.20 | 0.00 | 0.92 |
| baseline | 51.74 | 5.58 | 1.04 | 1.50 |
| judge4B@2% | 43.48 | 2.68 | 1.26 | 1.24 |
| ours | 55.22 | 3.55 | 0.91 | 1.61 |

![cold bench](figures/c1_families_judge_plots_cold_bench.png)

![cache hold](figures/c1_families_judge_plots_cold_capacity.png)

### B5–B6. Cache hold %, eviction and spot checks (C2)

| setup | spot | correct % | wrong % | spot-checked % | saved s / query |
|---|---|---|---|---|---|
| baseline | none | 51.96 | 5.65 | 0.00 | 1.50 |
| baseline | random 2% | 50.80 | 5.51 | 1.38 | 1.47 |
| baseline | sure but alone | 30.51 | 5.22 | 22.03 | 0.84 |
| baseline | judge unsure | 40.72 | 2.32 | 15.50 | 1.17 |
| ours | none | 55.51 | 3.69 | 0.00 | 1.62 |
| ours | random 2% | 54.42 | 3.55 | 1.38 | 1.58 |
| ours | sure but alone | 32.39 | 3.48 | 23.33 | 0.90 |
| ours | judge unsure | 42.83 | 1.16 | 15.72 | 1.24 |

![cold_spotchecks](figures/c2_capacity_spotchecks_plots_cold_spotchecks.png)

![cold_policies_scorer_slots_family_auto](figures/c2_capacity_spotchecks_plots_cold_policies_scorer_slots_family_auto.png)

### B7. Latency, TTFT and memory on the H200 (C3)
Batch-1 judge time per candidate is the time to the first (and only) token the judge needs.

![cold latency](figures/c3_judge_precision_latency_plots_cold_latency.png)

## 1. Run status and environment
| stage | status | minutes | gpu_used_before_mb | gpu_util_before_pct | start |
|---|---|---|---|---|---|
| preflight | FAIL | 0.1 | 0 | 0 | 2026-12-14T02:20:58+00:00 |
| baseline | OK | 3.1 | 0 | 0 | 2026-12-14T02:21:05+00:00 |
| profile | OK | 1.0 | 0 | 0 | 2026-12-14T02:24:10+00:00 |
| scorer | OK | 15.8 | 0 | 0 | 2026-12-14T02:25:08+00:00 |
| canon | OK | 26.3 | 0 | 0 | 2026-12-14T02:40:59+00:00 |
| bands | OK | 7.5 | 0 | 0 | 2026-12-14T03:07:18+00:00 |
| diagnostic | OK | 4.6 | 0 | 0 | 2026-12-14T03:14:51+00:00 |
| judge | OK | 25.3 | 0 | 0 | 2026-12-14T03:19:27+00:00 |
| scaling | OK | 2.0 | 0 | 0 | 2026-12-14T03:44:43+00:00 |
| cachebench | OK | 0.8 | 0 | 0 | 2026-12-14T03:46:42+00:00 |
| report | OK | 0.0 | 0 | 0 | 2026-12-14T03:47:30+00:00 |
| dashboard | OK | 0.0 | 0 | 0 | 2026-12-14T03:47:31+00:00 |

**1 failed step(s)** (see `logs/h200_149/<stage>.log`):

| stage | step | rc | seconds |
|---|---|---|---|
| preflight | tests | 1 | 0 |

- Python 3.12.16 on Linux-5.15.0-185-generic-x86_64-with-glibc2.35
- GPU: {"name": "NVIDIA H200", "count": 1, "memory_gb": 150.1, "free_gb": 149.6, "compute_capability": "9.0", "torch": "2.12.1+cu130", "torch_cuda": "13.0", "driver": "580.173.02"}

| name | status | detail |
|---|---|---|
| python | PASS | 3.12.16 |
| packages | PASS | numpy 2.5.5, yaml 6.0.4, torch 2.12.1+cu130, faiss 1.16.0, sentence_transformers 6.3.0, pandas 3.1.1, matplotlib 3.11.2 |
| GPU | PASS | 1x NVIDIA H200, 150.1 GB, driver 580.173.02, torch 2.12.1+cu130 built for CUDA 13.0 |
| GPU free memory | PASS | 149.6 of 150.1 GB free (BGE-M3 needs ~3-4 GB; bench_scaling skips sizes that don't fit) |
| other GPU processes | PASS | none: the GPU is yours, timings are clean |
| matmul speed | PASS | fp32 51.4 TFLOP/s, bf16 797.3 TFLOP/s (H200 alone: roughly 50+ fp32 and 600+ bf16; much lower = shared or throttled) |
| data acl | PASS | data/processed/acl.jsonl, 93 rows |
| data miss_answers | PASS | data/processed/miss_answers_149.jsonl, 149 rows |
| model | PASS | models/bge-m3 |
| embed | PASS | bge-m3 on cuda:0 (fp32): 10.6 ms per call of 2 questions |
| store faiss_cpu | PASS | top hit (7, 1.0) |
| store torch | PASS | top hit (7, 1.0000001192092896) |


## 2. GPU use over the run
Memory includes other users' processes on the shared card; `peak_above_baseline` subtracts what was in use when the stage started, which is this run's own footprint if the other job stayed constant.

![GPU timeline](figures/gpu_timeline.png)

| stage | minutes | baseline_gb | peak_gb | peak_above_baseline_gb | mean_util_pct | mean_power_w |
|---|---|---|---|---|---|---|
| preflight | 0.12 | 0.00 | 2.83 | 2.83 | 4.29 | 100.57 |
| baseline | 3.08 | 0.00 | 3.32 | 3.32 | 32.19 | 172.79 |
| profile | 0.97 | 0.00 | 9.56 | 9.56 | 12.95 | 159.84 |
| scorer | 15.85 | 0.00 | 4.95 | 4.95 | 14.23 | 144.63 |
| canon | 26.32 | 0.00 | 18.76 | 18.76 | 13.02 | 173.68 |
| bands | 7.55 | 0.00 | 16.93 | 16.93 | 19.10 | 203.54 |
| diagnostic | 4.60 | 0.00 | 19.18 | 19.18 | 30.56 | 280.30 |
| judge | 25.27 | 0.00 | 18.31 | 18.31 | 11.52 | 171.05 |
| scaling | 1.97 | 0.00 | 5.86 | 5.86 | 15.31 | 175.01 |
| cachebench | 0.80 | 0.00 | 5.05 | 5.05 | 10.85 | 131.25 |
| report | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 81.79 |

## 3. Baseline: plain cosine threshold (149 questions, 460-query streams)
Source: `../cuda_fp32_torch/2026-12-14_022342_baseline_summary.csv` (5 seeds).

| mode | threshold | seeds | queries | hit_rate | correct | correct_sd | wrong | wrong_max | precision | reachable | saved_at_5s_s | hit_p50_ms | lookup_mean_ms | cache_errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 0.700 | 5 | 460.000 | 0.724 | 0.345 | 0.007 | 0.379 | 0.387 | 0.477 | 0.676 | 3.611 | 7.897 | 0.222 | 0.000 |
| cosine | 0.750 | 5 | 460.000 | 0.638 | 0.335 | 0.015 | 0.303 | 0.317 | 0.525 | 0.676 | 3.183 | 7.868 | 0.200 | 0.000 |
| cosine | 0.800 | 5 | 460.000 | 0.536 | 0.289 | 0.014 | 0.247 | 0.272 | 0.539 | 0.676 | 2.672 | 7.850 | 0.197 | 0.000 |
| cosine | 0.850 | 5 | 460.000 | 0.381 | 0.210 | 0.007 | 0.170 | 0.180 | 0.553 | 0.676 | 1.896 | 7.844 | 0.194 | 0.000 |
| cosine | 0.900 | 5 | 460.000 | 0.224 | 0.122 | 0.008 | 0.102 | 0.113 | 0.544 | 0.676 | 1.112 | 7.856 | 0.187 | 0.000 |
| cosine | 0.920 | 5 | 460.000 | 0.159 | 0.096 | 0.004 | 0.063 | 0.067 | 0.603 | 0.676 | 0.785 | 7.887 | 0.187 | 0.000 |
| cosine | 0.950 | 5 | 460.000 | 0.073 | 0.047 | 0.003 | 0.027 | 0.030 | 0.637 | 0.676 | 0.357 | 7.886 | 0.181 | 0.000 |
| cosine | 0.980 | 5 | 460.000 | 0.002 | 0.002 | 0.000 | 0.000 | 0.000 | 1.000 | 0.676 | 0.003 | 7.969 | 0.181 | 0.000 |
| exact |  | 5 | 460.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.676 | -0.000 |  | 0.001 | 0.000 |
| none |  | 5 | 460.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.676 | -0.000 |  | 0.000 | 0.000 |

For reference, the earlier 53-question H200 baseline (212-query streams):

| mode | threshold | correct | wrong | precision | reachable |
|---|---|---|---|---|---|
| cosine | 0.700 | 0.406 | 0.384 | 0.514 | 0.750 |
| cosine | 0.750 | 0.404 | 0.319 | 0.559 | 0.750 |
| cosine | 0.800 | 0.357 | 0.282 | 0.559 | 0.750 |
| cosine | 0.850 | 0.251 | 0.241 | 0.511 | 0.750 |
| cosine | 0.900 | 0.142 | 0.152 | 0.483 | 0.750 |
| cosine | 0.920 | 0.116 | 0.105 | 0.526 | 0.750 |
| cosine | 0.950 | 0.065 | 0.056 | 0.539 | 0.750 |
| cosine | 0.980 | 0.000 | 0.000 |  | 0.750 |
| exact |  | 0.000 | 0.000 |  | 0.750 |
| none |  | 0.000 | 0.000 |  | 0.750 |

Per-stage latency at t = 0.85 (mean over seeds of each seed's percentile; misses add a simulated 3 s):

| stage | p50_ms | p95_ms | max_ms | n |
|---|---|---|---|---|
| hit_total | 7.844 | 9.063 | 15.903 | 175.200 |
| miss_total | 3007.823 | 3008.926 | 3016.603 | 284.800 |
| miss_overhead | 7.823 | 8.926 | 16.603 | 284.800 |
| embed | 7.642 | 8.763 | 16.927 | 460.000 |
| lookup | 0.186 | 0.226 | 0.558 | 460.000 |
| recheck | 0.005 | 0.006 | 0.013 | 175.200 |
| write | 0.136 | 0.158 | 0.303 | 284.800 |

- figure: [1_threshold_sweep.png](../cuda_fp32_torch/figures/1_threshold_sweep.png)
- figure: [2_precision_vs_coverage.png](../cuda_fp32_torch/figures/2_precision_vs_coverage.png)
- figure: [3_query_outcomes.png](../cuda_fp32_torch/figures/3_query_outcomes.png)
- figure: [4_time_saved.png](../cuda_fp32_torch/figures/4_time_saved.png)
- figure: [5_latency_breakdown.png](../cuda_fp32_torch/figures/5_latency_breakdown.png)
- figure: [6_similarity_distributions.png](../cuda_fp32_torch/figures/6_similarity_distributions.png)
- figure: [7a_heatmap_worst_pair.png](../cuda_fp32_torch/figures/7a_heatmap_worst_pair.png)
- figure: [7b_heatmap_quarter_vs_ytd.png](../cuda_fp32_torch/figures/7b_heatmap_quarter_vs_ytd.png)
- figure: [8_hit_score_distribution.png](../cuda_fp32_torch/figures/8_hit_score_distribution.png)
- figure: [9_warm_cache_static.png](../cuda_fp32_torch/figures/9_warm_cache_static.png)
- embedder precision parity: [parity_report.json](../embeddings/parity_report.json)

## 4. Scaling: lookup vs cache size, encoder throughput
**search.csv** (45 rows)

| backend | dtype | n | batch | p50_ms | p95_ms | queries_per_s |
|---|---|---|---|---|---|---|
| faiss_cpu | fp32 | 10000 | 1 | 1.263 | 1.331 | 791.600 |
| faiss_cpu | fp32 | 10000 | 32 | 2.610 | 2.667 | 12262.400 |
| faiss_cpu | fp32 | 10000 | 256 | 9.491 | 14.897 | 26973.600 |
| faiss_cpu | fp32 | 100000 | 1 | 2.293 | 2.342 | 436.100 |
| faiss_cpu | fp32 | 100000 | 32 | 58.706 | 62.170 | 545.100 |
| faiss_cpu | fp32 | 100000 | 256 | 93.115 | 111.961 | 2749.300 |
| faiss_cpu | fp32 | 1000000 | 1 | 29.007 | 40.248 | 34.500 |
| faiss_cpu | fp32 | 1000000 | 32 | 762.365 | 875.381 | 42.000 |
| faiss_cpu | fp32 | 1000000 | 256 | 1092.085 | 1171.212 | 234.400 |
| torch_gpu | fp32 | 10000 | 1 | 0.153 | 0.162 | 6538.100 |
| torch_gpu | fp32 | 10000 | 32 | 0.225 | 0.234 | 142242.900 |
| torch_gpu | fp32 | 10000 | 256 | 0.463 | 0.483 | 552761.500 |
| torch_gpu | fp32 | 100000 | 1 | 0.269 | 0.274 | 3719.300 |
| torch_gpu | fp32 | 100000 | 32 | 0.452 | 0.458 | 70867.000 |
| torch_gpu | fp32 | 100000 | 256 | 1.713 | 1.737 | 149483.600 |
| torch_gpu | fp32 | 1000000 | 1 | 1.146 | 1.155 | 872.600 |
| torch_gpu | fp32 | 1000000 | 32 | 2.697 | 2.704 | 11864.600 |
| torch_gpu | fp32 | 1000000 | 256 | 13.340 | 13.375 | 19190.500 |
| torch_gpu | tf32 | 10000 | 1 | 0.151 | 0.162 | 6602.800 |
| torch_gpu | tf32 | 10000 | 32 | 0.214 | 0.226 | 149821.100 |
| torch_gpu | tf32 | 10000 | 256 | 0.342 | 0.352 | 749274.500 |
| torch_gpu | tf32 | 100000 | 1 | 0.273 | 0.288 | 3669.300 |
| torch_gpu | tf32 | 100000 | 32 | 0.403 | 0.415 | 79407.600 |
| torch_gpu | tf32 | 100000 | 256 | 0.815 | 0.835 | 314260.900 |
| torch_gpu | tf32 | 1000000 | 1 | 1.145 | 1.152 | 873.300 |
| torch_gpu | tf32 | 1000000 | 32 | 1.644 | 1.650 | 19463.800 |
| torch_gpu | tf32 | 1000000 | 256 | 4.586 | 4.603 | 55822.900 |
| torch_gpu | bf16 | 10000 | 1 | 0.171 | 0.182 | 5843.900 |
| torch_gpu | bf16 | 10000 | 32 | 0.225 | 0.674 | 142328.800 |
| torch_gpu | bf16 | 10000 | 256 | 0.312 | 0.359 | 819374.200 |
| torch_gpu | bf16 | 100000 | 1 | 0.218 | 0.227 | 4588.400 |
| torch_gpu | bf16 | 100000 | 32 | 0.263 | 0.273 | 121562.300 |
| torch_gpu | bf16 | 100000 | 256 | 0.601 | 0.620 | 425933.400 |
| torch_gpu | bf16 | 1000000 | 1 | 0.674 | 0.680 | 1484.400 |
| torch_gpu | bf16 | 1000000 | 32 | 0.966 | 0.976 | 33113.300 |
| torch_gpu | bf16 | 1000000 | 256 | 2.894 | 5.966 | 88457.600 |
| torch_gpu | fp16 | 10000 | 1 | 0.167 | 0.173 | 6003.600 |
| torch_gpu | fp16 | 10000 | 32 | 0.204 | 0.215 | 156841.700 |
| torch_gpu | fp16 | 10000 | 256 | 0.301 | 0.327 | 851372.300 |
| torch_gpu | fp16 | 100000 | 1 | 0.216 | 0.223 | 4621.300 |

- figure: [search.png](../scaling/search.png)
**embed.csv** (23 rows)

| device | dtype | batch | p50_ms | p95_ms | texts_per_s |
|---|---|---|---|---|---|
| cuda | fp32 | 1 | 8.140 | 8.230 | 122.900 |
| cuda | fp32 | 8 | 10.753 | 10.829 | 744.000 |
| cuda | fp32 | 32 | 23.931 | 25.665 | 1337.200 |
| cuda | fp32 | 128 | 78.087 | 78.828 | 1639.200 |
| cuda | fp32 | 512 | 271.571 | 273.449 | 1885.300 |
| cuda | tf32 | 1 | 8.109 | 8.935 | 123.300 |
| cuda | tf32 | 8 | 9.671 | 9.983 | 827.200 |
| cuda | tf32 | 32 | 10.708 | 10.773 | 2988.400 |
| cuda | tf32 | 128 | 21.199 | 21.400 | 6037.900 |
| cuda | tf32 | 512 | 67.277 | 68.221 | 7610.300 |
| cuda | bf16 | 1 | 8.462 | 9.752 | 118.200 |
| cuda | bf16 | 8 | 9.329 | 10.224 | 857.600 |
| cuda | bf16 | 32 | 10.334 | 10.454 | 3096.500 |
| cuda | bf16 | 128 | 15.297 | 17.272 | 8367.800 |
| cuda | bf16 | 512 | 46.815 | 53.258 | 10936.700 |
| cuda | fp16 | 1 | 8.220 | 11.083 | 121.700 |
| cuda | fp16 | 8 | 9.324 | 9.826 | 858.000 |
| cuda | fp16 | 32 | 10.357 | 10.602 | 3089.700 |
| cuda | fp16 | 128 | 15.384 | 15.460 | 8320.200 |
| cuda | fp16 | 512 | 47.267 | 47.911 | 10832.000 |
| cpu | fp32 | 1 | 32.091 | 35.463 | 31.200 |
| cpu | fp32 | 8 | 134.277 | 202.751 | 59.600 |
| cpu | fp32 | 32 | 279.885 | 318.567 | 114.300 |

- figure: [embed.png](../scaling/embed.png)

## 5. Learned scorer (judge branch)
Streams through the real cache with `configs/scorers/learned_149.json` at each certified cap:

| cap | seeds | queries | hit_rate | correct | correct_sd | wrong | wrong_max | precision | reachable | hit_p50_ms | lookup_mean_ms | cache_errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.020 | 5 | 460.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.676 |  | 0.727 | 0.000 |
| 0.050 | 5 | 460.000 | 0.175 | 0.144 | 0.002 | 0.031 | 0.037 | 0.824 | 0.676 | 6.694 | 0.716 | 0.000 |
| 0.100 | 5 | 460.000 | 0.354 | 0.277 | 0.007 | 0.077 | 0.089 | 0.784 | 0.676 | 6.760 | 0.718 | 0.000 |

Held-out families (train on half the families, replay the other half; mean over folds):

| cap | method | correct | wrong | folds_over_cap | folds | folds_serving_nothing |
|---|---|---|---|---|---|---|
| 0.05 | learned | 0.115 | 0.027 | 0 | 6 | 0 |
| 0.05 | cosine | 0.033 | 0.024 | 1 | 6 | 0 |
| 0.10 | learned | 0.260 | 0.080 | 1 | 6 | 0 |
| 0.10 | cosine | 0.088 | 0.061 | 1 | 6 | 0 |

Parity, pipeline vs offline replay (should match):

| setting | pipeline_correct | pipeline_wrong | offline_correct | offline_wrong | lookup_ms |
|---|---|---|---|---|---|
| learned_0.05 | 0.144 | 0.031 | 0.144 | 0.031 | 0.645 |
| learned_0.10 | 0.277 | 0.077 | 0.277 | 0.077 | 0.625 |
| cosine_0.85 | 0.210 | 0.170 |  |  | 0.197 |

- scorers summary: [2026-12-14_022727/summary.json](../scorers/2026-12-14_022727/summary.json)
- ltt summary: [2026-12-14_023052/summary.json](../ltt/2026-12-14_023052/summary.json)

- Canonical-cache scorer shortlist (no judge): [scorers_canon/summary.json](../scorers_canon/summary.json)
![scorers_bars](figures/scorers_canon_plots_scorers_bars.png)

![scorers_cosine](figures/scorers_canon_plots_scorers_cosine.png)

![scorers_frontier](figures/scorers_canon_plots_scorers_frontier.png)

**Scorers on the stream vs warm-cache protocols** ([scorer_compare/summary.md](../scorer_compare/summary.md)):

#### Scorer comparison (configs/_run_h200_149.yaml)

Stream ceiling 67.6%, warm ceiling 98.7%. Cells: correct % / wrong %, shares of all queries. Held-out = threshold chosen on other families.

#### stream, held-out

| scorer | cap 1% | cap 2% | cap 5% |
|---|---|---|---|
| cosine | 1.9 / 1.3 | 3.4 / 2.2 | 8.1 / 5.5 |
| cosine+slots | 13.5 / 1.7 | 15.7 / 2.8 | 25.0 / 5.5 |
| learned | 3.5 / 1.6 | 9.7 / 2.7 | 20.3 / 5.4 |
| learned+slots | 10.0 / 1.4 | 19.8 / 2.6 | 33.0 / 5.0 |

#### stream, in-sample

| scorer | cap 1% | cap 2% | cap 5% |
|---|---|---|---|
| cosine | 1.1 / 0.7 | 3.0 / 1.7 | 7.9 / 4.9 |
| cosine+slots | 12.5 / 0.8 | 13.7 / 1.7 | 25.8 / 5.0 |
| learned | 1.7 / 0.9 | 9.2 / 1.8 | 21.5 / 5.0 |
| learned+slots | 9.9 / 1.0 | 20.1 / 1.9 | 33.0 / 4.8 |

#### warm, held-out

| scorer | cap 1% | cap 2% | cap 5% |
|---|---|---|---|
| cosine | 1.3 / 0.9 | 2.4 / 2.2 | 7.6 / 5.4 |
| cosine+slots | 22.4 / 0.9 | 24.6 / 2.2 | 42.0 / 5.2 |
| learned | 4.6 / 1.5 | 15.0 / 2.8 | 35.0 / 4.8 |
| learned+slots | 11.7 / 1.1 | 24.8 / 2.0 | 54.3 / 5.2 |

#### warm, in-sample

| scorer | cap 1% | cap 2% | cap 5% |
|---|---|---|---|
| cosine | 2.2 / 0.9 | 2.8 / 1.7 | 8.3 / 4.8 |
| cosine+slots | 23.7 / 0.9 | 25.7 / 2.0 | 42.8 / 5.0 |
| learned | 1.5 / 0.9 | 7.4 / 1.5 | 36.3 / 5.0 |
| learned+slots | 7.8 / 0.9 | 27.2 / 2.0 | 53.5 / 5.0 |

## 6. LLM judge: precision / backend sweep (judge branch)
| model | tag | auc | spearman | flips@0.5 | correct@1% | correct@2% | correct@5% | judge_rate@5% | b1_p50_ms | b1_p95_ms | b5_p50_ms | weights_mb | gpu_used_mb_own |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen_Qwen2.5-1.5B-Instruct | hf-none-fp16 | 0.897 | 1.000 | 0.000 | 0.168 | 0.217 | 0.332 | 0.711 | 13.799 | 45.402 | 44.906 | 3087.429 | 5863.000 |
| Qwen_Qwen2.5-1.5B-Instruct | hf-int8-fp16 | 0.885 | 0.965 | 0.009 | 0.138 | 0.179 | 0.301 | 0.859 | 91.923 | 127.496 | 127.133 | 1777.233 | 4641.000 |
| Qwen_Qwen2.5-1.5B-Instruct | hf-nf4-fp16 | 0.883 | 0.933 | 0.025 | 0.089 | 0.187 | 0.281 | 0.859 | 29.685 | 65.113 | 61.995 | 1122.136 | 3909.000 |
| Qwen_Qwen2.5-1.5B-Instruct | vllm-fp8-fp16 | 0.885 | 0.949 | 0.012 | 0.137 | 0.242 | 0.318 | 0.859 | 6.839 | 8.292 | 13.640 |  | 17481.000 |
| Qwen_Qwen2.5-1.5B-Instruct | vllm-none-fp16 | 0.897 | 1.000 | 0.001 | 0.167 | 0.214 | 0.330 | 0.710 | 6.592 | 8.195 | 12.681 |  | 18753.000 |
| Qwen_Qwen2.5-3B-Instruct | hf-none-fp16 | 0.938 | 1.000 | 0.000 | 0.212 | 0.212 | 0.264 | 0.712 | 17.639 | 48.035 | 48.791 | 6171.878 | 8985.000 |
| Qwen_Qwen2.5-3B-Instruct | hf-int8-fp16 | 0.927 | 0.885 | 0.012 | 0.234 | 0.234 | 0.275 | 0.715 | 119.263 | 149.925 | 160.766 | 3397.346 | 6417.000 |
| Qwen_Qwen2.5-3B-Instruct | hf-nf4-fp16 | 0.937 | 0.909 | 0.016 | 0.227 | 0.244 | 0.284 | 0.713 | 32.818 | 63.722 | 64.714 | 2010.080 | 4945.000 |
| Qwen_Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 0.932 | 0.907 | 0.008 | 0.209 | 0.209 | 0.259 | 0.712 | 7.458 | 8.162 | 14.819 |  | 17535.000 |
| Qwen_Qwen2.5-3B-Instruct | vllm-none-fp16 | 0.938 | 1.000 | 0.001 | 0.212 | 0.212 | 0.263 | 0.712 | 6.984 | 8.092 | 14.461 |  | 17257.000 |
| Qwen_Qwen3-0.6B | hf-none-fp16 | 0.715 | 1.000 | 0.000 | 0.014 | 0.014 | 0.208 | 0.714 | 17.240 | 48.341 | 48.668 | 1192.100 | 4157.000 |
| Qwen_Qwen3-0.6B | hf-int8-fp16 | 0.653 | 0.671 | 0.000 | 0.002 | 0.002 | 0.177 | 0.786 | 99.832 | 131.791 | 135.707 | 751.698 | 3821.000 |
| Qwen_Qwen3-0.6B | hf-nf4-fp16 | 0.617 | 0.251 | 0.000 | 0.000 | 0.084 | 0.190 | 0.665 | 26.666 | 56.683 | 61.996 | 531.497 | 3595.000 |
| Qwen_Qwen3-0.6B | vllm-fp8-fp16 | 0.640 | 0.560 | 0.001 | 0.010 | 0.010 | 0.202 | 0.570 | 7.393 | 7.887 | 15.362 |  | 16779.000 |
| Qwen_Qwen3-0.6B | vllm-none-fp16 | 0.716 | 0.998 | 0.000 | 0.014 | 0.014 | 0.205 | 0.762 | 6.326 | 7.013 | 12.945 |  | 16921.000 |

H200 vs the L4 runs (same scorer, same 149 questions; correct@2% should agree, latency should not):

| model | tag | correct@2%_h200 | b1_p50_ms_h200 | b1_p95_ms_h200 | correct@2%_l4 | b1_p50_ms_l4 | b1_p95_ms_l4 | b1_p50_speedup_vs_l4 |
|---|---|---|---|---|---|---|---|---|
| Qwen_Qwen2.5-1.5B-Instruct | hf-none-fp16 | 0.217 | 13.799 | 45.402 | 0.214 | 38.025 | 44.016 | 2.756 |
| Qwen_Qwen2.5-1.5B-Instruct | hf-int8-fp16 | 0.179 | 91.923 | 127.496 | 0.184 | 178.191 | 188.561 | 1.938 |
| Qwen_Qwen2.5-1.5B-Instruct | hf-nf4-fp16 | 0.187 | 29.685 | 65.113 | 0.187 | 75.426 | 81.949 | 2.541 |
| Qwen_Qwen2.5-1.5B-Instruct | vllm-fp8-fp16 | 0.242 | 6.839 | 8.292 | 0.150 | 18.708 | 22.216 | 2.735 |
| Qwen_Qwen2.5-1.5B-Instruct | vllm-none-fp16 | 0.214 | 6.592 | 8.195 | 0.223 | 21.527 | 23.614 | 3.265 |
| Qwen_Qwen2.5-3B-Instruct | hf-none-fp16 | 0.212 | 17.639 | 48.035 | 0.212 | 44.946 | 49.521 | 2.548 |
| Qwen_Qwen2.5-3B-Instruct | hf-int8-fp16 | 0.234 | 119.263 | 149.925 | 0.230 | 229.959 | 244.011 | 1.928 |
| Qwen_Qwen2.5-3B-Instruct | hf-nf4-fp16 | 0.244 | 32.818 | 63.722 | 0.245 | 95.669 | 100.654 | 2.915 |
| Qwen_Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 0.209 | 7.458 | 8.162 | 0.216 | 23.599 | 28.898 | 3.164 |
| Qwen_Qwen2.5-3B-Instruct | vllm-none-fp16 | 0.212 | 6.984 | 8.092 | 0.212 | 35.097 | 40.170 | 5.025 |
| Qwen_Qwen3-0.6B | hf-none-fp16 | 0.014 | 17.240 | 48.341 | 0.015 | 44.205 | 46.692 | 2.564 |
| Qwen_Qwen3-0.6B | hf-int8-fp16 | 0.002 | 99.832 | 131.791 | 0.000 | 198.675 | 210.378 | 1.990 |
| Qwen_Qwen3-0.6B | hf-nf4-fp16 | 0.084 | 26.666 | 56.683 | 0.082 | 81.881 | 87.068 | 3.071 |
| Qwen_Qwen3-0.6B | vllm-fp8-fp16 | 0.010 | 7.393 | 7.887 | 0.020 | 22.988 | 23.860 | 3.109 |
| Qwen_Qwen3-0.6B | vllm-none-fp16 | 0.014 | 6.326 | 7.013 | 0.013 | 15.238 | 16.035 | 2.409 |

- HF vs vLLM parity, Qwen2.5-1.5B-Instruct: **PASS** ([compare.txt](../spike/Qwen2.5-1.5B-Instruct/compare.txt))
- HF vs vLLM parity, Qwen2.5-3B-Instruct: **check** ([compare.txt](../spike/Qwen2.5-3B-Instruct/compare.txt))
- HF vs vLLM parity, Qwen3-0.6B: **PASS** ([compare.txt](../spike/Qwen3-0.6B/compare.txt))

Held-out policy selection (pick on half the families, score on the other half):

| model | tag | cap | test_correct | lo95 | hi95 | test_wrong | within_cap | judge_rate | delta_vs_ref | delta_lo | delta_hi | p_better |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | scorer alone | 0.010 | 0.025 | 0.000 | 0.113 | 0.010 | 0.530 | 0.000 |  |  |  |  |
| - | scorer alone | 0.020 | 0.067 | 0.008 | 0.168 | 0.019 | 0.610 | 0.000 |  |  |  |  |
| - | scorer alone | 0.050 | 0.166 | 0.083 | 0.257 | 0.041 | 0.760 | 0.000 |  |  |  |  |
| Qwen2.5-1.5B-Instruct | hf-none-fp16 | 0.010 | 0.151 | 0.095 | 0.217 | 0.010 | 0.480 | 0.753 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen2.5-1.5B-Instruct | hf-none-fp16 | 0.020 | 0.214 | 0.136 | 0.291 | 0.021 | 0.430 | 0.749 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen2.5-1.5B-Instruct | hf-none-fp16 | 0.050 | 0.316 | 0.256 | 0.371 | 0.052 | 0.445 | 0.700 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen2.5-1.5B-Instruct | hf-int8-fp16 | 0.010 | 0.145 | 0.076 | 0.204 | 0.010 | 0.615 | 0.734 | -0.006 | -0.041 | 0.021 | 0.535 |
| Qwen2.5-1.5B-Instruct | hf-int8-fp16 | 0.020 | 0.191 | 0.139 | 0.271 | 0.019 | 0.730 | 0.757 | -0.023 | -0.087 | 0.014 | 0.405 |
| Qwen2.5-1.5B-Instruct | hf-int8-fp16 | 0.050 | 0.310 | 0.267 | 0.365 | 0.050 | 0.595 | 0.742 | -0.005 | -0.042 | 0.027 | 0.405 |
| Qwen2.5-1.5B-Instruct | hf-nf4-fp16 | 0.010 | 0.092 | 0.063 | 0.168 | 0.006 | 0.940 | 0.760 | -0.059 | -0.104 | -0.016 | 0.030 |
| Qwen2.5-1.5B-Instruct | hf-nf4-fp16 | 0.020 | 0.152 | 0.065 | 0.225 | 0.019 | 0.455 | 0.748 | -0.062 | -0.134 | 0.017 | 0.105 |
| Qwen2.5-1.5B-Instruct | hf-nf4-fp16 | 0.050 | 0.272 | 0.203 | 0.323 | 0.050 | 0.590 | 0.734 | -0.044 | -0.084 | 0.001 | 0.065 |
| Qwen2.5-1.5B-Instruct | vllm-fp8-fp16 | 0.010 | 0.135 | 0.069 | 0.256 | 0.011 | 0.525 | 0.715 | -0.016 | -0.081 | 0.074 | 0.270 |
| Qwen2.5-1.5B-Instruct | vllm-fp8-fp16 | 0.020 | 0.219 | 0.124 | 0.280 | 0.020 | 0.505 | 0.744 | 0.005 | -0.042 | 0.073 | 0.515 |
| Qwen2.5-1.5B-Instruct | vllm-fp8-fp16 | 0.050 | 0.306 | 0.251 | 0.350 | 0.051 | 0.460 | 0.727 | -0.010 | -0.037 | 0.027 | 0.280 |
| Qwen2.5-1.5B-Instruct | vllm-none-fp16 | 0.010 | 0.150 | 0.095 | 0.215 | 0.010 | 0.480 | 0.753 | -0.001 | -0.003 | 0.000 | 0.000 |
| Qwen2.5-1.5B-Instruct | vllm-none-fp16 | 0.020 | 0.214 | 0.136 | 0.291 | 0.021 | 0.445 | 0.746 | -0.000 | -0.004 | 0.000 | 0.030 |
| Qwen2.5-1.5B-Instruct | vllm-none-fp16 | 0.050 | 0.316 | 0.257 | 0.367 | 0.052 | 0.480 | 0.708 | -0.000 | -0.005 | 0.013 | 0.210 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | 0.010 | 0.214 | 0.172 | 0.249 | 0.009 | 0.690 | 0.771 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | 0.020 | 0.225 | 0.187 | 0.292 | 0.013 | 0.910 | 0.758 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | 0.050 | 0.274 | 0.221 | 0.317 | 0.035 | 0.870 | 0.614 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | 0.010 | 0.216 | 0.156 | 0.268 | 0.011 | 0.585 | 0.748 | 0.002 | -0.048 | 0.037 | 0.620 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | 0.020 | 0.245 | 0.209 | 0.287 | 0.015 | 0.935 | 0.796 | 0.020 | 0.001 | 0.036 | 0.950 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | 0.050 | 0.283 | 0.228 | 0.328 | 0.038 | 0.750 | 0.652 | 0.009 | -0.012 | 0.024 | 0.865 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | 0.010 | 0.222 | 0.160 | 0.276 | 0.011 | 0.460 | 0.766 | 0.009 | -0.029 | 0.040 | 0.640 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | 0.020 | 0.252 | 0.213 | 0.294 | 0.016 | 0.860 | 0.777 | 0.027 | 0.007 | 0.042 | 0.950 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | 0.050 | 0.289 | 0.239 | 0.337 | 0.039 | 0.740 | 0.641 | 0.014 | -0.013 | 0.035 | 0.900 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 0.010 | 0.208 | 0.151 | 0.254 | 0.008 | 0.695 | 0.789 | -0.006 | -0.043 | 0.012 | 0.500 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 0.020 | 0.225 | 0.186 | 0.275 | 0.012 | 0.940 | 0.794 | 0.000 | -0.007 | 0.009 | 0.585 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 0.050 | 0.270 | 0.210 | 0.315 | 0.035 | 0.870 | 0.646 | -0.005 | -0.023 | 0.004 | 0.145 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | 0.010 | 0.213 | 0.172 | 0.249 | 0.009 | 0.690 | 0.771 | -0.000 | -0.001 | 0.000 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | 0.020 | 0.225 | 0.187 | 0.292 | 0.013 | 0.910 | 0.758 | -0.000 | 0.000 | 0.000 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | 0.050 | 0.274 | 0.222 | 0.317 | 0.035 | 0.870 | 0.614 | 0.000 | 0.000 | 0.000 | 0.010 |
| Qwen3-0.6B | hf-none-fp16 | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3-0.6B | hf-none-fp16 | 0.020 | 0.003 | 0.000 | 0.000 | 0.001 | 0.985 | 0.011 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3-0.6B | hf-none-fp16 | 0.050 | 0.155 | 0.000 | 0.286 | 0.041 | 0.525 | 0.494 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3-0.6B | hf-int8-fp16 | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3-0.6B | hf-int8-fp16 | 0.020 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -0.003 | 0.000 | 0.000 | 0.000 |
| Qwen3-0.6B | hf-int8-fp16 | 0.050 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -0.155 | -0.286 | 0.000 | 0.000 |
| Qwen3-0.6B | hf-nf4-fp16 | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3-0.6B | hf-nf4-fp16 | 0.020 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -0.003 | 0.000 | 0.000 | 0.000 |
| Qwen3-0.6B | hf-nf4-fp16 | 0.050 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -0.155 | -0.286 | 0.000 | 0.000 |
| Qwen3-0.6B | vllm-fp8-fp16 | 0.010 | 0.004 | 0.000 | 0.000 | 0.001 | 0.960 | 0.027 | 0.004 | 0.000 | 0.000 | 0.040 |
| Qwen3-0.6B | vllm-fp8-fp16 | 0.020 | 0.051 | 0.000 | 0.116 | 0.014 | 0.510 | 0.349 | 0.048 | 0.000 | 0.116 | 0.475 |
| Qwen3-0.6B | vllm-fp8-fp16 | 0.050 | 0.160 | 0.090 | 0.257 | 0.044 | 0.555 | 0.671 | 0.005 | -0.117 | 0.235 | 0.490 |
| Qwen3-0.6B | vllm-none-fp16 | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3-0.6B | vllm-none-fp16 | 0.020 | 0.004 | 0.000 | 0.000 | 0.001 | 0.980 | 0.015 | 0.001 | 0.000 | 0.000 | 0.005 |
| Qwen3-0.6B | vllm-none-fp16 | 0.050 | 0.159 | 0.000 | 0.287 | 0.043 | 0.505 | 0.513 | 0.005 | -0.011 | 0.063 | 0.090 |

- figure: [Qwen2.5-1.5B-Instruct/agreement.png](../plots/Qwen2.5-1.5B-Instruct/agreement.png)
- figure: [Qwen2.5-1.5B-Instruct/correct_by_precision.png](../plots/Qwen2.5-1.5B-Instruct/correct_by_precision.png)
- figure: [Qwen2.5-1.5B-Instruct/parity.png](../plots/Qwen2.5-1.5B-Instruct/parity.png)
- figure: [Qwen2.5-1.5B-Instruct/precision.png](../plots/Qwen2.5-1.5B-Instruct/precision.png)
- figure: [Qwen2.5-1.5B-Instruct/speed_memory.png](../plots/Qwen2.5-1.5B-Instruct/speed_memory.png)
- figure: [Qwen2.5-1.5B-Instruct/tradeoff.png](../plots/Qwen2.5-1.5B-Instruct/tradeoff.png)
- figure: [Qwen2.5-3B-Instruct/agreement.png](../plots/Qwen2.5-3B-Instruct/agreement.png)
- figure: [Qwen2.5-3B-Instruct/correct_by_precision.png](../plots/Qwen2.5-3B-Instruct/correct_by_precision.png)
- figure: [Qwen2.5-3B-Instruct/parity.png](../plots/Qwen2.5-3B-Instruct/parity.png)
- figure: [Qwen2.5-3B-Instruct/precision.png](../plots/Qwen2.5-3B-Instruct/precision.png)
- figure: [Qwen2.5-3B-Instruct/speed_memory.png](../plots/Qwen2.5-3B-Instruct/speed_memory.png)
- figure: [Qwen2.5-3B-Instruct/tradeoff.png](../plots/Qwen2.5-3B-Instruct/tradeoff.png)
- figure: [Qwen3-0.6B/agreement.png](../plots/Qwen3-0.6B/agreement.png)
- figure: [Qwen3-0.6B/correct_by_precision.png](../plots/Qwen3-0.6B/correct_by_precision.png)
- figure: [Qwen3-0.6B/parity.png](../plots/Qwen3-0.6B/parity.png)
- figure: [Qwen3-0.6B/precision.png](../plots/Qwen3-0.6B/precision.png)
- figure: [Qwen3-0.6B/speed_memory.png](../plots/Qwen3-0.6B/speed_memory.png)
- figure: [Qwen3-0.6B/tradeoff.png](../plots/Qwen3-0.6B/tradeoff.png)
- figure: [all_models/agreement.png](../plots/all_models/agreement.png)
- figure: [all_models/correct_at_cap.png](../plots/all_models/correct_at_cap.png)
- figure: [all_models/correct_by_precision.png](../plots/all_models/correct_by_precision.png)
- figure: [all_models/frontier.png](../plots/all_models/frontier.png)
- figure: [all_models/precision.png](../plots/all_models/precision.png)
- figure: [all_models/pyes_hist.png](../plots/all_models/pyes_hist.png)
- figure: [all_models/speed_memory.png](../plots/all_models/speed_memory.png)
- figure: [all_models/tradeoff.png](../plots/all_models/tradeoff.png)

## 7. Pipeline branch: verifiers, judge-min streams, warm-cache evals
_pipeline stage not run_
## 8. Semantic-cache benchmark suite
### 8a. Workload regimes (`../regimes/2026-12-14_034645_regimes_summary.csv`)

Every hit is checked against the served entry's documents: **stale** = a document has a newer version, **unauthorized** = the user cannot read a document. Both must be 0 for SafeCache settings; `blocked_*` counts candidates the recheck stopped. Shares are of all queries, mean over seeds.

Safety invariant holds: no SafeCache setting served a stale or unauthorized answer.

| regime | setting | seeds | queries | users | hit_rate | correct | wrong | stale_served | unauthorized_served | blocked_stale | blocked_access | reachable | missed | hit_p99_ms | miss_overhead_p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paraphrase | none | 5 | 460.000 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 |
| paraphrase | exact | 5 | 460.000 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.676 | 0.676 |  | 0.001 |
| paraphrase | cosine_t0.80 | 5 | 460.000 | 1 | 0.536 | 0.289 | 0.247 | 0 | 0 | 0.000 | 0.000 | 0.556 | 0.180 | 10.896 | 7.843 |
| paraphrase | cosine_t0.85 | 5 | 460.000 | 1 | 0.381 | 0.210 | 0.170 | 0 | 0 | 0.000 | 0.000 | 0.596 | 0.317 | 11.012 | 7.830 |
| paraphrase | cosine_t0.90 | 5 | 460.000 | 1 | 0.224 | 0.122 | 0.102 | 0 | 0 | 0.000 | 0.000 | 0.649 | 0.457 | 10.206 | 7.824 |
| paraphrase | learned_c0.05 | 5 | 460.000 | 1 | 0.175 | 0.144 | 0.031 | 0 | 0 | 0.000 | 0.000 | 0.663 | 0.503 | 8.850 | 6.603 |
| zipf | none | 5 | 1000.000 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 |
| zipf | exact | 5 | 1000.000 | 1 | 0.733 | 0.733 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.868 | 0.135 | 0.003 | 0.001 |
| zipf | cosine_t0.80 | 5 | 1000.000 | 1 | 0.845 | 0.728 | 0.118 | 0 | 0 | 0.000 | 0.000 | 0.825 | 0.042 | 11.287 | 7.830 |
| zipf | cosine_t0.85 | 5 | 1000.000 | 1 | 0.806 | 0.748 | 0.058 | 0 | 0 | 0.000 | 0.000 | 0.849 | 0.073 | 11.195 | 7.825 |
| zipf | cosine_t0.90 | 5 | 1000.000 | 1 | 0.772 | 0.741 | 0.031 | 0 | 0 | 0.000 | 0.000 | 0.860 | 0.100 | 11.183 | 7.825 |
| zipf | learned_c0.05 | 5 | 1000.000 | 1 | 0.239 | 0.228 | 0.010 | 0 | 0 | 0.000 | 0.000 | 0.865 | 0.631 | 9.800 | 6.588 |
| near_miss | none | 5 | 403.000 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 |
| near_miss | exact | 5 | 403.000 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.692 | 0.692 |  | 0.001 |
| near_miss | cosine_t0.80 | 5 | 403.000 | 1 | 0.579 | 0.296 | 0.282 | 0 | 0 | 0.000 | 0.000 | 0.556 | 0.165 | 11.597 | 7.823 |
| near_miss | cosine_t0.85 | 5 | 403.000 | 1 | 0.419 | 0.236 | 0.184 | 0 | 0 | 0.000 | 0.000 | 0.612 | 0.296 | 10.760 | 7.820 |
| near_miss | cosine_t0.90 | 5 | 403.000 | 1 | 0.248 | 0.136 | 0.112 | 0 | 0 | 0.000 | 0.000 | 0.661 | 0.449 | 10.000 | 7.827 |
| near_miss | learned_c0.05 | 5 | 403.000 | 1 | 0.187 | 0.150 | 0.037 | 0 | 0 | 0.000 | 0.000 | 0.677 | 0.508 | 8.890 | 6.592 |
| drift | none | 5 | 460.000 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 |
| drift | exact | 5 | 460.000 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.610 | 0.610 |  | 0.001 |
| drift | cosine_t0.80 | 5 | 460.000 | 1 | 0.483 | 0.253 | 0.230 | 0 | 0 | 26.000 | 0.000 | 0.499 | 0.172 | 10.571 | 7.834 |
| drift | cosine_t0.85 | 5 | 460.000 | 1 | 0.342 | 0.182 | 0.160 | 0 | 0 | 20.600 | 0.000 | 0.537 | 0.294 | 10.995 | 7.828 |
| drift | cosine_t0.90 | 5 | 460.000 | 1 | 0.199 | 0.110 | 0.090 | 0 | 0 | 11.600 | 0.000 | 0.581 | 0.416 | 9.939 | 7.825 |
| drift | learned_c0.05 | 5 | 460.000 | 1 | 0.155 | 0.127 | 0.028 | 0 | 0 | 10.000 | 0.000 | 0.597 | 0.459 | 9.017 | 6.603 |
| acl | none | 5 | 460.000 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 |
| acl | exact | 5 | 460.000 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.254 | 0.254 |  | 0.001 |
| acl | cosine_t0.80 | 5 | 460.000 | 3 | 0.198 | 0.108 | 0.090 | 0 | 0 | 0.000 | 95.600 | 0.223 | 0.093 | 9.729 | 7.831 |
| acl | cosine_t0.85 | 5 | 460.000 | 3 | 0.128 | 0.067 | 0.061 | 0 | 0 | 0.000 | 62.800 | 0.234 | 0.148 | 9.310 | 7.823 |
| acl | cosine_t0.90 | 5 | 460.000 | 3 | 0.063 | 0.035 | 0.028 | 0 | 0 | 0.000 | 33.200 | 0.247 | 0.200 | 9.065 | 7.823 |
| acl | learned_c0.05 | 5 | 460.000 | 3 | 0.053 | 0.044 | 0.009 | 0 | 0 | 0.000 | 24.000 | 0.251 | 0.205 | 7.761 | 6.606 |
| mixed | none | 5 | 1000.000 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 |
| mixed | exact | 5 | 1000.000 | 3 | 0.328 | 0.328 | 0.000 | 0 | 0 | 17.400 | 302.400 | 0.413 | 0.084 | 0.003 | 0.002 |
| mixed | cosine_t0.80 | 5 | 1000.000 | 3 | 0.381 | 0.349 | 0.032 | 0 | 0 | 33.000 | 367.000 | 0.403 | 0.045 | 10.710 | 7.837 |
| mixed | cosine_t0.85 | 5 | 1000.000 | 3 | 0.356 | 0.342 | 0.014 | 0 | 0 | 29.200 | 347.800 | 0.408 | 0.063 | 10.717 | 7.835 |
| mixed | cosine_t0.90 | 5 | 1000.000 | 3 | 0.338 | 0.332 | 0.006 | 0 | 0 | 27.200 | 329.200 | 0.412 | 0.077 | 10.706 | 7.834 |
| mixed | learned_c0.05 | 5 | 1000.000 | 3 | 0.135 | 0.128 | 0.008 | 0 | 0 | 12.000 | 141.200 | 0.411 | 0.279 | 9.598 | 6.578 |

### 8b. Held-out operating points (pick the setting on half the families, score the other half)

| method | wrong_budget | test_correct | test_correct_lo | test_correct_hi | test_wrong | test_wrong_hi | budget_violated | most_picked | picked_share | splits |
|---|---|---|---|---|---|---|---|---|---|---|
| cosine | 0.010 | 0.003 | 0.000 | 0.006 | 0.001 | 0.001 | 0.025 | cosine_t0.98 | 0.975 | 200 |
| cosine | 0.020 | 0.015 | 0.000 | 0.066 | 0.010 | 0.044 | 0.275 | cosine_t0.98 | 0.725 | 200 |
| cosine | 0.050 | 0.057 | 0.025 | 0.122 | 0.036 | 0.090 | 0.220 | cosine_t0.95 | 0.770 | 200 |
| learned | 0.010 | 0.006 | 0.000 | 0.152 | 0.002 | 0.053 | 0.040 | learned_c0.02 | 0.960 | 200 |
| learned | 0.020 | 0.029 | 0.000 | 0.176 | 0.009 | 0.054 | 0.190 | learned_c0.02 | 0.810 | 200 |
| learned | 0.050 | 0.139 | 0.000 | 0.255 | 0.032 | 0.103 | 0.075 | learned_c0.05 | 0.905 | 200 |

### 8c. Paired tests vs the reference method (McNemar, same queries in the same order)

| wrong_budget | method | setting | reference | reference_setting | paired_seeds | queries | correct_diff | correct_only_method | correct_only_ref | p_correct | wrong_diff | wrong_only_method | wrong_only_ref | p_wrong | unpaired_seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0100 | learned | learned_c0.02 | cosine | cosine_t0.98 | 5 | 2300 | -0.0022 | 0 | 5 | 0.0625 | 0.0000 | 0 | 0 | 1.0000 | 0 |
| 0.0200 | learned | learned_c0.02 | cosine | cosine_t0.98 | 5 | 2300 | -0.0022 | 0 | 5 | 0.0625 | 0.0000 | 0 | 0 | 1.0000 | 0 |
| 0.0500 | learned | learned_c0.05 | cosine | cosine_t0.95 | 5 | 2300 | 0.0974 | 293 | 69 | 0.0000 | 0.0043 | 64 | 54 | 0.4075 | 0 |

### 8d. Every setting: quality with 95% family-bootstrap CIs, latency tails

| method | setting | seeds | hit_rate | correct | correct_lo | correct_hi | wrong | wrong_lo | wrong_hi | wrong_wilson_hi | precision | recall | hit_p50_ms | hit_p99_ms | miss_overhead_p50_ms | miss_overhead_p99_ms | lookup_p99_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine | cosine_t0.70 | 5 | 0.724 | 0.345 | 0.308 | 0.380 | 0.379 | 0.320 | 0.439 | 0.399 | 0.477 | 0.511 | 7.899 | 11.870 | 7.893 | 11.291 | 0.298 |
| cosine | cosine_t0.75 | 5 | 0.638 | 0.335 | 0.303 | 0.367 | 0.303 | 0.250 | 0.361 | 0.322 | 0.525 | 0.496 | 7.869 | 12.971 | 7.846 | 9.369 | 0.275 |
| cosine | cosine_t0.80 | 5 | 0.536 | 0.289 | 0.256 | 0.320 | 0.247 | 0.197 | 0.301 | 0.265 | 0.539 | 0.427 | 7.845 | 10.464 | 7.823 | 10.438 | 0.265 |
| cosine | cosine_t0.85 | 5 | 0.381 | 0.210 | 0.175 | 0.246 | 0.170 | 0.125 | 0.218 | 0.186 | 0.553 | 0.311 | 7.842 | 12.584 | 7.826 | 12.604 | 0.290 |
| cosine | cosine_t0.90 | 5 | 0.224 | 0.122 | 0.080 | 0.161 | 0.102 | 0.064 | 0.143 | 0.115 | 0.544 | 0.180 | 7.861 | 12.430 | 7.826 | 11.052 | 0.260 |
| cosine | cosine_t0.92 | 5 | 0.159 | 0.096 | 0.055 | 0.134 | 0.063 | 0.034 | 0.097 | 0.074 | 0.603 | 0.141 | 7.887 | 10.292 | 7.857 | 11.141 | 0.259 |
| cosine | cosine_t0.95 | 5 | 0.073 | 0.047 | 0.024 | 0.073 | 0.027 | 0.009 | 0.049 | 0.034 | 0.637 | 0.069 | 7.890 | 8.607 | 7.843 | 10.258 | 0.235 |
| cosine | cosine_t0.98 | 5 | 0.002 | 0.002 | 0.000 | 0.007 | 0.000 | 0.000 | 0.000 | 0.002 | 1.000 | 0.003 | 7.892 | 8.369 | 7.842 | 10.840 | 0.241 |
| learned | learned_c0.02 | 5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 |  | 0.000 |  |  | 6.736 | 9.735 | 0.924 |
| learned | learned_c0.05 | 5 | 0.175 | 0.144 | 0.102 | 0.186 | 0.031 | 0.010 | 0.055 | 0.039 | 0.823 | 0.213 | 6.707 | 8.408 | 6.711 | 11.099 | 0.985 |
| learned | learned_c0.10 | 5 | 0.354 | 0.277 | 0.230 | 0.323 | 0.077 | 0.048 | 0.107 | 0.088 | 0.784 | 0.410 | 6.763 | 9.406 | 6.768 | 12.258 | 1.090 |

### 8e. Net time saved per query at a 3 s miss cost, by penalty per wrong answer (s)

| method | setting | saved_s_penalty_0 | saved_s_penalty_10 | saved_s_penalty_30 | saved_s_penalty_60 |
|---|---|---|---|---|---|
| cosine | cosine_t0.70 | 2.164 | -1.623 | -9.197 | -20.558 |
| cosine | cosine_t0.75 | 1.907 | -1.124 | -7.185 | -16.276 |
| cosine | cosine_t0.80 | 1.600 | -0.874 | -5.821 | -13.243 |
| cosine | cosine_t0.85 | 1.135 | -0.570 | -3.979 | -9.092 |
| cosine | cosine_t0.90 | 0.664 | -0.358 | -2.401 | -5.467 |
| cosine | cosine_t0.92 | 0.468 | -0.162 | -1.423 | -3.315 |
| cosine | cosine_t0.95 | 0.211 | -0.054 | -0.584 | -1.380 |
| cosine | cosine_t0.98 | -0.002 | -0.002 | -0.002 | -0.002 |
| learned | learned_c0.02 | -0.007 | -0.007 | -0.007 | -0.007 |
| learned | learned_c0.05 | 0.517 | 0.209 | -0.409 | -1.335 |
| learned | learned_c0.10 | 1.055 | 0.290 | -1.241 | -3.537 |

### 8f. Where wrong hits come from (best setting within 5% wrong)

| method | setting | wrong_hits | same_lookalike_family | type:financial | type:untyped | type:price |
|---|---|---|---|---|---|---|
| cosine | cosine_t0.95 | 61 | 61 | 4 | 44 | 13 |
| learned | learned_c0.05 | 71 | 71 | 0 | 63 | 8 |

![frontier_ci.png](../cache_metrics/frontier_ci.png)

![warmup.png](../cache_metrics/warmup.png)

## 9. Judge on the shortlisted scorers, canonical cache (models x precisions)
Protocol (scripts/eval_judge_canon.py): cache = canonical question of every question, queries = the paraphrases; the same (query, candidate) pairs for every model and precision. Latency = judge forward pass, batch 1 (and 5), GPU synchronized; `peak_alloc_mb` = torch peak allocated (HF only: vLLM reserves its `judge.gpu_memory_utilization` share of the card up front, 0.11 on the shared H200, whatever the model size). `pairs_per_s` = scoring throughput at batch 16 over all pairs.

| model | precision | backend | weights_mb | peak_alloc_mb | b1_p50_ms | b1_p95_ms | b1_p99_ms | b5_p50_ms | pairs_per_s | gpu_util_before_pct | auc_vs_lookalike | auc_cosine_vs_lookalike |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | hf-int8-fp16 | hf | 3397.346 | 3756.014 | 114.151 | 151.933 | 158.311 | 153.442 | 95.609 | 17.000 | 0.900 | 0.745 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | hf | 2010.080 | 2415.805 | 34.285 | 65.194 | 71.879 | 65.053 | 259.988 | 27.000 | 0.895 | 0.745 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | hf | 6171.878 | 6636.890 | 17.418 | 48.275 | 53.538 | 49.508 | 284.282 | 17.000 | 0.904 | 0.745 |
| Qwen2.5-3B-Instruct | vllm-awq-fp16 | vllm |  |  | 7.460 | 8.355 | 13.164 | 16.209 | 552.905 | 90.000 | 0.885 | 0.745 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | vllm |  |  | 7.368 | 8.018 | 8.453 | 15.397 | 865.870 | 100.000 | 0.907 | 0.745 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int4) | vllm |  |  | 7.527 | 8.602 | 13.621 | 15.767 | 562.761 | 100.000 | 0.886 | 0.745 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int8) | vllm |  |  | 7.332 | 8.711 | 13.379 | 16.211 | 539.115 | 100.000 | 0.904 | 0.745 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | vllm |  |  | 7.599 | 7.828 | 7.982 | 15.247 | 596.342 | 90.000 | 0.904 | 0.745 |
| Qwen3-0.6B | hf-int8-fp16 | hf | 751.698 | 1212.134 | 101.093 | 131.063 | 133.832 | 136.225 | 129.747 | 19.000 | 0.590 | 0.745 |
| Qwen3-0.6B | hf-nf4-fp16 | hf | 531.497 | 967.881 | 28.285 | 58.346 | 65.253 | 63.223 | 334.461 | 14.000 | 0.604 | 0.745 |
| Qwen3-0.6B | hf-none-fp16 | hf | 1192.100 | 1624.497 | 16.691 | 53.151 | 57.501 | 49.339 | 432.849 | 14.000 | 0.636 | 0.745 |
| Qwen3-0.6B | vllm-fp8-fp16 | vllm |  |  | 7.533 | 8.751 | 9.245 | 15.227 | 1439.313 | 43.000 | 0.572 | 0.745 |
| Qwen3-0.6B | vllm-none-fp16 | vllm |  |  | 6.491 | 7.311 | 7.394 | 13.614 | 1385.857 | 50.000 | 0.636 | 0.745 |
| Qwen3-1.7B | hf-int8-fp16 | hf | 2031.864 | 2468.079 | 101.408 | 134.084 | 144.622 | 138.539 | 116.185 | 19.000 | 0.756 | 0.745 |
| Qwen3-1.7B | hf-nf4-fp16 | hf | 1327.221 | 1782.606 | 30.864 | 61.218 | 72.598 | 64.000 | 302.569 | 22.000 | 0.697 | 0.745 |
| Qwen3-1.7B | hf-none-fp16 | hf | 3441.150 | 3875.726 | 16.245 | 48.195 | 51.909 | 49.516 | 335.056 | 42.000 | 0.791 | 0.745 |
| Qwen3-1.7B | vllm-fp8-fp16 | vllm |  |  | 7.440 | 8.224 | 8.897 | 15.454 | 1047.297 | 100.000 | 0.752 | 0.745 |
| Qwen3-1.7B | vllm-none-fp16 | vllm |  |  | 6.637 | 7.168 | 7.252 | 13.317 | 946.819 | 100.000 | 0.790 | 0.745 |
| Qwen3-4B | hf-int8-fp16 | hf | 4411.621 | 4901.300 | 124.996 | 153.998 | 166.831 | 165.347 | 85.314 | 19.000 | 0.909 | 0.745 |
| Qwen3-4B | hf-nf4-fp16 | hf | 2594.963 | 3161.161 | 40.439 | 70.008 | 75.226 | 73.532 | 184.530 | 29.000 | 0.894 | 0.745 |
| Qwen3-4B | hf-none-fp16 | hf | 8044.937 | 8581.368 | 20.656 | 54.500 | 62.496 | 55.928 | 198.612 | 14.000 | 0.905 | 0.745 |
| Qwen3-4B | vllm-awq-fp16 | vllm |  |  | 9.374 | 9.839 | 9.939 | 17.022 | 418.780 | 86.000 | 0.903 | 0.745 |
| Qwen3-4B | vllm-fp8-fp16 | vllm |  |  | 7.936 | 8.632 | 8.938 | 16.077 | 648.395 | 92.000 | 0.905 | 0.745 |
| Qwen3-4B | vllm-none-fp16 | vllm |  |  | 7.450 | 8.131 | 8.562 | 15.843 | 451.572 | 95.000 | 0.906 | 0.745 |
| Qwen3-8B | hf-int8-fp16 | hf | 9435.704 | 9978.815 | 120.062 | 161.162 | 166.885 | 164.506 | 71.743 | 22.000 | 0.944 | 0.745 |
| Qwen3-8B | hf-nf4-fp16 | hf | 5962.820 | 6555.163 | 37.922 | 70.831 | 82.045 | 74.006 | 128.177 | 34.000 | 0.939 | 0.745 |
| Qwen3-8B | hf-none-fp16 | hf | 16381.471 | 16860.943 | 21.306 | 51.889 | 59.710 | 64.817 | 138.785 | 35.000 | 0.948 | 0.745 |
| Qwen3-8B | vllm-awq-fp16 | vllm |  |  | 11.826 | 12.370 | 13.558 | 18.536 | 240.818 | 100.000 | 0.939 | 0.745 |
| Qwen3-8B | vllm-fp8-fp16 | vllm |  |  | 9.373 | 10.158 | 10.385 | 16.744 | 404.797 | 79.000 | 0.948 | 0.745 |

Held-out correct / wrong share of all queries, thresholds picked on the other look-alike families:

| model | precision | scorer | with | correct@1% | wrong@1% | calls@1% | correct@2% | wrong@2% | calls@2% | correct@5% | wrong@5% | calls@5% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | hf-int8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | cosine+slots | scorer_plus_judge | 0.453 | 0.019 | 0.576 | 0.521 | 0.026 | 0.331 | 0.707 | 0.051 | 0.135 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | learned LR+slots | scorer_plus_judge | 0.444 | 0.023 | 1.090 | 0.540 | 0.029 | 0.720 | 0.691 | 0.048 | 0.408 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | learned dense-only | scorer_plus_judge | 0.447 | 0.019 | 1.051 | 0.460 | 0.029 | 0.981 | 0.678 | 0.051 | 0.675 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | cosine+slots | scorer_plus_judge | 0.453 | 0.026 | 0.614 | 0.511 | 0.029 | 0.222 | 0.711 | 0.051 | 0.135 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | learned LR+slots | scorer_plus_judge | 0.437 | 0.026 | 1.096 | 0.531 | 0.029 | 0.743 | 0.698 | 0.048 | 0.408 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | learned dense-only | scorer_plus_judge | 0.421 | 0.023 | 0.961 | 0.460 | 0.032 | 0.990 | 0.675 | 0.051 | 0.273 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | cosine+slots | scorer_plus_judge | 0.434 | 0.019 | 0.656 | 0.527 | 0.026 | 0.370 | 0.714 | 0.051 | 0.135 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | learned LR+slots | scorer_plus_judge | 0.424 | 0.019 | 1.090 | 0.527 | 0.026 | 0.720 | 0.691 | 0.048 | 0.408 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | learned dense-only | scorer_plus_judge | 0.447 | 0.010 | 0.678 | 0.463 | 0.019 | 0.630 | 0.682 | 0.051 | 0.273 |
| Qwen2.5-3B-Instruct | vllm-awq-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-awq-fp16 | cosine+slots | scorer_plus_judge | 0.376 | 0.019 | 0.659 | 0.521 | 0.023 | 0.447 | 0.704 | 0.051 | 0.125 |
| Qwen2.5-3B-Instruct | vllm-awq-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-awq-fp16 | learned LR+slots | scorer_plus_judge | 0.347 | 0.010 | 0.733 | 0.502 | 0.023 | 0.643 | 0.685 | 0.048 | 0.264 |
| Qwen2.5-3B-Instruct | vllm-awq-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-awq-fp16 | learned dense-only | scorer_plus_judge | 0.392 | 0.016 | 0.852 | 0.421 | 0.019 | 0.791 | 0.675 | 0.051 | 0.238 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | cosine+slots | scorer_plus_judge | 0.444 | 0.023 | 0.669 | 0.550 | 0.026 | 0.444 | 0.711 | 0.051 | 0.135 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | learned LR+slots | scorer_plus_judge | 0.424 | 0.019 | 1.090 | 0.534 | 0.029 | 0.720 | 0.698 | 0.048 | 0.408 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | learned dense-only | scorer_plus_judge | 0.441 | 0.019 | 1.051 | 0.463 | 0.029 | 0.981 | 0.682 | 0.051 | 0.556 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int4) | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int4) | cosine+slots | scorer_plus_judge | 0.334 | 0.016 | 0.518 | 0.489 | 0.023 | 0.322 | 0.688 | 0.051 | 0.077 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int4) | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int4) | learned LR+slots | scorer_plus_judge | 0.280 | 0.010 | 0.733 | 0.460 | 0.023 | 0.643 | 0.672 | 0.048 | 0.264 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int4) | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int4) | learned dense-only | scorer_plus_judge | 0.350 | 0.013 | 0.617 | 0.383 | 0.016 | 0.576 | 0.656 | 0.051 | 0.238 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int8) | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int8) | cosine+slots | scorer_plus_judge | 0.450 | 0.019 | 0.656 | 0.540 | 0.026 | 0.370 | 0.714 | 0.051 | 0.135 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int8) | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int8) | learned LR+slots | scorer_plus_judge | 0.431 | 0.010 | 0.768 | 0.531 | 0.026 | 0.720 | 0.691 | 0.048 | 0.408 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int8) | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int8) | learned dense-only | scorer_plus_judge | 0.447 | 0.010 | 0.678 | 0.463 | 0.019 | 0.630 | 0.682 | 0.051 | 0.273 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | cosine+slots | scorer_plus_judge | 0.434 | 0.019 | 0.656 | 0.531 | 0.026 | 0.370 | 0.714 | 0.051 | 0.135 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | learned LR+slots | scorer_plus_judge | 0.428 | 0.010 | 0.768 | 0.527 | 0.026 | 0.720 | 0.691 | 0.048 | 0.408 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | learned dense-only | scorer_plus_judge | 0.447 | 0.010 | 0.678 | 0.463 | 0.019 | 0.630 | 0.682 | 0.051 | 0.273 |
| Qwen3-0.6B | hf-int8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-0.6B | hf-int8-fp16 | cosine+slots | scorer_plus_judge | 0.334 | 0.019 | 0.125 | 0.537 | 0.032 | 0.305 | 0.720 | 0.055 | 0.151 |
| Qwen3-0.6B | hf-int8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-0.6B | hf-int8-fp16 | learned LR+slots | scorer_plus_judge | 0.293 | 0.013 | 0.151 | 0.463 | 0.026 | 0.251 | 0.675 | 0.058 | 0.196 |
| Qwen3-0.6B | hf-int8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-0.6B | hf-int8-fp16 | learned dense-only | scorer_plus_judge | 0.334 | 0.019 | 0.048 | 0.450 | 0.029 | 0.196 | 0.640 | 0.051 | 0.283 |
| Qwen3-0.6B | hf-nf4-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-0.6B | hf-nf4-fp16 | cosine+slots | scorer_plus_judge | 0.402 | 0.023 | 0.167 | 0.543 | 0.029 | 0.334 | 0.691 | 0.058 | 0.103 |
| Qwen3-0.6B | hf-nf4-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-0.6B | hf-nf4-fp16 | learned LR+slots | scorer_plus_judge | 0.379 | 0.016 | 0.296 | 0.521 | 0.032 | 0.277 | 0.685 | 0.058 | 0.299 |
| Qwen3-0.6B | hf-nf4-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-0.6B | hf-nf4-fp16 | learned dense-only | scorer_plus_judge | 0.312 | 0.016 | 0.013 | 0.395 | 0.029 | 0.138 | 0.646 | 0.055 | 0.039 |
| Qwen3-0.6B | hf-none-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-0.6B | hf-none-fp16 | cosine+slots | scorer_plus_judge | 0.389 | 0.023 | 0.270 | 0.466 | 0.026 | 0.055 | 0.727 | 0.048 | 0.299 |
| Qwen3-0.6B | hf-none-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-0.6B | hf-none-fp16 | learned LR+slots | scorer_plus_judge | 0.260 | 0.016 | 0.286 | 0.447 | 0.026 | 0.395 | 0.704 | 0.051 | 0.212 |
| Qwen3-0.6B | hf-none-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-0.6B | hf-none-fp16 | learned dense-only | scorer_plus_judge | 0.373 | 0.013 | 0.277 | 0.437 | 0.035 | 0.347 | 0.650 | 0.055 | 0.010 |
| Qwen3-0.6B | vllm-fp8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-0.6B | vllm-fp8-fp16 | cosine+slots | scorer_plus_judge | 0.389 | 0.026 | 0.514 | 0.556 | 0.032 | 0.309 | 0.714 | 0.058 | 0.248 |
| Qwen3-0.6B | vllm-fp8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-0.6B | vllm-fp8-fp16 | learned LR+slots | scorer_plus_judge | 0.318 | 0.013 | 0.215 | 0.444 | 0.023 | 0.354 | 0.707 | 0.058 | 0.257 |
| Qwen3-0.6B | vllm-fp8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-0.6B | vllm-fp8-fp16 | learned dense-only | scorer_plus_judge | 0.373 | 0.026 | 0.450 | 0.418 | 0.029 | 0.428 | 0.662 | 0.058 | 0.212 |
| Qwen3-0.6B | vllm-none-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-0.6B | vllm-none-fp16 | cosine+slots | scorer_plus_judge | 0.386 | 0.023 | 0.270 | 0.466 | 0.026 | 0.055 | 0.720 | 0.048 | 0.222 |
| Qwen3-0.6B | vllm-none-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-0.6B | vllm-none-fp16 | learned LR+slots | scorer_plus_judge | 0.257 | 0.016 | 0.286 | 0.447 | 0.026 | 0.395 | 0.711 | 0.048 | 0.209 |
| Qwen3-0.6B | vllm-none-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-0.6B | vllm-none-fp16 | learned dense-only | scorer_plus_judge | 0.373 | 0.019 | 0.228 | 0.453 | 0.029 | 0.469 | 0.678 | 0.058 | 0.141 |
| Qwen3-1.7B | hf-int8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-1.7B | hf-int8-fp16 | cosine+slots | scorer_plus_judge | 0.386 | 0.019 | 0.588 | 0.511 | 0.026 | 0.225 | 0.711 | 0.051 | 0.215 |
| Qwen3-1.7B | hf-int8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-1.7B | hf-int8-fp16 | learned LR+slots | scorer_plus_judge | 0.347 | 0.016 | 1.096 | 0.479 | 0.019 | 0.556 | 0.669 | 0.051 | 0.328 |
| Qwen3-1.7B | hf-int8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-1.7B | hf-int8-fp16 | learned dense-only | scorer_plus_judge | 0.386 | 0.013 | 0.994 | 0.412 | 0.026 | 1.592 | 0.666 | 0.051 | 0.540 |
| Qwen3-1.7B | hf-nf4-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-1.7B | hf-nf4-fp16 | cosine+slots | scorer_plus_judge | 0.424 | 0.029 | 0.469 | 0.521 | 0.032 | 0.325 | 0.720 | 0.051 | 0.232 |
| Qwen3-1.7B | hf-nf4-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-1.7B | hf-nf4-fp16 | learned LR+slots | scorer_plus_judge | 0.473 | 0.023 | 0.762 | 0.527 | 0.026 | 0.563 | 0.691 | 0.058 | 0.257 |
| Qwen3-1.7B | hf-nf4-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-1.7B | hf-nf4-fp16 | learned dense-only | scorer_plus_judge | 0.428 | 0.023 | 0.656 | 0.489 | 0.035 | 0.592 | 0.662 | 0.055 | 0.228 |
| Qwen3-1.7B | hf-none-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-1.7B | hf-none-fp16 | cosine+slots | scorer_plus_judge | 0.424 | 0.019 | 0.588 | 0.511 | 0.026 | 0.495 | 0.723 | 0.051 | 0.257 |
| Qwen3-1.7B | hf-none-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-1.7B | hf-none-fp16 | learned LR+slots | scorer_plus_judge | 0.405 | 0.013 | 0.775 | 0.524 | 0.019 | 0.556 | 0.688 | 0.051 | 0.328 |
| Qwen3-1.7B | hf-none-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-1.7B | hf-none-fp16 | learned dense-only | scorer_plus_judge | 0.428 | 0.010 | 0.701 | 0.447 | 0.029 | 1.032 | 0.678 | 0.055 | 0.415 |
| Qwen3-1.7B | vllm-fp8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-1.7B | vllm-fp8-fp16 | cosine+slots | scorer_plus_judge | 0.379 | 0.023 | 0.730 | 0.498 | 0.026 | 0.225 | 0.707 | 0.051 | 0.215 |
| Qwen3-1.7B | vllm-fp8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-1.7B | vllm-fp8-fp16 | learned LR+slots | scorer_plus_judge | 0.338 | 0.016 | 1.096 | 0.469 | 0.019 | 0.556 | 0.669 | 0.051 | 0.328 |
| Qwen3-1.7B | vllm-fp8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-1.7B | vllm-fp8-fp16 | learned dense-only | scorer_plus_judge | 0.383 | 0.013 | 0.711 | 0.399 | 0.026 | 1.032 | 0.656 | 0.055 | 0.415 |
| Qwen3-1.7B | vllm-none-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-1.7B | vllm-none-fp16 | cosine+slots | scorer_plus_judge | 0.424 | 0.019 | 0.588 | 0.511 | 0.026 | 0.495 | 0.723 | 0.051 | 0.257 |
| Qwen3-1.7B | vllm-none-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-1.7B | vllm-none-fp16 | learned LR+slots | scorer_plus_judge | 0.405 | 0.013 | 0.775 | 0.524 | 0.019 | 0.556 | 0.688 | 0.051 | 0.328 |
| Qwen3-1.7B | vllm-none-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-1.7B | vllm-none-fp16 | learned dense-only | scorer_plus_judge | 0.428 | 0.010 | 0.701 | 0.447 | 0.029 | 1.032 | 0.678 | 0.055 | 0.415 |
| Qwen3-4B | hf-int8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-4B | hf-int8-fp16 | cosine+slots | scorer_plus_judge | 0.563 | 0.016 | 1.116 | 0.601 | 0.029 | 0.894 | 0.740 | 0.051 | 0.244 |
| Qwen3-4B | hf-int8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-4B | hf-int8-fp16 | learned LR+slots | scorer_plus_judge | 0.576 | 0.023 | 1.206 | 0.621 | 0.026 | 0.762 | 0.730 | 0.048 | 0.408 |
| Qwen3-4B | hf-int8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-4B | hf-int8-fp16 | learned dense-only | scorer_plus_judge | 0.559 | 0.016 | 2.164 | 0.608 | 0.019 | 1.916 | 0.698 | 0.051 | 0.826 |
| Qwen3-4B | hf-nf4-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-4B | hf-nf4-fp16 | cosine+slots | scorer_plus_judge | 0.502 | 0.016 | 0.836 | 0.598 | 0.029 | 0.910 | 0.746 | 0.051 | 0.257 |
| Qwen3-4B | hf-nf4-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-4B | hf-nf4-fp16 | learned LR+slots | scorer_plus_judge | 0.576 | 0.023 | 1.170 | 0.617 | 0.019 | 0.556 | 0.730 | 0.051 | 0.293 |
| Qwen3-4B | hf-nf4-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-4B | hf-nf4-fp16 | learned dense-only | scorer_plus_judge | 0.479 | 0.023 | 0.621 | 0.592 | 0.029 | 1.302 | 0.698 | 0.045 | 0.482 |
| Qwen3-4B | hf-none-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-4B | hf-none-fp16 | cosine+slots | scorer_plus_judge | 0.592 | 0.013 | 1.386 | 0.601 | 0.023 | 1.151 | 0.740 | 0.051 | 0.354 |
| Qwen3-4B | hf-none-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-4B | hf-none-fp16 | learned LR+slots | scorer_plus_judge | 0.582 | 0.016 | 1.682 | 0.611 | 0.023 | 0.910 | 0.730 | 0.048 | 0.408 |
| Qwen3-4B | hf-none-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-4B | hf-none-fp16 | learned dense-only | scorer_plus_judge | 0.588 | 0.013 | 2.164 | 0.601 | 0.019 | 1.801 | 0.714 | 0.055 | 0.704 |
| Qwen3-4B | vllm-awq-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-4B | vllm-awq-fp16 | cosine+slots | scorer_plus_judge | 0.466 | 0.019 | 0.820 | 0.553 | 0.029 | 0.704 | 0.736 | 0.051 | 0.244 |
| Qwen3-4B | vllm-awq-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-4B | vllm-awq-fp16 | learned LR+slots | scorer_plus_judge | 0.531 | 0.016 | 1.096 | 0.592 | 0.023 | 0.743 | 0.717 | 0.048 | 0.408 |
| Qwen3-4B | vllm-awq-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-4B | vllm-awq-fp16 | learned dense-only | scorer_plus_judge | 0.479 | 0.019 | 1.228 | 0.547 | 0.023 | 1.765 | 0.698 | 0.055 | 0.704 |
| Qwen3-4B | vllm-fp8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-4B | vllm-fp8-fp16 | cosine+slots | scorer_plus_judge | 0.534 | 0.010 | 1.042 | 0.601 | 0.026 | 1.186 | 0.740 | 0.051 | 0.354 |
| Qwen3-4B | vllm-fp8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-4B | vllm-fp8-fp16 | learned LR+slots | scorer_plus_judge | 0.576 | 0.016 | 1.170 | 0.614 | 0.023 | 0.743 | 0.733 | 0.048 | 0.408 |
| Qwen3-4B | vllm-fp8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-4B | vllm-fp8-fp16 | learned dense-only | scorer_plus_judge | 0.527 | 0.019 | 0.952 | 0.608 | 0.023 | 1.801 | 0.714 | 0.055 | 0.704 |
| Qwen3-4B | vllm-none-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-4B | vllm-none-fp16 | cosine+slots | scorer_plus_judge | 0.592 | 0.013 | 1.386 | 0.601 | 0.023 | 1.151 | 0.740 | 0.051 | 0.354 |
| Qwen3-4B | vllm-none-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-4B | vllm-none-fp16 | learned LR+slots | scorer_plus_judge | 0.576 | 0.019 | 1.277 | 0.611 | 0.023 | 0.743 | 0.730 | 0.048 | 0.408 |
| Qwen3-4B | vllm-none-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-4B | vllm-none-fp16 | learned dense-only | scorer_plus_judge | 0.569 | 0.019 | 1.309 | 0.601 | 0.019 | 1.801 | 0.714 | 0.055 | 0.704 |
| Qwen3-8B | hf-int8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-8B | hf-int8-fp16 | cosine+slots | scorer_plus_judge | 0.682 | 0.016 | 1.453 | 0.691 | 0.019 | 1.122 | 0.765 | 0.048 | 0.415 |
| Qwen3-8B | hf-int8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-8B | hf-int8-fp16 | learned LR+slots | scorer_plus_judge | 0.688 | 0.013 | 1.650 | 0.701 | 0.023 | 1.158 | 0.775 | 0.048 | 0.527 |
| Qwen3-8B | hf-int8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-8B | hf-int8-fp16 | learned dense-only | scorer_plus_judge | 0.682 | 0.013 | 2.125 | 0.682 | 0.023 | 1.765 | 0.736 | 0.051 | 0.817 |
| Qwen3-8B | hf-nf4-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-8B | hf-nf4-fp16 | cosine+slots | scorer_plus_judge | 0.695 | 0.016 | 1.453 | 0.714 | 0.019 | 1.141 | 0.775 | 0.042 | 0.437 |
| Qwen3-8B | hf-nf4-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-8B | hf-nf4-fp16 | learned LR+slots | scorer_plus_judge | 0.707 | 0.013 | 1.669 | 0.701 | 0.023 | 1.135 | 0.781 | 0.048 | 0.527 |
| Qwen3-8B | hf-nf4-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-8B | hf-nf4-fp16 | learned dense-only | scorer_plus_judge | 0.688 | 0.016 | 2.125 | 0.691 | 0.023 | 1.820 | 0.740 | 0.055 | 0.817 |
| Qwen3-8B | hf-none-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-8B | hf-none-fp16 | cosine+slots | scorer_plus_judge | 0.733 | 0.016 | 1.453 | 0.740 | 0.019 | 1.141 | 0.791 | 0.042 | 0.437 |
| Qwen3-8B | hf-none-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-8B | hf-none-fp16 | learned LR+slots | scorer_plus_judge | 0.733 | 0.013 | 1.650 | 0.740 | 0.023 | 1.158 | 0.794 | 0.048 | 0.527 |
| Qwen3-8B | hf-none-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-8B | hf-none-fp16 | learned dense-only | scorer_plus_judge | 0.730 | 0.016 | 2.386 | 0.736 | 0.023 | 2.045 | 0.768 | 0.055 | 1.042 |
| Qwen3-8B | vllm-awq-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-8B | vllm-awq-fp16 | cosine+slots | scorer_plus_judge | 0.740 | 0.010 | 1.605 | 0.759 | 0.026 | 1.296 | 0.794 | 0.042 | 0.460 |
| Qwen3-8B | vllm-awq-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-8B | vllm-awq-fp16 | learned LR+slots | scorer_plus_judge | 0.740 | 0.019 | 1.219 | 0.759 | 0.026 | 1.424 | 0.797 | 0.048 | 0.527 |
| Qwen3-8B | vllm-awq-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-8B | vllm-awq-fp16 | learned dense-only | scorer_plus_judge | 0.682 | 0.019 | 0.862 | 0.736 | 0.026 | 1.206 | 0.762 | 0.051 | 0.884 |
| Qwen3-8B | vllm-fp8-fp16 | cosine+slots | scorer_alone | 0.280 | 0.016 | 0.000 | 0.469 | 0.023 | 0.000 | 0.685 | 0.051 | 0.000 |
| Qwen3-8B | vllm-fp8-fp16 | cosine+slots | scorer_plus_judge | 0.749 | 0.016 | 1.453 | 0.752 | 0.019 | 1.209 | 0.797 | 0.048 | 0.437 |
| Qwen3-8B | vllm-fp8-fp16 | learned LR+slots | scorer_alone | 0.177 | 0.010 | 0.000 | 0.402 | 0.019 | 0.000 | 0.650 | 0.048 | 0.000 |
| Qwen3-8B | vllm-fp8-fp16 | learned LR+slots | scorer_plus_judge | 0.749 | 0.013 | 1.650 | 0.756 | 0.023 | 1.141 | 0.794 | 0.048 | 0.527 |
| Qwen3-8B | vllm-fp8-fp16 | learned dense-only | scorer_alone | 0.302 | 0.013 | 0.000 | 0.341 | 0.016 | 0.000 | 0.643 | 0.051 | 0.000 |
| Qwen3-8B | vllm-fp8-fp16 | learned dense-only | scorer_plus_judge | 0.756 | 0.013 | 2.386 | 0.749 | 0.019 | 2.045 | 0.772 | 0.051 | 1.042 |

H200 vs L4, same runs (quality should agree; latency should not):

| model | precision | b1_p50_ms_h200 | b1_p50_ms_l4 | b1_p50_speedup_vs_l4 | pairs_per_s_h200 | pairs_per_s_l4 | pairs_per_s_ratio_vs_l4 | auc_vs_lookalike_h200 | auc_vs_lookalike_l4 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | hf-none-fp16 | 16.691 | 43.844 | 2.627 | 432.849 | 103.093 | 4.199 | 0.636 | 0.635 |
| Qwen3-0.6B | hf-int8-fp16 | 101.093 | 192.535 | 1.905 | 129.747 | 58.759 | 2.208 | 0.590 | 0.600 |
| Qwen3-0.6B | hf-nf4-fp16 | 28.285 | 78.296 | 2.768 | 334.461 | 117.207 | 2.854 | 0.604 | 0.604 |
| Qwen3-0.6B | vllm-none-fp16 | 6.491 | 14.187 | 2.186 | 1385.857 | 207.724 | 6.672 | 0.636 | 0.636 |
| Qwen3-0.6B | vllm-fp8-fp16 | 7.533 | 21.478 | 2.851 | 1439.313 | 276.986 | 5.196 | 0.572 | 0.584 |
| Qwen3-1.7B | hf-none-fp16 | 16.245 | 46.974 | 2.892 | 335.056 | 50.979 | 6.572 | 0.791 | 0.791 |
| Qwen3-1.7B | hf-int8-fp16 | 101.408 | 198.113 | 1.954 | 116.185 | 37.754 | 3.077 | 0.756 | 0.769 |
| Qwen3-1.7B | hf-nf4-fp16 | 30.864 | 88.999 | 2.884 | 302.569 | 55.285 | 5.473 | 0.697 | 0.697 |
| Qwen3-1.7B | vllm-none-fp16 | 6.637 | 22.684 | 3.418 | 946.819 | 92.613 | 10.223 | 0.790 | 0.790 |
| Qwen3-1.7B | vllm-fp8-fp16 | 7.440 | 23.334 | 3.136 | 1047.297 | 126.737 | 8.264 | 0.752 | 0.768 |
| Qwen3-4B | hf-none-fp16 | 20.656 | 62.661 | 3.034 | 198.612 | 24.046 | 8.260 | 0.905 | 0.905 |
| Qwen3-4B | hf-int8-fp16 | 124.996 | 256.282 | 2.050 | 85.314 | 22.755 | 3.749 | 0.909 | 0.908 |
| Qwen3-4B | hf-nf4-fp16 | 40.439 | 117.317 | 2.901 | 184.530 | 25.143 | 7.339 | 0.894 | 0.894 |
| Qwen3-4B | vllm-none-fp16 | 7.450 | 51.117 | 6.862 | 451.572 | 37.598 | 12.011 | 0.906 | 0.906 |
| Qwen3-4B | vllm-fp8-fp16 | 7.936 | 33.691 | 4.246 | 648.395 | 53.506 | 12.118 | 0.905 | 0.904 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | 17.418 | 47.897 | 2.750 | 284.282 | 35.761 | 7.950 | 0.904 | 0.904 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | 114.151 | 238.140 | 2.086 | 95.609 | 25.979 | 3.680 | 0.900 | 0.902 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | 34.285 | 98.243 | 2.865 | 259.988 | 34.651 | 7.503 | 0.895 | 0.895 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | 7.599 | 34.845 | 4.585 | 596.342 | 49.520 | 12.043 | 0.904 | 0.904 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 7.368 | 24.065 | 3.266 | 865.870 | 68.559 | 12.629 | 0.907 | 0.903 |

**Part C analysis (team scripts):** [top_settings.md](../judge_canon/summary/top_settings.md), [best_config.md](../judge_canon/summary/best_config.md), [variants.md](../judge_canon/summary/variants.md), [blend_floor.md](../judge_canon/summary/blend_floor.md), [heldout.csv](../judge_canon/summary/heldout.csv)

Held-out, cosine+slots scorer + judge (best setting picked per cap on training families, from blend and band). GPU: NVIDIA H200. TTFT = batch-1 judge call p50; added/query = judge calls per query x TTFT (sequential calls).

| cap | model rank | rank | model | judge setting | policy picked | correct % | wrong % | judge calls/query | TTFT ms | batch-5 ms | added ms/query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2% | 1 | 1 | Qwen3-8B | vLLM fp8 | blend | 86.5 | 1.9 | 2.46 | 9 | 17 | 23 |
| 2% | 1 | 2 | Qwen3-8B | HF fp16 | blend | 85.9 | 1.9 | 2.46 | 21 | 65 | 52 |
| 2% | 1 | 3 | Qwen3-8B | HF int8 | blend | 84.2 | 1.9 | 2.46 | 120 | 165 | 296 |
| 2% | 2 | 1 | Qwen3-4B | HF nf4 | blend | 75.9 | 1.9 | 2.46 | 40 | 74 | 100 |
| 2% | 2 | 2 | Qwen3-4B | vLLM fp8 | blend | 75.9 | 1.9 | 2.46 | 8 | 16 | 20 |
| 2% | 2 | 3 | Qwen3-4B | HF fp16 | blend | 75.6 | 1.9 | 2.46 | 21 | 56 | 51 |
| 5% | 1 | 1 | Qwen3-8B | vLLM fp8 | blend | 89.7 | 5.1 | 2.46 | 9 | 17 | 23 |
| 5% | 1 | 2 | Qwen3-8B | HF fp16 | blend | 88.7 | 5.8 | 2.46 | 21 | 65 | 52 |
| 5% | 1 | 3 | Qwen3-8B | HF int8 | blend | 88.7 | 5.8 | 2.46 | 120 | 165 | 296 |
| 5% | 2 | 1 | Qwen3-4B | HF fp16 | blend | 83.3 | 4.5 | 2.46 | 21 | 56 | 51 |
| 5% | 2 | 2 | Qwen3-4B | HF int8 | blend | 83.3 | 5.1 | 2.46 | 125 | 165 | 308 |
| 5% | 2 | 3 | Qwen3-4B | vLLM fp16 | blend | 83.3 | 4.5 | 2.46 | 7 | 16 | 18 |

#### Analysis (generated)

- **2% cap, model #1 (Qwen3-8B):** best is vLLM fp8 at 86.5% correct; the top 3 settings span 2.3 points = 7.0 of 311 queries. Fastest of them: vLLM fp8 at TTFT 9 ms (86.5% correct), 1.0x faster than the most accurate.
- **2% cap, model #2 (Qwen3-4B):** best is HF nf4 at 75.9% correct; the top 3 settings span 0.3 points = 1.0 of 311 queries (within noise). Fastest of them: vLLM fp8 at TTFT 8 ms (75.9% correct), 5.1x faster than the most accurate.
- **5% cap, model #1 (Qwen3-8B):** best is vLLM fp8 at 89.7% correct; the top 3 settings span 1.0 points = 3.0 of 311 queries (within noise). Fastest of them: vLLM fp8 at TTFT 9 ms (89.7% correct), 1.0x faster than the most accurate. Held-out wrong rate is above the cap for: vLLM fp8 (5.1%), HF fp16 (5.8%), HF int8 (5.8%).
- **5% cap, model #2 (Qwen3-4B):** best is HF fp16 at 83.3% correct; the top 3 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM fp16 at TTFT 7 ms (83.3% correct), 2.8x faster than the most accurate. Held-out wrong rate is above the cap for: HF int8 (5.1%).

Differences below about 3 points (about 9 queries of 311) are within noise; read the rankings as groups. Latency is from the run files on NVIDIA H200 and is not comparable across GPUs.

**Part C, AWQ / GPTQ runs:** [top_settings.md](../judge_canon/summary_quant/top_settings.md), [best_config.md](../judge_canon/summary_quant/best_config.md), [heldout.csv](../judge_canon/summary_quant/heldout.csv)

Held-out, cosine+slots scorer + judge (best setting picked per cap on training families, from blend and band). GPU: NVIDIA H200. TTFT = batch-1 judge call p50; added/query = judge calls per query x TTFT (sequential calls).

| cap | model rank | rank | model | judge setting | policy picked | correct % | wrong % | judge calls/query | TTFT ms | batch-5 ms | added ms/query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2% | 1 | 1 | Qwen3-8B-AWQ | vLLM AWQ | blend | 84.6 | 1.6 | 2.46 | 12 | 19 | 29 |
| 2% | 2 | 1 | Qwen2.5-3B-Instruct-GPTQ-Int8 | vLLM GPTQ | blend | 60.5 | 2.3 | 2.46 | 7 | 16 | 18 |
| 5% | 1 | 1 | Qwen3-8B-AWQ | vLLM AWQ | blend | 88.4 | 5.1 | 2.46 | 12 | 19 | 29 |
| 5% | 2 | 1 | Qwen2.5-3B-Instruct-GPTQ-Int8 | vLLM GPTQ | blend | 80.1 | 4.8 | 2.46 | 7 | 16 | 18 |

#### Analysis (generated)

- **2% cap, model #1 (Qwen3-8B-AWQ):** best is vLLM AWQ at 84.6% correct; the top 1 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM AWQ at TTFT 12 ms (84.6% correct), 1.0x faster than the most accurate.
- **2% cap, model #2 (Qwen2.5-3B-Instruct-GPTQ-Int8):** best is vLLM GPTQ at 60.5% correct; the top 1 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM GPTQ at TTFT 7 ms (60.5% correct), 1.0x faster than the most accurate. Held-out wrong rate is above the cap for: vLLM GPTQ (2.3%).
- **5% cap, model #1 (Qwen3-8B-AWQ):** best is vLLM AWQ at 88.4% correct; the top 1 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM AWQ at TTFT 12 ms (88.4% correct), 1.0x faster than the most accurate. Held-out wrong rate is above the cap for: vLLM AWQ (5.1%).
- **5% cap, model #2 (Qwen2.5-3B-Instruct-GPTQ-Int8):** best is vLLM GPTQ at 80.1% correct; the top 1 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM GPTQ at TTFT 7 ms (80.1% correct), 1.0x faster than the most accurate.

Differences below about 3 points (about 9 queries of 311) are within noise; read the rankings as groups. Latency is from the run files on NVIDIA H200 and is not comparable across GPUs.

![plots/curves_all_hf-int8-fp16](figures/judge_canon_plots_curves_all_hf-int8-fp16.png)

![plots/curves_all_hf-nf4-fp16](figures/judge_canon_plots_curves_all_hf-nf4-fp16.png)

![plots/curves_all_hf-none-fp16](figures/judge_canon_plots_curves_all_hf-none-fp16.png)

![plots/curves_all_vllm-fp8-fp16](figures/judge_canon_plots_curves_all_vllm-fp8-fp16.png)

![plots/curves_all_vllm-none-fp16](figures/judge_canon_plots_curves_all_vllm-none-fp16.png)

![plots/curves_hf-int8-fp16](figures/judge_canon_plots_curves_hf-int8-fp16.png)

![plots/curves_hf-nf4-fp16](figures/judge_canon_plots_curves_hf-nf4-fp16.png)

![plots/curves_hf-none-fp16](figures/judge_canon_plots_curves_hf-none-fp16.png)

![plots/curves_vllm-fp8-fp16](figures/judge_canon_plots_curves_vllm-fp8-fp16.png)

![plots/curves_vllm-none-fp16](figures/judge_canon_plots_curves_vllm-none-fp16.png)

![plots/latency](figures/judge_canon_plots_latency.png)

![plots/quant](figures/judge_canon_plots_quant.png)

![plots/top_settings_model1](figures/judge_canon_plots_top_settings_model1.png)

![plots/top_settings_model2](figures/judge_canon_plots_top_settings_model2.png)

![plots/ttft](figures/judge_canon_plots_ttft.png)

![plots/variants](figures/judge_canon_plots_variants.png)

![plots_quant/curves_all_vllm-awq-fp16](figures/plots_quant_curves_all_vllm-awq-fp16.png)

![plots_quant/curves_all_vllm-gptq-fp16](figures/plots_quant_curves_all_vllm-gptq-fp16.png)

![plots_quant/curves_vllm-awq-fp16](figures/plots_quant_curves_vllm-awq-fp16.png)

![plots_quant/curves_vllm-gptq-fp16](figures/plots_quant_curves_vllm-gptq-fp16.png)

![plots_quant/latency](figures/plots_quant_latency.png)

![plots_quant/quant](figures/plots_quant_quant.png)

![plots_quant/top_settings_model1](figures/plots_quant_top_settings_model1.png)

![plots_quant/top_settings_model2](figures/plots_quant_top_settings_model2.png)

![plots_quant/ttft](figures/plots_quant_ttft.png)

## 10. Judge quality per cosine band
Per-pair rates within a class on a stratified sample (not shares of queries; not comparable with sections 6 and 9). Same sampled pairs for every model and precision.

| model | precision | band | n_paraphrase | n_lookalike | judge_auc | cosine_auc | judge_tpr@5%fpr | cosine_tpr@5%fpr | judge_tpr@1%fpr | cosine_tpr@1%fpr | pairs_per_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | hf-int8-fp16 | cos < 0.80 | 400 | 400 | 0.531 | 0.746 | 0.107 | 0.133 | 0.060 | 0.050 | 136.342 |
| Qwen3-0.6B | hf-nf4-fp16 | cos < 0.80 | 400 | 400 | 0.602 | 0.746 | 0.150 | 0.133 | 0.040 | 0.050 | 358.166 |
| Qwen3-0.6B | hf-none-fp16 | cos < 0.80 | 400 | 400 | 0.577 | 0.746 | 0.152 | 0.133 | 0.072 | 0.050 | 472.301 |
| Qwen3-0.6B | vllm-fp8-fp16 | cos < 0.80 | 400 | 400 | 0.551 | 0.746 | 0.113 | 0.133 | 0.022 | 0.050 | 1411.833 |
| Qwen3-0.6B | vllm-none-fp16 | cos < 0.80 | 400 | 400 | 0.576 | 0.746 | 0.150 | 0.133 | 0.075 | 0.050 | 1422.081 |
| Qwen3-1.7B | hf-int8-fp16 | cos < 0.80 | 400 | 400 | 0.659 | 0.746 | 0.285 | 0.133 | 0.122 | 0.050 | 117.724 |
| Qwen3-1.7B | hf-nf4-fp16 | cos < 0.80 | 400 | 400 | 0.620 | 0.746 | 0.215 | 0.133 | 0.122 | 0.050 | 327.133 |
| Qwen3-1.7B | hf-none-fp16 | cos < 0.80 | 400 | 400 | 0.700 | 0.746 | 0.343 | 0.133 | 0.152 | 0.050 | 356.714 |
| Qwen3-1.7B | vllm-fp8-fp16 | cos < 0.80 | 400 | 400 | 0.661 | 0.746 | 0.260 | 0.133 | 0.163 | 0.050 | 1059.939 |
| Qwen3-1.7B | vllm-none-fp16 | cos < 0.80 | 400 | 400 | 0.699 | 0.746 | 0.343 | 0.133 | 0.155 | 0.050 | 975.119 |
| Qwen3-4B | hf-int8-fp16 | cos < 0.80 | 400 | 400 | 0.857 | 0.746 | 0.492 | 0.133 | 0.295 | 0.050 | 86.606 |
| Qwen3-4B | hf-nf4-fp16 | cos < 0.80 | 400 | 400 | 0.839 | 0.746 | 0.450 | 0.133 | 0.240 | 0.050 | 188.881 |
| Qwen3-4B | hf-none-fp16 | cos < 0.80 | 400 | 400 | 0.860 | 0.746 | 0.520 | 0.133 | 0.253 | 0.050 | 203.046 |
| Qwen3-4B | vllm-fp8-fp16 | cos < 0.80 | 400 | 400 | 0.850 | 0.746 | 0.492 | 0.133 | 0.250 | 0.050 | 631.500 |
| Qwen3-4B | vllm-none-fp16 | cos < 0.80 | 400 | 400 | 0.860 | 0.746 | 0.520 | 0.133 | 0.255 | 0.050 | 437.178 |
| Qwen3-0.6B | hf-int8-fp16 | cos >= 0.80 | 400 | 400 | 0.659 | 0.589 | 0.212 | 0.120 | 0.115 | 0.025 | 136.342 |
| Qwen3-0.6B | hf-nf4-fp16 | cos >= 0.80 | 400 | 400 | 0.593 | 0.589 | 0.180 | 0.120 | 0.098 | 0.025 | 358.166 |
| Qwen3-0.6B | hf-none-fp16 | cos >= 0.80 | 400 | 400 | 0.710 | 0.589 | 0.307 | 0.120 | 0.175 | 0.025 | 472.301 |
| Qwen3-0.6B | vllm-fp8-fp16 | cos >= 0.80 | 400 | 400 | 0.633 | 0.589 | 0.113 | 0.120 | 0.013 | 0.025 | 1411.833 |
| Qwen3-0.6B | vllm-none-fp16 | cos >= 0.80 | 400 | 400 | 0.709 | 0.589 | 0.318 | 0.120 | 0.180 | 0.025 | 1422.081 |
| Qwen3-1.7B | hf-int8-fp16 | cos >= 0.80 | 400 | 400 | 0.809 | 0.589 | 0.527 | 0.120 | 0.297 | 0.025 | 117.724 |
| Qwen3-1.7B | hf-nf4-fp16 | cos >= 0.80 | 400 | 400 | 0.734 | 0.589 | 0.407 | 0.120 | 0.160 | 0.025 | 327.133 |
| Qwen3-1.7B | hf-none-fp16 | cos >= 0.80 | 400 | 400 | 0.831 | 0.589 | 0.570 | 0.120 | 0.310 | 0.025 | 356.714 |
| Qwen3-1.7B | vllm-fp8-fp16 | cos >= 0.80 | 400 | 400 | 0.804 | 0.589 | 0.537 | 0.120 | 0.320 | 0.025 | 1059.939 |
| Qwen3-1.7B | vllm-none-fp16 | cos >= 0.80 | 400 | 400 | 0.831 | 0.589 | 0.562 | 0.120 | 0.310 | 0.025 | 975.119 |
| Qwen3-4B | hf-int8-fp16 | cos >= 0.80 | 400 | 400 | 0.935 | 0.589 | 0.620 | 0.120 | 0.000 | 0.025 | 86.606 |
| Qwen3-4B | hf-nf4-fp16 | cos >= 0.80 | 400 | 400 | 0.919 | 0.589 | 0.583 | 0.120 | 0.000 | 0.025 | 188.881 |
| Qwen3-4B | hf-none-fp16 | cos >= 0.80 | 400 | 400 | 0.935 | 0.589 | 0.637 | 0.120 | 0.000 | 0.025 | 203.046 |
| Qwen3-4B | vllm-fp8-fp16 | cos >= 0.80 | 400 | 400 | 0.933 | 0.589 | 0.627 | 0.120 | 0.338 | 0.025 | 631.500 |
| Qwen3-4B | vllm-none-fp16 | cos >= 0.80 | 400 | 400 | 0.937 | 0.589 | 0.637 | 0.120 | 0.357 | 0.025 | 437.178 |

![bands_cosine](figures/bands_plots_bands_cosine.png)

![bands_precision](figures/bands_plots_bands_precision.png)

![bands_scores](figures/bands_plots_bands_scores.png)

![bands_size](figures/bands_plots_bands_size.png)

## 11. Warm-cache diagnostic: cosine + slots + judge
Every other phrasing is cached; `cv_correct` / `cv_wrong` use thresholds picked on other families (the honest numbers), `correct_at_cap` is in-sample. Protocol differs from sections 6 and 9.

| model | setup | verifier | correct_at_cap | cv_correct | cv_wrong | auroc | upper_bound |
|---|---|---|---|---|---|---|---|
| - | cosine | - | 0.070 |  |  |  | 0.987 |
| - | cosine+slots | - | 0.404 |  |  |  | 0.987 |
| Qwen3-4B | hf-int8 | judge | 0.876 | 0.870 | 0.057 | 0.942 | 0.987 |
| Qwen3-4B | hf-int8 | judge_a | 0.820 | 0.815 | 0.057 | 0.923 | 0.987 |
| Qwen3-4B | hf-int8 | judge_min | 0.878 | 0.867 | 0.059 | 0.954 | 0.987 |
| Qwen3-4B | hf-nf4 | judge | 0.852 | 0.844 | 0.054 | 0.940 | 0.987 |
| Qwen3-4B | hf-nf4 | judge_a | 0.811 | 0.804 | 0.057 | 0.930 | 0.987 |
| Qwen3-4B | hf-nf4 | judge_min | 0.861 | 0.839 | 0.054 | 0.950 | 0.987 |
| Qwen3-4B | hf-none | judge | 0.867 | 0.854 | 0.054 | 0.944 | 0.987 |
| Qwen3-4B | hf-none | judge_a | 0.835 | 0.828 | 0.057 | 0.925 | 0.987 |
| Qwen3-4B | hf-none | judge_min | 0.883 | 0.878 | 0.046 | 0.956 | 0.987 |
| Qwen3-4B | vllm-fp8 | judge | 0.867 | 0.861 | 0.054 | 0.941 | 0.987 |
| Qwen3-4B | vllm-fp8 | judge_a | 0.837 | 0.820 | 0.052 | 0.919 | 0.987 |
| Qwen3-4B | vllm-fp8 | judge_min | 0.876 | 0.874 | 0.052 | 0.952 | 0.987 |
| Qwen3-4B | vllm-none | judge | 0.867 | 0.846 | 0.054 | 0.944 | 0.987 |
| Qwen3-4B | vllm-none | judge_a | 0.835 | 0.828 | 0.057 | 0.932 | 0.987 |
| Qwen3-4B | vllm-none | judge_min | 0.883 | 0.876 | 0.048 | 0.956 | 0.987 |

## 12. Profiling: where the time goes
Measured on this GPU (shared card: includes interference from other jobs): `matmul_fp32_tflops` = 51.3, `matmul_bf16_tflops` = 800.6, `copy_bandwidth_gbs` = 4202.7

Per-stage latency (ms). Hit path = warm cache, one paraphrase per query, GPU synchronized; judge rows = one HF forward pass over `batch` pairs.

| stage | embed_dtype | n | p50_ms | p95_ms | p99_ms | mean_ms | batch | pairs_per_s |
|---|---|---|---|---|---|---|---|---|
| embed | fp32 | 200.000 | 7.661 | 7.767 | 9.122 | 7.731 |  |  |
| lookup | fp32 | 200.000 | 0.231 | 0.251 | 0.269 | 0.225 |  |  |
| recheck | fp32 | 103.000 | 0.019 | 0.021 | 0.021 | 0.019 |  |  |
| hit | fp32 | 103.000 | 7.911 | 7.966 | 8.536 | 7.926 |  |  |
| embed | bf16 | 200.000 | 8.867 | 9.561 | 10.060 | 8.954 |  |  |
| lookup | bf16 | 200.000 | 0.257 | 0.277 | 0.300 | 0.249 |  |  |
| recheck | bf16 | 103.000 | 0.019 | 0.021 | 0.022 | 0.019 |  |  |
| hit | bf16 | 103.000 | 9.126 | 9.583 | 10.308 | 9.197 |  |  |
| judge hf-none-fp16 |  |  | 43.789 | 51.715 | 55.832 |  | 1.000 | 22.837 |
| judge hf-none-fp16 |  |  | 52.400 | 62.128 | 62.433 |  | 4.000 | 76.336 |
| judge hf-none-fp16 |  |  | 60.233 | 74.301 | 76.297 |  | 16.000 | 265.635 |
| judge hf-none-fp16 |  |  | 131.232 | 135.105 | 135.713 |  | 64.000 | 487.685 |
| judge hf-int8-fp16 |  |  | 106.215 | 119.940 | 122.659 |  | 1.000 | 9.415 |
| judge hf-int8-fp16 |  |  | 114.598 | 117.941 | 118.126 |  | 4.000 | 34.905 |
| judge hf-int8-fp16 |  |  | 128.852 | 134.318 | 134.520 |  | 16.000 | 124.174 |
| judge hf-int8-fp16 |  |  | 258.893 | 262.666 | 263.308 |  | 64.000 | 247.206 |
| judge hf-nf4-fp16 |  |  | 33.276 | 40.639 | 43.646 |  | 1.000 | 30.052 |
| judge hf-nf4-fp16 |  |  | 34.410 | 42.276 | 45.598 |  | 4.000 | 116.246 |
| judge hf-nf4-fp16 |  |  | 38.580 | 39.048 | 39.082 |  | 16.000 | 414.720 |
| judge hf-nf4-fp16 |  |  | 108.881 | 109.797 | 109.921 |  | 64.000 | 587.796 |

Roofline points (FLOPs ~ 2 x params x tokens, bytes ~ weights read once: estimates):

| component | batch | tokens | seconds | intensity | achieved_tflops | achieved_weight_gbs |
|---|---|---|---|---|---|---|
| encoder fp32 | 1 | 31.000 | 0.009 | 15.500 | 3.995 | 257.774 |
| encoder fp32 | 8 | 218.000 | 0.014 | 109.000 | 17.479 | 160.356 |
| encoder fp32 | 32 | 705.000 | 0.024 | 352.500 | 33.188 | 94.152 |
| encoder fp32 | 128 | 2814.000 | 0.067 | 1407.000 | 47.392 | 33.683 |
| encoder bf16 | 1 | 31.000 | 0.009 | 31.000 | 4.012 | 129.435 |
| encoder bf16 | 8 | 218.000 | 0.011 | 218.000 | 23.499 | 107.796 |
| encoder bf16 | 32 | 705.000 | 0.011 | 705.000 | 72.875 | 103.368 |
| encoder bf16 | 128 | 2814.000 | 0.023 | 2814.000 | 141.224 | 50.186 |
| judge hf-none-fp16 | 1 | 169.516 | 0.044 | 169.516 | 11.952 | 70.507 |
| judge hf-none-fp16 | 4 | 678.062 | 0.052 | 678.062 | 39.952 | 58.920 |
| judge hf-none-fp16 | 16 | 2712.250 | 0.060 | 2712.250 | 139.025 | 51.258 |
| judge hf-none-fp16 | 64 | 10849.000 | 0.131 | 10848.998 | 255.238 | 23.526 |
| judge hf-int8-fp16 | 1 | 169.516 | 0.106 | 294.484 | 4.927 | 16.732 |
| judge hf-int8-fp16 | 4 | 678.062 | 0.115 | 1177.937 | 18.268 | 15.508 |
| judge hf-int8-fp16 | 16 | 2712.250 | 0.129 | 4711.749 | 64.989 | 13.793 |
| judge hf-int8-fp16 | 64 | 10849.000 | 0.259 | 18846.997 | 129.380 | 6.865 |
| judge hf-nf4-fp16 | 1 | 169.516 | 0.033 | 466.403 | 15.728 | 33.722 |
| judge hf-nf4-fp16 | 4 | 678.062 | 0.034 | 1865.612 | 60.839 | 32.611 |
| judge hf-nf4-fp16 | 16 | 2712.250 | 0.039 | 7462.448 | 217.051 | 29.086 |
| judge hf-nf4-fp16 | 64 | 10849.000 | 0.109 | 29849.792 | 307.633 | 10.306 |

![hit_path.png](figures/profile_hit_path.png)

![roofline.png](figures/profile_roofline.png)

torch.profiler traces (open in https://ui.perfetto.dev): [hit_path_embed_bf16.json](../profile/traces/hit_path_embed_bf16.json), [hit_path_embed_fp32.json](../profile/traces/hit_path_embed_fp32.json), [judge_hf-nf4-fp16_b1.json](../profile/traces/judge_hf-nf4-fp16_b1.json), [judge_hf-none-fp16_b1.json](../profile/traces/judge_hf-none-fp16_b1.json)

## 13. Baseline vs optimized (README section 4, slides 9-11)
Baseline per model = HF transformers fp16 (`hf-none-fp16`). Ratios > 1 mean better than that baseline (speedup = baseline p50 / p50; memory saving = baseline / value). Task metric = held-out correct share at <= 2% wrong, `learned LR+slots` + judge; delta in percentage points vs the baseline precision.

| model | precision | role | correct@2% | delta_pp | auc_vs_lookalike | b1_p50_ms | b1_p99_ms | pairs_per_s | peak_alloc_mb | weights_mb | speedup_p50 | throughput_x | memory_saving_x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | hf-none-fp16 | baseline | 0.527 | 0.000 | 0.904 | 17.418 | 53.538 | 284.282 | 6636.890 | 6171.878 | 1.000 | 1.000 | 1.000 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | optimized | 0.540 | 1.286 | 0.900 | 114.151 | 158.311 | 95.609 | 3756.014 | 3397.346 | 0.153 | 0.336 | 1.767 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | optimized | 0.531 | 0.322 | 0.895 | 34.285 | 71.879 | 259.988 | 2415.805 | 2010.080 | 0.508 | 0.915 | 2.747 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | optimized | 0.527 | 0.000 | 0.904 | 7.599 | 7.982 | 596.342 |  |  | 2.292 | 2.098 |  |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | optimized | 0.534 | 0.643 | 0.907 | 7.368 | 8.453 | 865.870 |  |  | 2.364 | 3.046 |  |
| Qwen2.5-3B-Instruct | vllm-awq-fp16 | optimized | 0.502 | -2.572 | 0.885 | 7.460 | 13.164 | 552.905 |  |  | 2.335 | 1.945 |  |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int4) | optimized | 0.460 | -6.752 | 0.886 | 7.527 | 13.621 | 562.761 |  |  | 2.314 | 1.980 |  |
| Qwen2.5-3B-Instruct | vllm-gptq-fp16 (GPTQ-Int8) | optimized | 0.531 | 0.322 | 0.904 | 7.332 | 13.379 | 539.115 |  |  | 2.376 | 1.896 |  |
| Qwen3-0.6B | hf-none-fp16 | baseline | 0.447 | 0.000 | 0.636 | 16.691 | 57.501 | 432.849 | 1624.497 | 1192.100 | 1.000 | 1.000 | 1.000 |
| Qwen3-0.6B | hf-int8-fp16 | optimized | 0.463 | 1.608 | 0.590 | 101.093 | 133.832 | 129.747 | 1212.134 | 751.698 | 0.165 | 0.300 | 1.340 |
| Qwen3-0.6B | hf-nf4-fp16 | optimized | 0.521 | 7.395 | 0.604 | 28.285 | 65.253 | 334.461 | 967.881 | 531.497 | 0.590 | 0.773 | 1.678 |
| Qwen3-0.6B | vllm-none-fp16 | optimized | 0.447 | 0.000 | 0.636 | 6.491 | 7.394 | 1385.857 |  |  | 2.571 | 3.202 |  |
| Qwen3-0.6B | vllm-fp8-fp16 | optimized | 0.444 | -0.322 | 0.572 | 7.533 | 9.245 | 1439.313 |  |  | 2.216 | 3.325 |  |
| Qwen3-1.7B | hf-none-fp16 | baseline | 0.524 | 0.000 | 0.791 | 16.245 | 51.909 | 335.056 | 3875.726 | 3441.150 | 1.000 | 1.000 | 1.000 |
| Qwen3-1.7B | hf-int8-fp16 | optimized | 0.479 | -4.502 | 0.756 | 101.408 | 144.622 | 116.185 | 2468.079 | 2031.864 | 0.160 | 0.347 | 1.570 |
| Qwen3-1.7B | hf-nf4-fp16 | optimized | 0.527 | 0.322 | 0.697 | 30.864 | 72.598 | 302.569 | 1782.606 | 1327.221 | 0.526 | 0.903 | 2.174 |
| Qwen3-1.7B | vllm-none-fp16 | optimized | 0.524 | 0.000 | 0.790 | 6.637 | 7.252 | 946.819 |  |  | 2.448 | 2.826 |  |
| Qwen3-1.7B | vllm-fp8-fp16 | optimized | 0.469 | -5.466 | 0.752 | 7.440 | 8.897 | 1047.297 |  |  | 2.183 | 3.126 |  |
| Qwen3-4B | hf-none-fp16 | baseline | 0.611 | 0.000 | 0.905 | 20.656 | 62.496 | 198.612 | 8581.368 | 8044.937 | 1.000 | 1.000 | 1.000 |
| Qwen3-4B | hf-int8-fp16 | optimized | 0.621 | 0.965 | 0.909 | 124.996 | 166.831 | 85.314 | 4901.300 | 4411.621 | 0.165 | 0.430 | 1.751 |
| Qwen3-4B | hf-nf4-fp16 | optimized | 0.617 | 0.643 | 0.894 | 40.439 | 75.226 | 184.530 | 3161.161 | 2594.963 | 0.511 | 0.929 | 2.715 |
| Qwen3-4B | vllm-none-fp16 | optimized | 0.611 | 0.000 | 0.906 | 7.450 | 8.562 | 451.572 |  |  | 2.773 | 2.274 |  |
| Qwen3-4B | vllm-fp8-fp16 | optimized | 0.614 | 0.322 | 0.905 | 7.936 | 8.938 | 648.395 |  |  | 2.603 | 3.265 |  |
| Qwen3-4B | vllm-awq-fp16 | optimized | 0.592 | -1.929 | 0.903 | 9.374 | 9.939 | 418.780 |  |  | 2.203 | 2.109 |  |
| Qwen3-8B | hf-none-fp16 | baseline | 0.740 | 0.000 | 0.948 | 21.306 | 59.710 | 138.785 | 16860.943 | 16381.471 | 1.000 | 1.000 | 1.000 |
| Qwen3-8B | hf-int8-fp16 | optimized | 0.701 | -3.859 | 0.944 | 120.062 | 166.885 | 71.743 | 9978.815 | 9435.704 | 0.177 | 0.517 | 1.690 |
| Qwen3-8B | hf-nf4-fp16 | optimized | 0.701 | -3.859 | 0.939 | 37.922 | 82.045 | 128.177 | 6555.163 | 5962.820 | 0.562 | 0.924 | 2.572 |
| Qwen3-8B | vllm-fp8-fp16 | optimized | 0.756 | 1.608 | 0.948 | 9.373 | 10.385 | 404.797 |  |  | 2.273 | 2.917 |  |
| Qwen3-8B | vllm-awq-fp16 | optimized | 0.759 | 1.929 | 0.939 | 11.826 | 13.558 | 240.818 |  |  | 1.802 | 1.735 |  |

![trade-off](figures/tradeoff_latency_memory_vs_correct.png)

Embedder precision on the hit path (fp32 = baseline):

| stage | bf16 | fp32 |
|---|---|---|
| embed | 8.867 | 7.661 |
| hit | 9.126 | 7.911 |
| lookup | 0.257 | 0.231 |
| recheck | 0.019 | 0.019 |

