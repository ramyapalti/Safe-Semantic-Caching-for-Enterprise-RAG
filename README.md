# HPML Final Project: SafeCache, a Safe Semantic Cache in Front of RAG

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

SafeCache sits in front of a retrieval-augmented generation (RAG) pipeline. When a new question means the same as one already answered, it returns the saved answer and skips retrieval and generation. The risk is a **wrong hit**: a question that looks similar but asks something different (another year, product or metric) receives another question's answer. Every result is therefore reported as **correct hits at a fixed budget of wrong hits** (1%, 2% or 5% of queries), together with the latency, memory and GPU cost of reaching it.

---

## Team Information

- **Team ID:** 7
- **Members:**
  - Ramyasri Palti (`<UNI>`, GitHub: [@ramya-rp3402](https://github.com/ramya-rp3402)): scorer families, LLM judge and its precision/backend sweep, blend and band policies, branch merge (`judge` branch)
  - Shubham Anil Varma (`<UNI>`, GitHub: `<@handle>`): warm-cache ablation, automatic look-alike check, cold cache, cache capacity and eviction, spot checks (`sv-main` branch)
  - `<Full Name>` (`<UNI>`, GitHub: [@starship204](https://github.com/starship204)): data pipeline, slot rules and verifiers, cosine indices, prompt variants, adapter research track (`pipeline` branch)
  - Rishabh Karmakar (`<UNI>`, GitHub: `<@handle>`): H200 runs and orchestration, profiling, report and dashboard export (`h200_testing_1512` branch)

Where every file came from: [docs/BRANCH_SUMMARY.md](docs/BRANCH_SUMMARY.md).

### Contribution Statements

*Each member writes their own statement: 2 to 4 sentences, in their own words, on what they built or measured, which files, and which workflow steps they led. Course staff ask questions about it at the presentation. The facts listed below each slot come from the commit history and are only there to help you cite your own work.*

- **Ramyasri Palti:** `<statement, written by Ramyasri>`
  - *Facts to cite:* `judge` branch; `src/safecache/{judge,scorer,m3,frames}.py`, `scripts/{eval_judge_canon,canon_heldout,eval_canon_variants,eval_canon_floor,eval_judge_bands,scorer_registry}.py`; experiments W0–W2, W4, W5; merge into `gpu-pipeline`.
- **Shubham Anil Varma:** `<statement, written by Shubham>`
  - *Facts to cite:* `sv-main` branch (15 commits as author, 8 as co-author); `scripts/{warm_ablation,cache_capacity,end_to_end,cold_cache,generate_paraphrases}.py`, `src/safecache/lookalikes.py`, `h200/`; experiments W6, C1–C3.
- **`<Full Name>` (starship204):** `<statement, written by starship204>`
  - *Facts to cite:* `pipeline` branch (7 commits as author, 8 as co-author); data ingestion (`scripts/{ingest,make_acl,make_bench,check_questions}.py`), cosine indices, slot rules (`src/safecache/verify.py`), prompt variants (`scripts/{experiments,h200_experiments}.py`), adapter track; experiment W3.
- **Rishabh Karmakar:** `<statement, written by Rishabh>`
  - *Facts to cite:* `h200_testing_1512` branch (6 commits as author, 5 as co-author); H200 runs behind `results/h200_149/` and `results/h200_part3/`, profiler traces, `logs/h200_149/`, report and dashboard export.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | [ramyapalti/Safe-Semantic-Caching-for-Enterprise-RAG](https://github.com/ramyapalti/Safe-Semantic-Caching-for-Enterprise-RAG) (public copy of the private development repository [Sentarian/Safe-Semantic-Caching-for-RAG](https://github.com/Sentarian/Safe-Semantic-Caching-for-RAG), branch `gpu-pipeline`) |
| Experiment-tracking dashboard (public) | W&B: `<https://wandb.ai/<team>/safecache-hpml>`; static export: [`results/h200_149/dashboard/index.html`](results/h200_149/dashboard/index.html) |
| Final report | [`deliverables/Team7_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team7_HPML_Final_Presentation.pptx`](deliverables/) |
| Full results report (every table) | [`results/h200_149/report/REPORT.md`](results/h200_149/report/REPORT.md) |
| Every command / experiment map / code walkthrough | [COMMANDS.md](COMMANDS.md) · [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) · [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

**Workload and system.** The project targets **inference**: the request path of a RAG question-answering service over internal market and pricing documents. A semantic cache placed in front of retrieval and generation answers a repeated question from a store of earlier answers instead of running the full pipeline. A miss costs the full RAG call (taken as 3 s per query in the time-saved numbers).

**Why it matters.** Users rephrase the same question many ways, so exact-match caching misses most repeats. Embedding similarity catches rephrasings but also matches look-alike questions that differ only in a year, product or metric, and those wrong hits return a confidently wrong answer. The project's goal is to serve more correct hits within a fixed wrong-hit budget, and to keep the extra checks cheap enough in latency and GPU memory to stay worth it on the request path.

`<Team: add one sentence naming the bottleneck you set out to address, from Section 3.>`

---

## 2. Model and Setup

- **Models:**
  - **Encoder:** BAAI/bge-m3 (568M parameters; dense, sparse and ColBERT heads), fp32 baseline.
  - **LLM judges:** Qwen3-0.6B / 1.7B / 4B / 8B and Qwen2.5-3B-Instruct. Main judge: Qwen3-4B.
  - **Learned scorer:** logistic regression over similarity and slot features (`src/safecache/scorer.py`).
- **Frameworks:** PyTorch 2.12.1, Hugging Face transformers 5.24.0, sentence-transformers 6.3.0, bitsandbytes 0.51.0 (int8/nf4), vLLM 0.34.0 (fp16/fp8/AWQ/GPTQ, separate environment), FAISS 1.16.0, scikit-learn 1.9.1. Pinned in [`requirements.txt`](requirements.txt) and [`requirements-vllm.txt`](requirements-vllm.txt).
- **Dataset** (team-built, 2.6 MB; not in this public copy, see the last point):
  - 149 canonical questions over the document corpus, each with a prepared answer and its source documents.
  - 311 paraphrases (460 phrasings in all), grouped into 74 look-alike families: questions that differ only in a detail (`miss_answers_149.jsonl`).
  - Five shuffled 460-query streams (`bench149_seed{0..4}.jsonl`).
  - **Not in this public copy.** The questions, answers and source documents come from paid market reports and e-mails, so they cannot be published. [`data/mock/`](data/mock/) has the same files, fields, sizes and structure, with every company, person and number invented ([`scripts/make_mock_data.py`](scripts/make_mock_data.py)). The results in this README were measured on the real data. In `results/` and `logs/`, every real question, answer and report line is replaced by a code such as `[Q-1a2b3c4d]` (`Q` question, `A` answer, `D` report text, `F` a slot value extracted from a question); the same string has the same code in every file, and every number is unchanged.
- **Changes from upstream:** none to the models. Everything in `src/safecache/` and `scripts/` is our own code. The judge reads P(Yes) from one forward pass instead of generating text.
- **Hardware:**
  - 1× NVIDIA H200 (shared card), driver 580.173.02, CUDA 13.0, Python 3.12.
  - Earlier sweeps ran on a GCP L4 ([`results/gcp_l4_149/`](results/gcp_l4_149/)).
  - Development and CPU replays ran on an Apple M-series laptop.

### 2.1 Request path

1. Embed the query with BGE-M3.
2. Cosine search over the cached questions; keep the **top-k** candidates (k = 3 in both baselines).
3. Checks on the candidates, depending on the setup:
   - **slot rules**: drop a candidate whose year, month, quarter, number or name differs;
   - **learned scorer**;
   - **look-alike check**;
   - **LLM judge**.
4. Access and document-version re-check, then serve the answer or miss.

A miss runs RAG and stores the new answer. The code walkthrough follows this path: [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md).

### 2.2 Protocols

**Warm cache (Baseline 1).**
- **Cache contents:** filled before any query with all 149 canonical questions.
- **Queries:** the 311 paraphrases; each has exactly one correct cached entry.
- **Held-out evaluation:**
  - The 74 look-alike families are split into 5 folds.
  - For every wrong-hit budget, each setup's settings (thresholds, blend weight, band edges) are chosen on 4 folds and scored on the 5th, rotating through all 5.
  - A family never appears in both the tuning and the scoring folds.
- **Reported numbers:** correct hits and wrong hits as % of all 311 queries, plus judge calls per query.
- **Experiments:** W0–W6 in [`configs/experiments/`](configs/experiments/).

**Cold cache (Baseline 2).**
- **Cache contents:** empty at the start. Every miss runs (simulated) RAG and stores the question with its answer, so later queries can hit it.
- **Workloads:**
  - **bench:** the five 460-query streams; every phrasing once, in shuffled order.
  - **zipf:** 5,000 queries with Zipf popularity and shifts over time. The cache may hold only 10%, 25% or 50% of the questions, with eviction (LRU, LFU, GDSF and group-aware GDSF). Scores are counted after the first 1,000 queries.
- **Where settings come from:** thresholds for the judge setups were picked on the warm cache (5% cap, or 2% for `judge4B@2%`), so the cold streams are not used to tune them. The plain-cosine baseline (C0) is a threshold sweep.
- **Spot checks:** optionally run the full RAG pipeline on a served hit, either at random (2%), when the best candidate is "sure but alone", or when the judge is unsure. This catches wrong answers at the cost of extra full calls.
- **Reported numbers:** correct and wrong hits as % of all queries, judge calls per query, % spot-checked, and time saved per query.
- **Experiments:** C0–C3.

### 2.3 Judge score, blend and band

All three decision rules are implemented in [`scripts/gate3_common.py`](scripts/gate3_common.py) and [`scripts/canon_heldout.py`](scripts/canon_heldout.py).

- **Judge score, P(Yes).**
  - The judge receives (query, cached question) in a fixed yes/no prompt and runs **one forward pass**.
  - From the last-token logits, P(Yes) = softmax over the two logits {Yes, No}: a number in [0, 1] ([`src/safecache/judge.py`](src/safecache/judge.py)).
  - No text is generated, so the judge's cost is the time to its first token.
  - The cold cache asks two prompts per candidate (is it the same question; does the cached answer answer it) and uses the **minimum** of the two P(Yes).
- **Judge alone (the usual judge rule).** Among the top-k candidates, take the one with the highest P(Yes); serve it if P(Yes) ≥ τ. The scorer is not used, and each query costs k judge calls.
- **Blend.**
  - For each candidate the scorer keeps, compute `a · P(Yes) + (1 − a) · scorer score`.
  - Serve the candidate with the highest blend if the blend is ≥ t (and, optionally, if its P(Yes) is above a floor).
  - `a` and `t` are picked per budget on the training folds.
- **Band.**
  - The scorer decides clear cases alone: best scorer score ≥ hi → serve; < lo → miss.
  - Only inside the band [lo, hi) is the judge called, on at most K candidates, with threshold τ.
  - lo, hi, τ and K are picked per budget.
- **scorer + judge.** For each budget and each training split, whichever of blend or band does better. The tables show which one won.

---

## 3. Baseline, Bottleneck and Optimizations

Where each workflow step is in this README:

| Step | Section |
| --- | --- |
| 01 Baseline | 3.1 |
| 02 Measure | 3.2 |
| 03 Bottleneck | 3.3 |
| 04 Hypotheses and 05 Optimizations | 3.4 |
| 06 Re-measure | 4 |
| 07 Correctness and quality | 8.1 |
| 08 Explain the result | 8.2 |

### 3.1 Baseline (01)

Both baselines use **plain cosine similarity over the top-3 dense BGE-M3 candidates**: no slot rules, scorer or judge, and the encoder in fp32.

**Baseline 1, warm cache** (held out, % of 311 queries, [`w0_baseline_cosine_top3.yaml`](configs/experiments/w0_baseline_cosine_top3.yaml)):

| Wrong-hit budget | Correct hits | Wrong hits | Judge calls / query |
| --- | --- | --- | --- |
| 1% | 19.9% | 1.6% | 0 |
| 2% | 29.3% | 2.9% | 0 |
| **5%** | **56.3%** | **5.1%** | 0 |

**Baseline 2, cold cache** (460-query streams, 5 seeds, [`c0_baseline_cosine_top3.yaml`](configs/experiments/c0_baseline_cosine_top3.yaml)):

| Cosine threshold | Correct hits | Wrong hits | Note |
| --- | --- | --- | --- |
| 0.87 | 18.1% | 13.8% | reference threshold used across the cold experiments |
| 0.95 | 4.7% | 2.7% | highest correct within a 5% wrong budget |
| 0.98 | 0.2% | 0.0% | highest correct within a 2% wrong budget |

The C1 runs (3 seeds) give 18.4% / 13.3% for cosine at 0.87. That is the row used in the before/after tables. Without a judge, top-3 and top-5 give identical results, because only the best candidate decides.

### 3.2 Measure (02)

**What is measured.**

| Metric | Definition | Where |
| --- | --- | --- |
| Correct hits / wrong hits | Share of all queries served with the right / a wrong cached answer, at a 1%, 2% or 5% wrong-hit budget (warm, held out) or on the streams (cold) | every experiment |
| Judge calls per query | Forward passes of the judge per query; the judge's cost on the request path | W2, W5, C1, C2 |
| Hit-path latency | Per stage: embed, cosine lookup, access re-check; p50/p95/p99 over 200 warm-cache queries | `scripts/profile_hit_path.py` |
| Judge latency and throughput | Batch-1 p50/p99 latency (= time to first token) and pairs/s at batch 1–64, per model × precision × backend | `scripts/eval_judge_canon.py`, `scripts/profile_hit_path.py` |
| GPU memory | `torch.cuda.max_memory_allocated` peak and weight size per judge precision; `nvidia-smi` every second over the whole run | `results/h200_149/profile/peaks.json`, `logs/h200_149/gpu_monitor.csv` |
| Lookup scaling | Top-5 search time vs cache size (10k–1M vectors), FAISS CPU vs torch GPU, fp32/tf32/bf16/fp16 | `scripts/bench_scaling.py` |
| Encoder throughput | BGE-M3 texts/s vs batch size and precision | `scripts/bench_scaling.py` |
| Cold live latency | Embedding, search and judge time per request on the live replay, with real judge calls | `scripts/cold_cache.py --stages timing,live` |
| Achieved FLOP/s and bandwidth | Roofline points for the encoder and the judge against measured peak matmul and copy rates | `scripts/profile_hit_path.py` |

**How it is measured.**
- Timers use `time.perf_counter` around each stage, with `torch.cuda.synchronize()` before reading the clock, so GPU work is counted. The embedder returns CPU arrays, which also waits for the GPU.
- Warm-up passes run first: 10 queries for the cold timing stage, and a warm-up batch before judge timing.
- Percentiles come from 200–300 samples per cell.
- `torch.profiler` traces are saved for one embedding and one judge forward pass per precision ([`results/h200_149/profile/traces/`](results/h200_149/profile/traces/), open in https://ui.perfetto.dev). Op tables are in `results/h200_149/profile/ops_*.txt`.
- The H200 is shared with other jobs. Each stage records GPU use before it starts, and the report subtracts it.

**Measured on the H200** (baseline configuration unless noted):

| What | Value | Source |
| --- | --- | --- |
| Hit path, encoder fp32, batch 1 (p50) | embed 7.66 ms, lookup 0.23 ms, re-check 0.02 ms, **total hit 7.91 ms** | REPORT §12 |
| Hit path, encoder bf16 (p50) | embed 8.87 ms, total hit 9.13 ms | REPORT §12 |
| Judge Qwen3-4B, HF fp16, batch 1 | p50 20.7 ms, p99 62.5 ms, 199 pairs/s, peak 8.6 GB (weights 8.0 GB) | REPORT §13 |
| Judge Qwen3-8B, HF fp16, batch 1 | p50 21.3 ms, p99 59.7 ms, 139 pairs/s, peak 16.9 GB | REPORT §13 |
| Judge Qwen2.5-1.5B, HF fp16 (profiler run), batch 1 / 64 | 43.8 ms / 131.2 ms per batch; 23 / 488 pairs/s | REPORT §12 |
| Judge calls per query (warm, cosine+slots + judge at 2%) | 1.70 | W2 |
| Cold live, Qwen3-4B HF bf16, per request (p50 / p99) | embed 6.9 / 9.6 ms; top-5 search over 100k entries 0.21 / 0.22 ms; judge per prompt 24.8 / 60.7 ms; both prompts per candidate 50.3 / 126.4 ms; peak 11.3 GB | `results/h200_part3/2026-12-15_233245_hf-bf16/timing.json` |
| Lookup, top-5, batch 1 (p50) | torch GPU: 0.15 ms (10k), 0.27 ms (100k), 1.15 ms (1M). FAISS CPU: 1.26 / 2.29 / 29.0 ms | `tables/scaling_search.csv` |
| Encoder throughput, batch 512 (fp32 / tf32) | 1,885 / 7,610 texts/s; batch 1 ≈ 123 texts/s | `tables/scaling_embed.csv` |
| Measured peaks on this card | matmul 51 TFLOP/s fp32, 801 TFLOP/s bf16; copy 4,203 GB/s | REPORT §12 |
| Achieved, batch 1 | encoder fp32 4.0 TFLOP/s; judge (1.5B) fp16 12.0 TFLOP/s, 70.5 GB/s of weights | REPORT §12 roofline |
| GPU use over the full run | mean utilization 11–32% per stage, peak memory 19.2 GB | REPORT §2 |

Figures: [hit path](results/h200_149/report/figures/profile_hit_path.png), [roofline](results/h200_149/report/figures/profile_roofline.png), [GPU timeline](results/h200_149/report/figures/gpu_timeline.png), [cold latency](results/h200_149/cold/c3_judge_precision_latency/plots/cold_latency.png).

### 3.3 Bottleneck (03)

`<Team, in your own words: the bottleneck, and the profiler evidence for it. Name it (compute, memory bandwidth, memory capacity, I/O, or the task-quality limit at a fixed wrong-hit budget) and cite the rows of 3.2 and the figures that show it.>`

### 3.4 Hypotheses and Optimizations (04, 05)

The **Target metric** column states which metric each change was designed to move. **Hypothesis** and **Predicted effect** are for the team to fill in. **Measured effect** is Qwen3-4B, warm held out, top-3 unless noted.

| # | Optimization (what changed) | Target metric | Hypothesis | Predicted effect | Measured effect |
| --- | --- | --- | --- | --- | --- |
| 1 | Slot rules on the candidates: drop a candidate whose year / month / quarter / number / name differs (`src/safecache/verify.py`) | correct hits at a fixed wrong budget; no added latency | `<team>` | `<team>` | correct @2%: 29.3 → 49.8%; @5%: 56.3 → 69.5%. Cold: wrong 13.3 → 3.6% at the same threshold (correct 18.4 → 22.4%) |
| 2 | Other scorer families: learned LR, ColBERT, sparse, cross-encoder, centred cosine (14 in all, W1) | correct hits at a fixed wrong budget | `<team>` | `<team>` | best without the judge: cosine+slots (49.8% @2%). Learned LR+slots 43.7% @2%, 65.3% @5% |
| 3 | LLM judge (Qwen3-4B) on the top-3 candidates, combined with the scorer as blend or band (W2, W5) | correct hits at a fixed wrong budget; adds judge calls | `<team>` | `<team>` | cosine+slots + judge: @1% 62.1%, @2% **75.6%**, @5% **83.3%**, 1.7 calls / query. Cold: 55.2% correct, 3.5% wrong, 0.91 calls |
| 4 | Judge serving backend and precision: HF int8 / nf4, vLLM fp16 / fp8, AWQ (W4) | judge latency, throughput, GPU memory; quality must hold | `<team>` | `<team>` | vLLM fp16: p50 20.7 → 7.5 ms (2.8×). vLLM fp8: 3.3× pairs/s. HF nf4: peak memory 8.6 → 3.2 GB (2.7× less), p50 40.4 ms. HF int8: p50 125 ms. Correct @2% within −1.9…+1.0 pp of fp16 |
| 5 | Band policy: judge only for borderline candidates (W5) | judge calls per query | `<team>` | `<team>` | calls / query 1.70 (blend) → 0.96 at 2% and 0.32 at 5%; correct 75.6 → 60.5% @2%, 83.3 → 73.6% @5% |
| 6 | Automatic look-alike check (`src/safecache/lookalikes.py`, W6) | wrong hits from look-alike families | `<team>` | `<team>` | with learned scorer, no judge: slots 30.6 → slots+fam_auto 38.7% @2%, 53.5 → 59.8% @5%. Oracle families: 83.9% / 91.5% (upper bound) |
| 7 | Spot checks in the cold cache (C2) | wrong hits served | `<team>` | `<team>` | ours: wrong 3.7 → 1.2% with "judge unsure" (15.7% of queries re-run), correct 55.5 → 42.8% (top-5) |
| 8 | Cache size limit and eviction policy, group-aware GDSF (C2) | correct hits under a memory limit | `<team>` | `<team>` | see [cold capacity plot](results/h200_149/report/figures/c1_families_judge_plots_cold_capacity.png) and REPORT §B5–B6 |
| 9 | Encoder precision bf16 / tf32, GPU lookup instead of FAISS CPU (profile, scaling) | hit-path latency, encoder throughput | `<team>` | `<team>` | bf16 hit 9.13 ms vs fp32 7.91 ms at batch 1; bf16 5.1× fp32 throughput at batch 128; tf32 4× fp32 at batch 512. GPU lookup 25× faster than FAISS CPU at 1M |
| 10 | Judge prompt variants and phrasings stored per question (W3) | correct hits at a fixed wrong budget | `<team>` | `<team>` | script provided ([`w3_prompt_variants.yaml`](configs/experiments/w3_prompt_variants.yaml)); not run on the H200 yet |

---

## 4. Results Summary (06 Re-measure)

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Warm correct hits @ 1% wrong (held out) | 19.9% (cosine) | 62.1% (cosine+slots + judge) | +42.2 pp | [w0](results/h200_149/warm/w0_baseline_cosine_top3), [w2 heldout.csv](results/h200_149/warm/w2_families_judge/top3/heldout.csv) |
| Warm correct hits @ 2% wrong (held out) | 29.3% | **75.6%** | +46.3 pp | same |
| Warm correct hits @ 5% wrong (held out) | 56.3% | **83.3%** | +27.0 pp | same |
| Cold correct / wrong hits (460-query streams) | 18.4% / 13.3% (cosine @0.87) | 55.2% / 3.5% (cosine+slots + judge) | +36.8 pp / −9.8 pp | [cold_families_judge_top3.csv](results/h200_149/report/tables/cold_families_judge_top3.csv) |
| Cold time saved per query (3 s miss) | 0.55 s | 1.61 s | 2.9× | same |
| Judge latency p50 / p99, batch 1 (Qwen3-4B) | 20.7 / 62.5 ms (HF fp16) | 7.5 / 8.6 ms (vLLM fp16) | 2.8× / 7.3× faster | [baseline_vs_optimized.csv](results/h200_149/report/tables/baseline_vs_optimized.csv) |
| Judge throughput (Qwen3-4B) | 199 pairs/s (HF fp16) | 648 pairs/s (vLLM fp8) | 3.3× | same |
| Judge peak GPU memory (Qwen3-4B) | 8.6 GB (HF fp16) | 3.2 GB (HF nf4) | 2.7× less | same |
| Judge weights in GPU memory (Qwen3-4B) | 8.0 GB (fp16) | 2.6 GB (nf4) | 3.1× less | same |
| Hit-path latency p50 (no judge) | 7.91 ms (encoder fp32) | 9.13 ms (encoder bf16) | 1.15× slower | REPORT §12 |

**Judge precision vs quality** (Qwen3-4B; held-out correct hits with `learned LR+slots` + judge; latency at batch 1):

| Precision / backend | p50 ms | p99 ms | Pairs / s | Peak memory | Correct @2% | Correct @5% |
| --- | --- | --- | --- | --- | --- | --- |
| HF fp16 (baseline) | 20.7 | 62.5 | 199 | 8.6 GB | 61.1% | 73.0% |
| HF int8 | 125.0 | 166.8 | 85 | 4.9 GB | 62.1% | 73.0% |
| HF nf4 | 40.4 | 75.2 | 185 | 3.2 GB | 61.7% | 73.0% |
| vLLM fp16 | 7.5 | 8.6 | 452 | n/a | 61.1% | 73.0% |
| vLLM fp8 | 7.9 | 8.9 | 648 | n/a | 61.4% | 73.3% |
| vLLM AWQ (Qwen3-4B-AWQ) | 9.4 | 9.9 | 419 | n/a | 59.2% | 71.7% |

All five models × every precision: REPORT §9 and §13.

**Measurement method.**
- Accuracy is deterministic given the judge scores. Every judge score is cached, so replays give identical numbers.
- Warm numbers are held out over 5 family folds.
- Cold numbers are means over 3 seeds (C1) or 5 seeds (C0).
- Latency is measured as in 3.2: GPU synchronized, warm-up first, 200–300 samples per cell.

**Headline result:** on the warm cache, cosine+slots with a Qwen3-4B judge (blend) serves **75.6%** of queries correctly at a 2% wrong-hit budget, against 29.3% for plain cosine, and **83.3% vs 56.3%** at 5%. On the cold cache it serves 55.2% correct with 3.5% wrong, against 18.4% / 13.3%. Serving the judge with vLLM cuts its batch-1 latency from 20.7 ms to 7.5 ms with the same quality.

---

## 5. Repository Structure

```
.
├── README.md  COMMANDS.md  LICENSE  pyproject.toml
├── requirements.txt          # pinned versions used for the H200 results
├── requirements-vllm.txt     # vLLM environment (separate venv)
├── configs/                  # base configs (default, local_149, h200_shared_149, gcp_*), scorer and judge settings
│   └── experiments/          # one YAML per experiment: w0–w6 (warm), c0–c3 (cold)
├── src/safecache/            # the library: cache, store, adapter, embedder, scorers, slot rules, judge, look-alikes
├── scripts/                  # one module per step: data, evaluation, sweeps, plots (python -m scripts.<name>)
├── jobs/                     # H200 orchestration (run_all.sh), report (make_report.py), dashboard (export_dashboard.py)
├── h200/                     # cold-cache job for the H200 (runs scripts/cold_cache.py)
├── data/mock/                # mock benchmark (same structure, invented content); data/processed/ has only acl.jsonl here
├── results/
│   ├── h200_149/             # warm/, cold/, judge_canon/, profile/, report/, dashboard/, embeddings/
│   ├── h200_part3/           # cold cache on the H200 (HF bf16, vLLM fp16): judge scores, timings, live replay
│   └── gcp_l4_149/           # the same sweeps on a GCP L4
├── logs/h200_149/            # run logs, stage timings, GPU monitor
├── tests/                    # 35 unit tests
├── docs/                     # branch summary, experiment map, code structure, older notes
└── deliverables/             # final report PDF and presentation
```

### 5.1 Code map

| Component | Code |
| --- | --- |
| Cache front door (lookup, store, fail closed) | [`src/safecache/cache.py`](src/safecache/cache.py), [`store.py`](src/safecache/store.py), [`adapter.py`](src/safecache/adapter.py), [`contract.py`](src/safecache/contract.py) |
| Embedding (BGE-M3 dense, sparse, ColBERT) | [`src/safecache/embed.py`](src/safecache/embed.py), [`m3.py`](src/safecache/m3.py) |
| Slot rules and verifiers | [`src/safecache/verify.py`](src/safecache/verify.py), [`slot_lexicon.py`](src/safecache/slot_lexicon.py) |
| Learned scorer | [`src/safecache/scorer.py`](src/safecache/scorer.py), [`scripts/train_scorer.py`](scripts/train_scorer.py), [`calibrate_ltt.py`](scripts/calibrate_ltt.py) |
| Scorer families registry (any family, any top-k) | [`scripts/scorer_registry.py`](scripts/scorer_registry.py), [`eval_scorers_canon.py`](scripts/eval_scorers_canon.py) |
| LLM judge (HF / vLLM, every precision) | [`src/safecache/judge.py`](src/safecache/judge.py), [`scripts/eval_judge_canon.py`](scripts/eval_judge_canon.py), [`run_canon_sweep.sh`](scripts/run_canon_sweep.sh) |
| Blend / band / floor policies | [`scripts/gate3_common.py`](scripts/gate3_common.py), [`canon_heldout.py`](scripts/canon_heldout.py), [`eval_canon_variants.py`](scripts/eval_canon_variants.py), [`eval_canon_floor.py`](scripts/eval_canon_floor.py), [`eval_judge_bands.py`](scripts/eval_judge_bands.py) |
| Look-alike check and checks ablation | [`src/safecache/lookalikes.py`](src/safecache/lookalikes.py), [`scripts/warm_ablation.py`](scripts/warm_ablation.py) |
| Cold cache: streams, capacity, eviction, spot checks, live replay | [`scripts/cold_cache.py`](scripts/cold_cache.py), [`cache_capacity.py`](scripts/cache_capacity.py), [`end_to_end.py`](scripts/end_to_end.py), [`plot_cold.py`](scripts/plot_cold.py) |
| Prompt variants, judge sizes, phrasings stored | [`scripts/h200_experiments.py`](scripts/h200_experiments.py), [`experiments.py`](scripts/experiments.py) |
| Profiling and scaling | [`scripts/profile_hit_path.py`](scripts/profile_hit_path.py), [`bench_scaling.py`](scripts/bench_scaling.py), [`bench_regimes.py`](scripts/bench_regimes.py), [`cache_metrics.py`](scripts/cache_metrics.py) |
| Data pipeline | [`scripts/ingest.py`](scripts/ingest.py), [`make_acl.py`](scripts/make_acl.py), [`make_bench.py`](scripts/make_bench.py), [`check_questions.py`](scripts/check_questions.py), [`generate_families.py`](scripts/generate_families.py), [`generate_paraphrases.py`](scripts/generate_paraphrases.py) |
| Experiment runner and configs | [`scripts/run_experiment.py`](scripts/run_experiment.py), [`configs/experiments/`](configs/experiments/) |
| Orchestration, report, dashboard | [`jobs/run_all.sh`](jobs/run_all.sh), [`jobs/make_report.py`](jobs/make_report.py), [`jobs/export_dashboard.py`](jobs/export_dashboard.py) |
| Tests | [`tests/`](tests/) |

Every script, stage by stage: [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md).

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/ramyapalti/Safe-Semantic-Caching-for-Enterprise-RAG safecache && cd safecache
uv venv .venv --python 3.12 && source .venv/bin/activate        # or: python -m venv .venv
uv pip install -r requirements.txt && uv pip install -e . --no-deps
pytest -q                                                       # 35 tests
```

**Requirements:**
- Python 3.12.
- The CPU replay needs no GPU.
- GPU runs need CUDA 12.x or later, about 11 GB of GPU memory for the Qwen3-4B judge, and about 20 GB for every sweep.
- vLLM runs in its own environment: `bash scripts/setup_judge_envs.sh`.

### 6.2 Data

The real benchmark data is not in this public copy (section 2). The mock copy in `data/mock/` (configs `configs/mock.yaml` and `configs/mock_149.yaml`) runs every CPU step; its numbers are not the reported results.

Models download from Hugging Face on first use:
- `BAAI/bge-m3` goes into `models/bge-m3`. The CPU-only run downloads it automatically.
- The Qwen judges go into `HF_HOME`.

Nothing over 100 MB is committed. The largest `torch.profiler` trace (68 MB, int8 judge) is left out; `<external link>`.

### 6.3 Baseline and Optimized Runs

```bash
python -m scripts.run_experiment configs/experiments/w0_baseline_cosine_top3.yaml --cpu-only   # Baseline 1 (warm)
python -m scripts.run_experiment configs/experiments/c0_baseline_cosine_top3.yaml --cpu-only   # Baseline 2 (cold)
python -m scripts.run_experiment configs/experiments/w2_families_judge.yaml --cpu-only         # optimized, warm
python -m scripts.run_experiment configs/experiments/c1_families_judge.yaml --cpu-only         # optimized, cold
```

`--cpu-only` replays the saved H200 embeddings and judge scores. Without it, steps marked `needs: gpu` recompute them. Any setting can be changed with `--set name=value`, for example `--set top_k=5`.

### 6.4 Evaluation

Every experiment writes its own held-out evaluation tables. `python jobs/make_report.py --res results/h200_149 --logs logs/h200_149` rebuilds [`REPORT.md`](results/h200_149/report/REPORT.md) and every table in `report/tables/`.

### 6.5 Profiling

```bash
python -m scripts.profile_hit_path --config configs/h200_shared_149.yaml --device cuda --out results/<gpu>/profile
python -m scripts.bench_scaling --config configs/h200_shared_149.yaml
# traces: results/<gpu>/profile/traces/*.json, open in https://ui.perfetto.dev
```

### 6.6 Quickstart: Headline Result

The reported numbers come from the real benchmark, which this public copy does not include (section 2). Its summary tables are committed: `head -15 results/h200_149/report/REPORT.md` shows the headline numbers. The full CPU replay that re-creates them from the saved judge scores (`CPU_ONLY=1 bash jobs/run_all.sh`) needs the real questions, so it runs only in the private repository.

On the mock data the same code runs on a CPU in about 2 minutes, plus a one-time 2.3 GB model download:

```bash
python -m scripts.eval_scorers_canon --config configs/mock_149.yaml --device cpu --scorers cosine --top-k 3 --ce none --out results/mock_149/w0   # Baseline 1 (warm)
python -m scripts.eval_scorers_canon --config configs/mock_149.yaml --device cpu --scorers all --top-k 5 --ce none --out results/mock_149/w1    # scorer families
python -m scripts.plot_scorers --dir results/mock_149/w1
python -m scripts.run_baselines --config configs/mock_149.yaml --store torch --seeds 0 --thresholds 0.90 0.95 --workers 1                      # Baseline 2 (cold)
```

The mock numbers differ from the reported ones, because the data is invented. `--store torch` avoids a FAISS/PyTorch OpenMP hang seen on macOS.

Full GPU run on the H200 (about 1.5 hours): `bash jobs/setup_server.sh && bash jobs/run_all.sh`; cold cache on the GPU: `bash h200/run_all.sh`. All commands: [COMMANDS.md](COMMANDS.md).

**Checkpoints:** not needed. The only trained model is the learned scorer (35 KB of JSON), committed in [`configs/scorers/`](configs/scorers/).

---

## 7. Experiment Tracking

- **Dashboard:** `<public W&B project URL>`.
- **Static export:** [`results/h200_149/dashboard/index.html`](results/h200_149/dashboard/index.html), with `runs.csv` and `runs.json`. It is a single self-contained page.
- **Platform:** Weights & Biases, plus the static export.
- **Run tags:**
  - `baseline`: plain cosine, HF fp16 judge, fp32 encoder. Everything else is `optimized`.
  - `warm` / `cold`.
  - The component: `scorer-family`, `judge`, `spot-checks`, `embedder`, `cache-policy`.
- **What is logged:** each run has its configuration and metrics. GPU memory, utilization and power over the H200 run are logged as a system run.
- **Rebuild or upload:** `python jobs/export_dashboard.py --res results/h200_149 --logs logs/h200_149 [--wandb safecache-hpml --entity <team>]`. Then set the W&B project to public.

---

## 8. Correctness, Trade-offs and Observations

### 8.1 Correctness and quality check (07)

- **The task metric is the correctness check.**
  - Every served hit is compared with the prepared answer of the query's own question, and wrong hits are capped by the budget.
  - Settings are picked on training folds and reported on held-out folds (warm), or fixed in advance and scored on fresh streams (cold).
- **Quantized and vLLM judges vs the HF fp16 judge, on the same pairs:**
  - correct @2% within −1.9…+1.0 pp for Qwen3-4B;
  - AUC against look-alikes 0.894–0.909 vs 0.905 (REPORT §9, §13).
- **CPU replay vs GPU.**
  - The H200 judge scores replay to the same tables on a CPU (in the private repository: the replay needs the real questions).
  - Fresh laptop scores agree with the H200 scores: Spearman 0.997, mean |ΔP(Yes)| 0.001 (`results/h200_part3/*/agreement.json`).
  - A fresh clone of the private repository with `CPU_ONLY=1` reproduces all 11 summary tables exactly.
- **H200 vs L4.** Same scorer, same 149 questions: correct@2% agrees, and latency differs as expected (REPORT §6 and §9).
- **35 unit tests** ([`tests/`](tests/)) check that:
  - the cache fails closed;
  - the access re-check blocks other tenants and outdated documents;
  - a verifier can only remove candidates;
  - the learned scorer rejects month look-alikes even at cosine 1;
  - the top-3 candidates are a prefix of the top-5.

### 8.2 Explain the result and trade-offs (08)

`<Team, in your own words, 3 to 6 bullets. Each: the measured effect, because <reason supported by the profiling in 3.2>. Then the trade-offs (quality, latency, memory, generality, effort) and what did not work, with 1 or 2 figures.>`

Measured trade-offs to draw on (facts only, from the tables above):
- **Judge calls vs correct hits:**
  - blend uses 1.70 calls/query for 75.6% @2%;
  - band uses 0.96 calls for 60.5% @2%;
  - judge alone uses 3.0 calls for 61.1% @2% and stays at 61.1% @5%.
- **Precision:**
  - HF int8 has 0.57× the memory of fp16 but a 6× higher p50 (125 vs 20.7 ms);
  - HF nf4 has 0.37× the memory and a 2× higher p50;
  - vLLM fp16/fp8 have a 2.6–2.8× lower p50 at the same quality;
  - AWQ is 1.9 pp lower @2%.
- **Judge size** (correct @2%, `learned LR+slots` + judge, HF fp16): Qwen3-0.6B 44.7%, 1.7B 52.4%, 4B 61.1%, 8B 74.0%. Peak memory 1.6 / 3.9 / 8.6 / 16.9 GB.
- **Spot checks (cold):** "judge unsure" cuts wrong hits 3.7 → 1.2% and correct 55.5 → 42.8%, re-running 15.7% of queries.
- **Encoder precision:** bf16 is slower than fp32 at batch 1 (9.13 vs 7.91 ms hit) and 5.1× faster in throughput at batch 128.
- **Look-alike families:** automatic detection reaches 59.8% @5% against 91.5% with the true families (W6).
- **Not run:** W3 prompt variants (script only).

Trade-off figures: [warm: latency and memory vs correct](results/h200_149/report/figures/tradeoff_latency_memory_vs_correct.png) · [cold: live per-query time](results/h200_149/cold/c3_judge_precision_latency/plots/cold_latency.png) · [cold: spot checks](results/h200_149/report/figures/c2_capacity_spotchecks_plots_cold_spotchecks.png)

![Families with and without the judge](results/h200_149/report/figures/w2_families_judge_families_judge_Qwen3-4B.png)

---

## 9. AI Use Disclosure

*Required by the HPML AI Use Policy. The same block goes in the appendix of the final report.*

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude Code (Anthropic) | Merging the team's branches into `gpu-pipeline` (moves, configs per experiment, CLI options), cleaning commit metadata | `configs/experiments/`, `scripts/run_experiment.py`, `scripts/cold_cache.py`, `scripts/plot_cold.py`, `jobs/run_all.sh` (CPU_ONLY), `jobs/make_report.py`, `jobs/export_dashboard.py` | Re-ran every config from a fresh clone and compared every table with the committed H200 numbers (identical); 35 unit tests |
| Claude Code (Anthropic) | Documentation: README structure and factual sections (setup, protocols, decision rules, measurement method, tables of numbers), COMMANDS.md, docs/CODE_STRUCTURE.md, docs/EXPERIMENTS.md | `README.md`, `COMMANDS.md`, `docs/` | Checked every number against `results/`; every link and path verified |
| `<tool>` | `<team: other uses, by each member>` | | |

The bottleneck diagnosis (3.3), hypotheses and predicted effects (3.4), the explanation of the results and trade-offs (8.2) and the contribution statements were written by the team.

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the [GPL-3.0](LICENSE) License. The course recommends MIT, Apache-2.0 or BSD, and changing it needs every member's agreement.

```bibtex
@misc{team7_2026hpml,
  title  = {SafeCache: a Safe Semantic Cache in Front of RAG},
  author = {Palti, Ramyasri and Varma, Shubham Anil and Karmakar, Rishabh and <Last, First>},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/ramyapalti/Safe-Semantic-Caching-for-Enterprise-RAG}
}
```

**Contact:** open a GitHub Issue.
