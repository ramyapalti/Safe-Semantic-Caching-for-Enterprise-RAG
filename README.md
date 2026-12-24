# HPML Final Project: SafeCache, a Safe Semantic Cache for Enterprise-RAG

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

A retrieval-augmented generation (RAG) pipeline takes seconds to answer a question, as a large language model has to read the retrieved documents and write the answer. In an enterprise, users often ask the same thing in different words ("What was Q3 revenue?", "How much did we earn in Q3?"), and each time the full cost is paid again.

SafeCache sits in front of the RAG pipeline. When a new question means the same as one already answered, it returns the saved answer in milliseconds and skips retrieval and generation.
The risk is a **wrong hit**: a question that looks similar but asks something different (another year, product or metric) receives another question's answer. Every result is therefore reported as **correct hits at a fixed budget of wrong hits** (1%, 2% or 5% of queries), together with the latency, memory and GPU cost of reaching it.

---

## Team Information

- **Team ID:** 7
- **Members:**
  - Ramyasri Palti (`rp3402`, GitHub: [@ramyapalti](https://github.com/ramyapalti)): Warm cache experiment scripts for scorer families, LLM judge and its precision/backend sweep, blend and band policies for Judge Gate
  - Shubham Anil Varma (`sv2918`, GitHub: [@shubham17varma](https://github.com/shubham17varma)): Warm-cache ablation, automatic look-alike check, cold cache baseline and optimization, cache capacity and eviction policies, spot checks and slot rules, logistic regression for similarity indices.
  - Vlad Pyltsov (`vp2517`, GitHub: [@starship204](https://github.com/starship204)): Data pipeline, question-answer extraction, slot rules and verifiers, cosine indices, prompt variants, adapter research track.
  - Rishabh Karmakar (`rck2151`, GitHub: [@rishabh-karmakar](https://github.com/rishabh-karmakar)): H200 runs and orchestration, profiling, report and dashboard export, interactive dashboard.


### Contribution Statements

- **Ramyasri Palti:** Built the warm-cache experiment scripts and plots for the scorer families, the LLM judge with its sweep over models, precisions and backends, and the blend and band policies that combine the judge with the scorer (`src/safecache/{judge,scorer,m3,frames}.py`, `scripts/{eval_judge_canon,canon_heldout,eval_canon_variants,eval_canon_floor,eval_judge_bands,scorer_registry}.py`). Led workflow steps 01 Baseline for the warm cache, 04 Hypothesis and 05 Optimize for optimizations 2 to 5 in Section 3.4, and 06 Re-measure with the held-out evaluation (experiments W0–W2, W4, W5).
- **Shubham Anil Varma:** Built the warm-cache checks ablation with the automatic look-alike check, the cold cache with its baseline, size limits, eviction policies and spot checks, and worked on the slot rules and the logistic-regression scorer (`scripts/{warm_ablation,cache_capacity,end_to_end,cold_cache,generate_paraphrases}.py`, `src/safecache/lookalikes.py`, `h200/`; `sv-main` branch, 15 commits as author, 8 as co-author). Led workflow steps 01 Baseline for the cold cache, 04 Hypothesis and 05 Optimize for optimizations 6 to 8, 06 Re-measure on the cold cache, and 07 Validate with the spot checks (experiments W6, C1–C3).
- **Vlad Pyltsov (starship204):** Created the benchmark (questions, source documents and the JSON format) and the data pipeline (`scripts/{ingest,make_acl,make_bench,check_questions}.py`), the cosine indices, the slot rules (`src/safecache/verify.py`) and the prompt variants (`scripts/{experiments,h200_experiments}.py`), and ran the slot, judge, prompt and embedding experiments, including a cross-encoder, plus the adapter research track (`pipeline` branch, 7 commits as author, 8 as co-author). Led workflow steps 01 Baseline for the benchmark and cosine retrieval, and 04 Hypothesis and 05 Optimize for the slot rules and prompt variants (optimizations 1 and 10, experiment W3).
- **Rishabh Karmakar:** Ran the experiments on the H200 and built the orchestration, the profiling with `torch.profiler` traces and a roofline (`scripts/profile_hit_path.py`), the report and dashboard export (`jobs/{run_all.sh,make_report.py,export_dashboard.py}`) and the interactive dashboard (`h200_testing_1512` branch, 6 commits as author, 5 as co-author). Led workflow steps 02 Measure, 03 Identify the bottleneck, and 06 Re-measure on the H200 (`results/h200_149/`, `results/h200_part3/`, `logs/h200_149/`).

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | [ramyapalti/Safe-Semantic-Caching-for-Enterprise-RAG](https://github.com/ramyapalti/Safe-Semantic-Caching-for-Enterprise-RAG) (public copy of the private development repository [Sentarian/Safe-Semantic-Caching-for-RAG](https://github.com/Sentarian/Safe-Semantic-Caching-for-RAG), branch `gpu-pipeline`) |
| Experiment-tracking dashboard (public) | W&B: [https://forge.coreweave.com/wandb/rck2151-columbia-university/safecache-hpml](https://forge.coreweave.com/wandb/rck2151-columbia-university/safecache-hpml); static export: [`results/h200_149/dashboard/index.html`](results/h200_149/dashboard/index.html) |
| Final report | [`deliverables/Team7_HPML_Final_Report.pdf`](deliverables/Team7_HPML_Final_Report.pdf) |
| Final presentation | [`deliverables/Team7_HPML_Final_Presentation.pptx`](deliverables/Team7_HPML_Final_Presentation.pptx) |
| Medium Blog | [`Your Semantic Cache Can't Tell February From March`](https://medium.com/@rishabh.rk1705/your-semantic-cache-cant-tell-february-from-march-7340dcead5da) |
| Demo website | [https://safe-semantic-cache.streamlit.app/](https://safe-semantic-cache.streamlit.app/) |
| Full results report (every table) | [`results/h200_149/report/REPORT.md`](results/h200_149/report/REPORT.md) |
| Every command / experiment map / code walkthrough | [COMMANDS.md](COMMANDS.md) · [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) · [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md) |


---

## 1. Problem Statement

The project targets **inference** in a RAG question-answering service over enterprise documents, where the bottleneck is the inference latency of the RAG pipeline.

Every RAG answer takes seconds, because a large language model has to read the retrieved documents and write the answer (11.4 s at the median over our 460 phrasings, [summary](results/rag_pipeline/summary.json)). Users often ask the same question in different words, and each time the full pipeline runs again on the GPU. Instead, a semantic cache in front of retrieval and generation answers a question that means the same as one answered earlier by returning the saved answer in milliseconds, without running the full pipeline.
The project's goal is to serve more correct hits within a fixed wrong-hit budget, while keeping the latency and GPU memory added by the verification checks small relative to the RAG call that each hit avoids.

---

## 2. Model and Setup

- **Models:**
  - **Encoder:** BAAI/bge-m3 (568M parameters, dense, sparse and ColBERT heads), fp32 baseline.
  - **LLM judges:** Qwen3-0.6B / 1.7B / 4B / 8B and Qwen2.5-3B-Instruct.
  - **Learned scorer:** logistic regression, 8 features (dense and centred cosine, 3 sparse-match scores, 2 slot-conflict flags, length ratio), 9 parameters (`src/safecache/scorer.py`).
- **Frameworks:** PyTorch 2.12.1, Hugging Face transformers 5.24.0, sentence-transformers 6.3.0, bitsandbytes 0.51.0 (int8/nf4), vLLM 0.34.0 (fp16/fp8/AWQ/GPTQ), FAISS 1.16.0, scikit-learn 1.9.1. Pinned in [`requirements.txt`](requirements.txt) and [`requirements-vllm.txt`](requirements-vllm.txt).
- **Dataset** (`data/processed/`, 2.6 MB, not committed; public mock copy with the same files and structure in [`data/mock/`](data/mock/)):
  - 149 canonical questions over the document corpus, each with a prepared answer and its source documents.
  - 311 paraphrases (460 phrasings in all).
  - 74 groups of questions. 49 groups are look-alike families of 2 to 6 questions that differ only in a detail (124 questions in all). The other 25 groups are single questions (`miss_answers_149.jsonl`, format in the [mock copy](data/mock/miss_answers_149.jsonl), [`families.json`](results/h200_149/hard_negatives/families.json)).
  - Five shuffled 460-query streams (`bench149_seed{0..4}.jsonl`).
  - **Note**: The raw source documents and dataset folder are not committed because they are sensitive. Instead, the repository includes [`data/mock/`](data/mock/), which has the same files and structure filled with invented data, for reviewing the format and running every script.
  - **License:** the source documents are paid fertilizer-market reports and e-mails provided by the project's industry mentor (Sentarian). They are proprietary, so neither they nor the benchmark built from them are redistributed. The mock data in `data/mock/` is invented by the team (written by [`scripts/make_mock_data.py`](scripts/make_mock_data.py)) and is released with the code under the [MIT License](LICENSE).
- **Changes from upstream:** The models and libraries are used unmodified. The RAG pipeline is untouched, as the safe cache sits before it.
- **Hardware:**
  - 1× NVIDIA H200 on a shared team node, driver 580.173.02, CUDA 13.0, Python 3.12. The preflight check of the committed run found no other process on the GPU ([preflight.log](logs/h200_149/preflight.log)).

### 2.1 Workloads and evaluation

**Warm cache.**
- **Cache contents:** filled before any query with all 149 canonical questions.
- **Queries:** the 311 paraphrases. Each has exactly one correct cached entry.
- **Held-out evaluation:**
  - The groups of questions are split into 5 folds. The 311 queries come from 70 of the 74 groups, because the other 4 groups hold only questions without a paraphrase.
  - For every wrong-hit budget, each setup's settings are chosen on 4 folds and scored on the 5th, rotating through all 5.
- **Reported numbers:** correct hits and wrong hits as % of all 311 queries, plus judge calls per query.
- **Experiments:** W0–W6 in [`configs/experiments/`](configs/experiments/).

**Cold cache.**
- **Cache contents:** empty at the start. Every miss runs RAG and stores the question with its answer. The RAG call is simulated.
- **Workloads:**
  - **bench:** the five 460-query streams. Every phrasing once, in shuffled order.
  - **zipf:** 5,000 queries in which a few questions are asked far more often than the rest, and the popular questions change three times during the run. The cache has room for only 10%, 25% or 50% of the 149 questions, so it must evict entries when full. The first 1,000 queries warm the cache up and are not scored.
- **Reported numbers:** correct and wrong hits as % of all queries, judge calls per query, % spot-checked, and time saved per query.
- **Experiments:** C0–C3.

---

## 3. Baseline, Bottleneck and Optimizations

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

We have two baselines, one for the warm cache and one for the cold cache (Section 2.1). Both embed the query with BGE-M3, take the top-3/top-5 cached questions by **plain cosine similarity** (see the note in Section 4), and serve the best one if its similarity is above a threshold. Plain cosine serves only its best candidate, so the baselines give the same results at top-3 and top-5. In every setup, a hit is served only after re-checking access rights and the document version, and a miss runs RAG and stores the new answer ([code walkthrough](docs/CODE_STRUCTURE.md)).

**Baseline 1, warm cache** ([`w0_baseline_cosine_top3.yaml`](configs/experiments/w0_baseline_cosine_top3.yaml)):

| Wrong-hit budget | Correct hits | Wrong hits | Judge calls / query |
| --- | --- | --- | --- |
| 1% | 19.9% | 1.6% | 0 |
| 2% | 29.3% | 2.9% | 0 |
| **5%** | **56.3%** | **5.1%** | 0 |

**Baseline 2, cold cache** (460-query streams, 5 seeds, [`c0_baseline_cosine_top3.yaml`](configs/experiments/c0_baseline_cosine_top3.yaml)):

| Cosine threshold | Correct hits | Wrong hits | Note |
| --- | --- | --- | --- |
| 0.87 | 18.1% | 13.8% | the threshold whose result the improved cold setups are compared against |
| 0.95 | 4.7% | 2.7% | highest correct within a 5% wrong budget |
| 0.98 | 0.2% | 0.0% | highest correct within a 2% wrong budget |

The improved cold setups ran on 3 of the 5 streams (seeds 0–2), so Section 4 compares them with cosine at 0.87 over the same 3: 18.4% correct, 13.3% wrong.

### 3.2 Measure

| Metric | Definition | Where |
| --- | --- | --- |
| Correct hits | % of all queries answered from the cache with the right answer | every experiment |
| Wrong hits | % of all queries answered from the cache with another question's answer, held to a 1%, 2% or 5% budget | every experiment |
| Judge calls per query | Forward passes of the judge per query; the judge's cost on the request path | W2, W5, C1, C2 |
| Hit-path latency | Per stage: embed, cosine lookup, access re-check; p50/p95/p99 over 200 warm-cache queries | `scripts/profile_hit_path.py` |
| Judge latency and throughput | Time to score one (query, candidate) pair at batch 1, p50/p99 (= time to first token), and throughput in pairs scored per second at batch 1–64, for each model, precision and backend | `scripts/eval_judge_canon.py`, `scripts/profile_hit_path.py` |
| GPU memory | `torch.cuda.max_memory_allocated` peak and weight size per judge precision; `nvidia-smi` every second over the whole run | `results/h200_149/profile/peaks.json`, `logs/h200_149/gpu_monitor.csv` |
| Lookup scaling | Top-5 search time vs cache size (10k–1M vectors), FAISS CPU vs torch GPU, fp32/tf32/bf16/fp16 | `scripts/bench_scaling.py` |
| Encoder throughput | BGE-M3 texts/s vs batch size and precision | `scripts/bench_scaling.py` |
| Cold live latency | Embedding, search and judge time per request on the live replay, with real judge calls | `scripts/cold_cache.py --stages timing,live` |
| Achieved FLOP/s and bandwidth | Roofline points for the encoder and the judge against measured peak matmul and copy rates | `scripts/profile_hit_path.py` |

**How it is measured.**
- Each stage is timed with `time.perf_counter`, with `torch.cuda.synchronize()` before reading the clock so GPU work is counted. Warm-up passes run before timing.
- Percentiles come from 200–300 samples per cell.
- `torch.profiler` traces for one embedding and one judge forward pass per precision are in [`results/h200_149/profile/traces/`](results/h200_149/profile/traces/) (open in https://ui.perfetto.dev); op tables in `results/h200_149/profile/ops_*.txt`.
- The H200 is on a shared team node. Each stage records the GPU memory in use before it starts, and the report subtracts it. In the committed run, no other process was on the GPU, and the memory in use at the start of every stage was 0 GB ([preflight.log](logs/h200_149/preflight.log), [gpu_by_stage.csv](results/h200_149/report/tables/gpu_by_stage.csv)).

**RAG pipeline without the cache** (460 phrasings, one at a time): end to end p50 11.4 s, p95 20.2 s, p99 27.1 s (3.6–31.8 s); first token p50 4.9 s, p95 12.5 s; about 110 words per answer ([summary.json](results/rag_pipeline/summary.json)).

**Profile of the baseline (H200):**

| What | Value | Source |
| --- | --- | --- |
| Hit path, encoder fp32, batch 1 (p50) | embed 7.66 ms, lookup 0.23 ms, re-check 0.02 ms, **total hit 7.91 ms** | [REPORT §12](results/h200_149/report/REPORT.md#12-profiling-where-the-time-goes) |
| Judge Qwen3-4B, HF fp16, batch 1 | p50 20.7 ms, p99 62.5 ms, 199 pairs/s, peak 8.6 GB (weights 8.0 GB) | [REPORT §13](results/h200_149/report/REPORT.md#13-baseline-vs-optimized-readme-section-4-slides-9-11) |
| Judge Qwen2.5-1.5B, HF fp16 (profiler run), batch 1 / 64 | 43.8 ms / 131.2 ms per batch; 23 / 488 pairs/s | [REPORT §12](results/h200_149/report/REPORT.md#12-profiling-where-the-time-goes) |
| Cold live, Qwen3-4B HF bf16, per request (p50 / p99) | embed 6.9 / 9.6 ms; top-5 search over 100k entries 0.21 / 0.22 ms; judge per prompt 24.8 / 60.7 ms; both prompts per candidate 50.3 / 126.4 ms; peak 11.3 GB | `results/h200_part3/2026-12-15_233245_hf-bf16/timing.json` |
| Lookup, top-5, batch 1 (p50) | torch GPU: 0.15 ms (10k), 0.27 ms (100k), 1.15 ms (1M) | `tables/scaling_search.csv` |
| Encoder throughput, batch 512 (fp32 / tf32) | 1,885 / 7,610 texts/s; batch 1 ≈ 123 texts/s | `tables/scaling_embed.csv` |
| Measured peaks on this card | matmul 51 TFLOP/s fp32, 801 TFLOP/s bf16; copy 4,203 GB/s | [REPORT §12](results/h200_149/report/REPORT.md#12-profiling-where-the-time-goes) |
| Achieved, batch 1 | encoder fp32 4.0 TFLOP/s; judge (1.5B) fp16 12.0 TFLOP/s, 70.5 GB/s of weights | [REPORT §12](results/h200_149/report/REPORT.md#12-profiling-where-the-time-goes) (roofline) |
| GPU use over the full run | mean utilization 11–32% per stage, peak memory 19.2 GB | [REPORT §2](results/h200_149/report/REPORT.md#2-gpu-use-over-the-run) |

Figures: [hit path](results/h200_149/report/figures/profile_hit_path.png), [roofline](results/h200_149/report/figures/profile_roofline.png), [GPU timeline](results/h200_149/report/figures/gpu_timeline.png), [cold latency](results/h200_149/cold/c3_judge_precision_latency/plots/cold_latency.png).

### 3.3 Bottleneck (03)

The bottleneck of the workload is the inference latency of the RAG pipeline. A RAG answer takes 11.4 s at the median, while a cache hit takes 7.91 ms, so every correct hit saves one full RAG call.

The bottleneck of the SafeCache baseline is answer quality at a fixed wrong-hit budget. The baseline needs very little compute, but it can answer only a few queries safely, so the task is to raise correct hits while adding as little GPU compute as possible. Plain cosine cannot tell paraphrases apart from look-alike questions, so raising the cutoff removes correct hits along with wrong ones.

**Bottleneck category** (from the profile in 3.2):
- **Cache GPU work (judge and encoder at batch 1): per-call overhead, not compute or memory bandwidth.** At batch 1 the 1.5B judge reaches 12.0 of the card's 801 TFLOP/s and 70.5 of its 4,203 GB/s, both under 2%, and the encoder in fp32 reaches 4.0 of 51 TFLOP/s. Batch 64 scores 64 times as many pairs as batch 1 in 3 times the time (131.2 vs 43.8 ms), so most of the batch-1 time is a fixed cost per call, not math or weight reads. This is why a serving engine with less overhead per call (vLLM) is the lever for latency (optimization 4), and lower precision is not.
- **Judge weights: memory capacity.** The judge's GPU memory grows with its size (peak 8.6 GB for Qwen3-4B, 16.9 GB for Qwen3-8B, fp16), and the larger judge gives more correct hits. Quantization (optimization 4) targets this.
- **Encoder at large batches: compute.** bf16 and tf32 tensor cores raise throughput 4–5× at batch 128–512 (optimization 9).

Evidence: [3.2 profile table](#32-measure), [REPORT §12](results/h200_149/report/REPORT.md#12-profiling-where-the-time-goes), [hit path](results/h200_149/report/figures/profile_hit_path.png), [roofline](results/h200_149/report/figures/profile_roofline.png), [GPU timeline](results/h200_149/report/figures/gpu_timeline.png).

### 3.4 Hypotheses and Optimizations

Optimizations 1, 2, 3, 6 and 7 target the quality bottleneck mentioned above. Optimization 3 adds the LLM judge, which raises quality but also adds GPU cost. Optimizations 4 and 5 lower the judge's cost, and optimization 9 lowers the encoder's cost.

**Measured effect** is for Qwen3-4B on the warm cache unless noted. Where the number of candidates changes a result, the result is given for top-3 and for top-5.

| # | Hypothesis | Optimization  | Target metric | Predicted effect | Measured effect |
| --- | --- | --- | --- | --- | --- |
| 1 | • Most wrong hits are look-alikes that differ in one detail (year/number/name). An exact check on these details can reject them without a model | Slot rules drop a candidate whose time period, date, number, product, company, region or price basis differs from the query (`src/safecache/verify.py`) | • correct hits at a fixed wrong budget<br>• no added latency | • Fewer wrong hits at the same threshold, so more correct hits fit in each budget<br>• No measurable added latency | • Warm: correct @2% 29.3 → 49.8% (top-3 and top-5), @5% 56.3 → 69.5% (top-3) or 69.8% (top-5)<br>• Cold: wrong 13.3 → 3.6% at the same threshold (correct 18.4 → 22.4%), the same at top-3 and top-5 |
| 2 | Cosine score barely changes when one word differs (Q3 vs Q4), but word-level signals and a cross-encoder can catch it | Other scorer families: learned LR, ColBERT, sparse term overlap, cross-encoder, centred cosine (14 scorers compared in experiment W1) | correct hits at a fixed wrong budget | More correct hits than cosine at each budget. The learned scorer that combines cosine, sparse and slot-conflict features gives the most correct hits | • Best without the judge: cosine+slots: 49.8% @2%, 69.5% (top-3) or 69.8% (top-5) @5%<br>• Learned LR+slots: 44.1% (top-3) or 43.7% (top-5) @2%, 65.3% @5% |
| 3 | An LLM that reads both questions together can judge whether they have the same meaning. Combining its P(Yes) with the scorer uses both signals | LLM judge (Qwen3-4B) on the top-3/top-5 candidates. Its P(Yes) is averaged with the scorer's score (blend) (W2) | • correct hits at a fixed wrong budget<br>• Judge calls per query  | A large gain in correct hits at every budget, at a cost of one to three judge calls per query | • Warm, cosine+slots + judge (blend): @1% 57.6%, @2% **75.6%**, @5% **83.3%** at top-3 and at top-5, with 1.70 calls / query at top-3 and 2.46 at top-5<br>• Cold, top-3: 55.2% correct, 3.5% wrong, 0.91 calls (cosine + judge without slots: 51.7% / 5.6%)<br>• Cold, top-5: 55.5% correct, 3.7% wrong, 0.99 calls (cosine + judge without slots: 52.0% / 5.7%) |
| 4 | • Lower precision stores fewer bytes per weight, which cuts GPU memory<br>• int8 and fp8 run on faster tensor cores, which should cut latency<br>• At batch 1 the judge is limited by per-call overhead, so a serving engine with less overhead cuts latency | Judge precision and serving backend: HF int8 / nf4, AWQ, vLLM fp8 / fp16 (W4) | • GPU memory<br>• judge latency<br>• throughput<br>• quality must hold | • int8 and nf4 cut memory 2–3×<br>• int8 cuts batch-1 latency by up to 2×<br>• vLLM cuts batch-1 latency several-fold<br>• Correct hits within about 2 percentage points of the fp16 judge | • HF nf4: peak memory 8.6 → 3.2 GB (2.7× less), p50 40.4 ms (2× slower than fp16)<br>• HF int8: p50 125 ms (6× slower than fp16)<br>• vLLM fp16: p50 20.7 → 7.4 ms (2.8×)<br>• vLLM fp8: 3.3× pairs/s<br>• Correct @2% from 1.9 percentage points lower to 1.0 higher than fp16, across the quantized judges (top-5, learned LR+slots + judge with the band rule)<br>• Cold: judge time per candidate (both prompts) p50 50.3 → 22.8 ms (HF bf16 → vLLM fp16) |
| 5 | The judge is needed only when the scorer is unsure | Band instead of blend: The judge is asked only when the scorer is unsure (W5) | judge calls per query | Half or fewer judge calls per query, with a small loss of correct hits | • Top-3: calls / query 1.70 (blend) → 1.17 at 1%, 0.96 at 2% and 0.32 at 5%. Correct 57.6 → 58.8% @1%, 75.6 → 60.5% @2%, 83.3 → 73.6% @5%<br>• Top-5: calls / query 2.46 (blend) → 1.39 at 1%, 1.15 at 2% and 0.35 at 5%. Correct 57.6 → 59.8% @1%, 75.6 → 60.5% @2%, 83.3 → 74.0% @5%<br>• Warm only, not run on the cold cache |
| 6 | Blocking candidates whose cached look-alikes have a different answer prevents wrong hits | Automatic look-alike check (`src/safecache/lookalikes.py`, W6) | wrong hits from look-alike families | Fewer wrong hits, so more correct hits within each budget, without a judge | • Warm, with every phrasing as a query and all other phrasings cached (460 queries, top-5, learned scorer + slots, no judge, [summary](results/h200_149/warm/w6_checks_ablation/2026-12-17_154420/summary.md)): 30.6 → 38.7% @2%, 53.5 → 59.8% @5%<br>• With the true families (upper bound): 83.9% @2%, 91.5% @5%<br>• Cold: 30.5% correct, 4.2% wrong at top-3, and 30.4% / 4.4% at top-5 (cosine+slots: 22.4% / 3.6% at both) |
| 7 | Re-running RAG on the hits the cache is least sure of catches wrong answers before they are served | Spot checks in the cold cache (C2) | wrong hits served | Fewer wrong hits, at the cost of fewer hits served, since a re-run query counts as a miss | • Cosine+slots + judge: wrong 3.7 → 1.2% with "judge unsure" spot checks (15.7% of queries re-run)<br>• Correct 55.5 → 42.8% (top-5 only) |
| 8 | When the cache is full, keeping frequently asked, costly answers, with no single answer filling the cache, saves the most | Cold cache with a size limit: it holds only 15, 37 or 74 entries (10%, 25% or 50% of the 149 questions), and an eviction policy picks the entry to drop when it is full. Group-aware GDSF is compared with LRU, LFU and others (C2) | correct hits when the cache is full | Group-aware GDSF serves more correct hits than LRU or LFU at the same capacity | • Cold (zipf workload, top-5, learned scorer + slots + look-alike check), correct (wrong) at 15 / 37 / 74 entries<br>• LRU: 33.0% (0.5%) / 51.5% (1.3%) / 65.8% (1.6%)<br>• LFU: 41.2% (0.2%) / 55.3% (2.5%) / 68.6% (2.6%)<br>• Group-aware GDSF: 42.3% (0.5%) / 55.8% (0.9%) / 68.2% (1.5%)<br>• [Plot](results/h200_149/report/figures/c2_capacity_spotchecks_plots_cold_policies_scorer_slots_family_auto.png) |
| 9 | bf16/tf32 tensor cores should speed up the encoder at large batches, where it is compute-bound. A GPU search should stay fast as the cache grows, unlike FAISS on the CPU | Encoder precision bf16 / tf32, GPU lookup instead of FAISS CPU (profile, scaling) | • hit-path latency<br>• encoder throughput | • bf16 and tf32 raise large-batch throughput several-fold, but not batch-1 latency<br>• GPU lookup stays near 1 ms at 1M entries | • bf16 hit 9.13 ms vs fp32 7.91 ms at batch 1<br>• bf16 5.1× fp32 throughput at batch 128<br>• tf32 4× fp32 at batch 512<br>• GPU lookup 25× faster than FAISS CPU at 1M |
| 10 | The judge prompt's wording, and storing several phrasings per question, change how well the judge separates look-alikes | Judge prompt variants and phrasings stored per question (W3) | correct hits at a fixed wrong budget | A few points of correct hits either way | • Config: [`w3_prompt_variants.yaml`](configs/experiments/w3_prompt_variants.yaml), which runs `scripts/h200_experiments.py`<br>• Only a small smoke test ran on the H200 (Qwen3-0.6B / 1.7B, 20 queries, [log](logs/smoke/w3.log)). The full Qwen3-4B run was not done, so no results are reported |


#### Judge score, blend and band

These rules are implemented in [`scripts/gate3_common.py`](scripts/gate3_common.py) and [`scripts/canon_heldout.py`](scripts/canon_heldout.py).

- **P(Yes)** comes from one forward pass of the judge over a yes/no prompt with the query and a cached question, as the softmax over the Yes and No logits ([`src/safecache/judge.py`](src/safecache/judge.py)). The warm cache scores each (query, candidate) pair once, in that order.
- **Cold cache checks** ask two prompts per candidate ([`scripts/cold_cache.py`](scripts/cold_cache.py)). The question prompt is scored in both orders, (query, candidate) and (candidate, query), in one batch of two, and the two scores are averaged. The answer prompt asks whether the cached answer answers the query. The cold cache uses the lower of the two scores.
- **Judge alone** serves the top-k candidate with the highest P(Yes) if it is at least τ, at k judge calls per query.
- **Blend** serves the candidate with the highest `a · P(Yes) + (1 − a) · scorer score` if it is at least t.
- **Band** lets the scorer serve scores at or above hi and reject scores below lo, and calls the judge only in between.
- **Scorer + judge** takes the better of blend and band for each budget.
- All thresholds are picked per budget on the training folds. The cold cache reuses the warm-cache thresholds (5% budget, or 2% for `judge4B@2%`).

#### Eviction and spot checks (cold cache)

- **Eviction (row 8).** When the cache is full in the zipf workload, an entry is evicted by LRU, LFU, GDSF or group-aware GDSF.
- **Spot checks (row 7).** Optionally run the full RAG pipeline on a served hit, either at random (2%), when the best candidate is "sure but alone", or when the judge is unsure. This catches wrong answers at the cost of extra full calls.

---

## 4. Results Summary

> **Top-3 and top-5.** The repo has warm and cold results for the top 3 and for the top 5 candidates per query (the `top3/` and `top5/` folders in [`warm/w2_families_judge/`](results/h200_149/warm/w2_families_judge/) and [`cold/c1_families_judge/`](results/h200_149/cold/c1_families_judge/)). This README gives both where they differ. The final report and presentation use the top 5. Plain cosine serves only its best candidate, so the cosine baselines are the same at top-3 and top-5.
>
> **Held-out and in-sample.** The warm baseline below is held-out. It gives 19.9%, 29.3% and 56.3% correct at 1%, 2% and 5% wrong. When its threshold is picked on the same queries it is scored on (in-sample), plain cosine gives 19.9%, 25.7% and 58.2% ([summary.json](results/h200_149/warm/w0_baseline_cosine_top3/summary.json)).
>
> **Cold cache in the report.** The report's cold numbers come from the live vLLM run at top-5. That run gives 55.4% correct and 3.6% wrong ([live_summary.md](results/h200_part3/2026-12-16_004827_vllm-fp16/live_summary.md)). The top-5 replay below gives 55.5% and 3.7%.

**Warm cache** (Baseline 1: plain cosine. 311 paraphrases, held out over 5 family folds. Top-3 and top-5 are both given where they differ.)

| Metric | Baseline | Optimized | Change  | Source (run or file) |
| --- | --- | --- | --- | --- |
| Correct hits @ 1% wrong | 19.9% (cosine) | 62.1% (top-3) / 63.0% (top-5) (cosine+slots + Qwen3-4B judge) | +42.2 pp / +43.1 pp | [w0](results/h200_149/warm/w0_baseline_cosine_top3), w2 [top-3](results/h200_149/warm/w2_families_judge/top3/heldout.csv), [top-5](results/h200_149/warm/w2_families_judge/top5/heldout.csv) |
| Correct hits @ 2% wrong | 29.3% | **75.6%** (top-3 and top-5) | +46.3 pp | same |
| Correct hits @ 5% wrong | 56.3% | **83.3%** (top-3 and top-5) | +27.0 pp | same |
| Correct hits @ 2% / 5% wrong, larger judge (Qwen3-8B, vLLM fp8, top-5) | 29.3% / 56.3% | **86.2% / 89.7%** | +56.9 pp / +33.4 pp | [best_config.csv](results/h200_149/judge_canon/summary/best_config.csv) |
| Judge calls per query @5% | 1.70 (top-3) / 2.46 (top-5), blend | 0.32 (top-3) / 0.35 (top-5), band | 5.4× / 7.0× fewer, correct 83.3 → 73.6% (top-3) / 74.0% (top-5) | w2 [top-3](results/h200_149/warm/w2_families_judge/top3/heldout.csv), [top-5](results/h200_149/warm/w2_families_judge/top5/heldout.csv) |
| Latency per query, average  | 7.93 ms (no judge) | ≈20.7 ms (top-3) / ≈26.4 ms (top-5) (cosine+slots + Qwen3-4B judge, vLLM fp16) | 2.6× / 3.3× slower | [profile_timings.csv](results/h200_149/report/tables/profile_timings.csv), [judge latency](results/h200_149/judge_canon/2026-12-14_025008_Qwen_Qwen3-4B_vllm-none-fp16_canon.json) |

**Note:** at 1% wrong, the optimized result picks blend or band per training split. It gives 62.1% at top-3 and 63.0% at top-5. Blend alone gives 57.6% at both. Band alone gives 58.8% at top-3 and 59.8% at top-5.

**Note:** warm latency is estimated, not timed end to end. It adds the hit path (mean 7.93 ms), the slot rules and scorer (mean 0.11 ms, measured in the cold live run, [live_queries.csv](results/h200_part3/2026-12-16_004827_vllm-fp16/live_queries.csv)) and the blend's judge calls per query (1.70 at top-3, 2.46 at top-5) × 7.4 ms per call.

**Note:** the Qwen3-8B judge gives the most correct hits, but its fp16 weights take 16.4 GB, twice those of Qwen3-4B (8.0 GB).

**Cold cache** (Baseline 2: plain cosine, threshold 0.87, the same at top-3 and top-5. The cache starts empty)

| Metric | Baseline | Optimized | Change  | Source (run or file) |
| --- | --- | --- | --- | --- |
| Correct / wrong hits (460-query streams) | 18.4% / 13.3% (cosine) | 55.2% / 3.5% (top-3), 55.5% / 3.7% (top-5) (cosine+slots + Qwen3-4B judge) | +36.8 pp / −9.8 pp (top-3), +37.1 pp / −9.6 pp (top-5) | [top-3](results/h200_149/report/tables/cold_families_judge_top3.csv), [top-5](results/h200_149/report/tables/cold_families_judge_top5.csv) |
| Time saved per query (3 s miss) | 0.55 s | 1.61 s (top-3), 1.62 s (top-5) | 2.9× | same |
| Latency per hit p50, one query at a time | 7.84 ms (no judge) | 29.2 ms (cosine+slots + Qwen3-4B judge, vLLM fp16, top-5) | 3.7× slower, still about 390× less than one RAG call (11.4 s) | [latency_breakdown_t085.csv](results/h200_149/report/tables/latency_breakdown_t085.csv), [live_summary.md](results/h200_part3/2026-12-16_004827_vllm-fp16/live_summary.md) |
| Wrong hits with spot checks (cosine+slots + judge, top-5) | 3.7% | 1.2% ("judge unsure", 15.7% re-run) | −2.5 pp, correct 55.5 → 42.8% | [replay_summary.md](results/h200_149/cold/c2_capacity_spotchecks/judge_spotchecks/replay_summary.md) |
| Correct hits, cache full at 15 entries (10%) | 33.0% (LRU) | 42.3% (group-aware GDSF) | +9.3 pp | [policies summary](results/h200_149/cold/c2_capacity_spotchecks/policies/2026-12-17_155112/summary.md) |

**Note:** time saved counts a fixed 3 s per miss, less than the measured RAG time (11.4 s at the median, [summary](results/rag_pipeline/summary.json)).

**Judge serving cost** (optimization 4, Qwen3-4B judge. The reference is the judge as first added in optimization 3, on HF fp16. The plain-cosine baselines have no judge.)

| Metric | HF fp16 judge | Optimized serving | Change  | Source (run or file) |
| --- | --- | --- | --- | --- |
| Latency p50 / p99, batch 1 | 20.7 / 62.5 ms | 7.4 / 8.6 ms (vLLM fp16) | 2.8× / 7.3× faster | [baseline_vs_optimized.csv](results/h200_149/report/tables/baseline_vs_optimized.csv) |
| Throughput | 199 pairs/s | 648 pairs/s (vLLM fp8) | 3.3× | same |
| Peak GPU memory | 8.6 GB | 3.2 GB (HF nf4) | 2.7× less | same |
| Weights in GPU memory | 8.0 GB | 2.6 GB (nf4) | 3.1× less | same |
| Cold cache: time per candidate, both prompts (p50) | 50.3 ms (HF bf16) | 22.8 ms (vLLM fp16) | 2.2× faster | [hf-bf16](results/h200_part3/2026-12-15_233245_hf-bf16/timing.json), [vllm-fp16](results/h200_part3/2026-12-16_004827_vllm-fp16/timing.json) |

**Judge precision vs quality** (Qwen3-4B, warm cache, top-5, correct hits with `learned LR+slots` + judge using the band rule, latency at batch 1):

| Precision / backend | p50 ms | p99 ms | Pairs / s | Peak memory | Correct @2% | Correct @5% |
| --- | --- | --- | --- | --- | --- | --- |
| HF fp16 (baseline) | 20.7 | 62.5 | 199 | 8.6 GB | 61.1% | 73.0% |
| HF int8 | 125.0 | 166.8 | 85 | 4.9 GB | 62.1% | 73.0% |
| HF nf4 | 40.4 | 75.2 | 185 | 3.2 GB | 61.7% | 73.0% |
| vLLM fp16 | 7.4 | 8.6 | 452 | n/a | 61.1% | 73.0% |
| vLLM fp8 | 7.9 | 8.9 | 648 | n/a | 61.4% | 73.3% |
| vLLM AWQ (Qwen3-4B-AWQ) | 9.4 | 9.9 | 419 | n/a | 59.2% | 71.7% |

All five models × every precision: [REPORT §9](results/h200_149/report/REPORT.md#9-judge-on-the-shortlisted-scorers-canonical-cache-models-x-precisions) and [§13](results/h200_149/report/REPORT.md#13-baseline-vs-optimized-readme-section-4-slides-9-11).

**Measurement method.**
- Accuracy is deterministic given the judge scores. Every judge score is cached, so replays give identical numbers.
- Warm numbers are held out over 5 family folds.
- Cold numbers are means over 3 seeds (C1) or 5 seeds (C0).
- Latency is measured as in 3.2: GPU synchronized, warm-up first, 200–300 samples per cell.

**Headline result:** on the warm cache, cosine+slots with a Qwen3-4B judge (blend) serves **75.6%** of queries correctly at a 2% wrong-hit budget, against 29.3% for plain cosine, and **83.3% vs 56.3%** at 5%, at both top-3 and top-5. On the cold cache it serves 55.2% correct with 3.5% wrong at top-3, and 55.5% with 3.7% at top-5, against 18.4% / 13.3%. Serving the judge with vLLM cuts its batch-1 latency from 20.7 ms to 7.4 ms with the same quality. The larger Qwen3-8B judge reaches 86.2% at 2% and 89.7% at 5% (top-5), at twice the GPU memory.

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
├── data/mock/           # documents, ACLs, questions, look-alike families, query streams. The private repository (of Sentarian) has data/processed, which holds the original data that can't be shared
├── results/
│   ├── h200_149/             # warm/, cold/, judge_canon/, profile/, report/, dashboard/, embeddings/
│   ├── h200_part3/           # cold cache on the H200 (HF bf16, vLLM fp16): judge scores, timings, live replay
│   └── rag_pipeline/         # RAG latency without the cache, all 460 phrasings
├── logs/h200_149/            # run logs, stage timings, GPU monitor
├── tests/                    # 37 unit tests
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
pytest -q                                                       # 37 tests
```

**Requirements:**
- Python 3.12.
- The CPU replay needs no GPU.
- GPU runs need CUDA 12.x or later, about 11 GB of GPU memory for the Qwen3-4B judge, and about 20 GB for every sweep.
- vLLM runs in its own environment: `bash scripts/setup_judge_envs.sh`.

### 6.2 Data

The benchmark data in `data/processed/` is not committed, except `acl.jsonl`.
As the data is sensitive, we pushed data/mock as mock data which follows the structure of the original data of Sentarian.

Models download from Hugging Face on first use:
- `BAAI/bge-m3` goes into `models/bge-m3`. The CPU-only run downloads it automatically.
- The Qwen judges go into `HF_HOME`.

### 6.3 Baseline and Optimized Runs

```bash
python -m scripts.run_experiment configs/experiments/w0_baseline_cosine_top3.yaml --cpu-only   # Baseline 1 (warm)
python -m scripts.run_experiment configs/experiments/c0_baseline_cosine_top3.yaml --cpu-only   # Baseline 2 (cold)
python -m scripts.run_experiment configs/experiments/w2_families_judge.yaml --cpu-only         # optimized, warm
python -m scripts.run_experiment configs/experiments/c1_families_judge.yaml --cpu-only         # optimized, cold
```

These runs need the benchmark data and the embedding files, which are only in the private repository. `--cpu-only` replays the saved H200 embeddings and judge scores. Without it, steps marked `needs: gpu` recompute them. Any setting can be changed with `--set name=value`, for example `--set top_k=5`.

### 6.4 Evaluation

Every experiment writes its own held-out evaluation tables. `python jobs/make_report.py --res results/h200_149 --logs logs/h200_149` rebuilds [`REPORT.md`](results/h200_149/report/REPORT.md) and every table in `report/tables/`.

### 6.5 Profiling

```bash
python -m scripts.profile_hit_path --config configs/h200_shared_149.yaml --device cuda --out results/<gpu>/profile
python -m scripts.bench_scaling --config configs/h200_shared_149.yaml
# traces: results/<gpu>/profile/traces/*.json, open in https://ui.perfetto.dev
```

### 6.6 Quickstart: Headline Result

These commands reproduce every table and figure, including the headline result, on a CPU in about 7 minutes, plus a one-time 2.3 GB model download:

```bash
CPU_ONLY=1 bash jobs/run_all.sh
head -15 results/h200_149/report/REPORT.md        # the summary table with the headline numbers
```

The run executes every config in `configs/experiments/` with `--cpu-only`, then the report and the static dashboard. Checked from a fresh clone: every summary table matches the committed one.

Full GPU run on the H200 (about 1.5 hours): `bash jobs/setup_server.sh && bash jobs/run_all.sh`; cold cache on the GPU: `bash h200/run_all.sh`. All commands: [COMMANDS.md](COMMANDS.md).

**Checkpoints:** not needed. The only trained model is the learned scorer (35 KB of JSON), committed in [`configs/scorers/`](configs/scorers/).

---

## 7. Experiment Tracking

- **Dashboard:** [https://forge.coreweave.com/wandb/rck2151-columbia-university/safecache-hpml](https://forge.coreweave.com/wandb/rck2151-columbia-university/safecache-hpml).
- **Static export:** [`results/h200_149/dashboard/index.html`](results/h200_149/dashboard/index.html), with `runs.csv` and `runs.json`. It is a single self-contained page.
- **Platform:** Weights & Biases, plus the static export.
- **Report or saved view:** the [W&B project](https://forge.coreweave.com/wandb/rck2151-columbia-university/safecache-hpml) compares baseline and optimized runs through the `baseline` and `optimized` tags. The same comparison as a table: [REPORT §13](results/h200_149/report/REPORT.md#13-baseline-vs-optimized-readme-section-4-slides-9-11) and [`baseline_vs_optimized.csv`](results/h200_149/report/tables/baseline_vs_optimized.csv).
- **Run tags:**
  - `baseline`: plain cosine, HF fp16 judge, fp32 encoder. Everything else is `optimized`.
  - `warm` / `cold`.
  - The component: `scorer-family`, `judge`, `spot-checks`, `embedder`, `cache-policy`.
- **What is logged:** each run has its configuration and metrics. GPU memory, utilization and power over the H200 run are logged as a system run.
- **Rebuild or upload:** `python jobs/export_dashboard.py --res results/h200_149 --logs logs/h200_149 [--wandb safecache-hpml --entity rck2151-columbia-university]`. Then set the W&B project to public.

---

## 8. Correctness, Trade-offs and Observations

### 8.1 Correctness and quality check (07)

- **The task metric is the correctness check.**
  - Every served hit is compared with the prepared answer of the query's own question, and wrong hits are capped by the budget.
  - Settings are picked on training folds and reported on held-out folds (warm), or fixed in advance and scored on fresh streams (cold).
- **Quantized and vLLM judges vs the HF fp16 judge, on the same pairs:**
  - correct @2% from 1.9 percentage points lower to 1.0 higher than fp16 for Qwen3-4B;
  - AUC against look-alikes 0.894–0.909 vs 0.905 (REPORT §9, §13).
- **CPU replay vs GPU.**
  - The committed H200 judge scores replay to the same tables on a CPU.
  - Fresh laptop scores agree with the H200 scores: Spearman 0.997, mean |ΔP(Yes)| 0.001 (`results/h200_part3/*/agreement.json`).
  - A fresh clone with `CPU_ONLY=1` reproduces all 11 summary tables exactly.
- **37 unit tests** ([`tests/`](tests/)) check that:
  - the cache fails closed;
  - the access re-check blocks other tenants and outdated documents;
  - a verifier can only remove candidates;
  - the learned scorer rejects month look-alikes even at cosine 1;
  - the top-3 candidates are a prefix of the top-5.

### 8.2 Explain the result and trade-offs (08)

- **Slot rules and the judge raise correct hits, because plain cosine cannot tell paraphrases from look-alikes.**
  - Paraphrases and look-alikes get similar cosine scores ([histogram](results/h200_149/report/figures/bands_plots_bands_cosine.png)). For pairs with cosine 0.80 or higher, cosine separates the two with an AUC of 0.59, and the Qwen3-4B judge with an AUC of 0.94 ([bands.csv](results/h200_149/report/tables/bands.csv)). AUC is the chance that a paraphrase pair gets a higher score than a look-alike pair, so 0.5 is no better than chance.
  - In the W6 setting, the slot rules remove 62% of look-alike candidates and 5.5% of paraphrase candidates ([ceilings.json](results/h200_149/warm/w6_checks_ablation/2026-12-17_154420/ceilings.json)).
  - Each part alone falls short. At 2% wrong, cosine+slots gives 49.8%. The judge alone gives 61.1% at 3 (top-3) or 5 (top-5) calls per query, and stays at 61.1% at 5% wrong. With the HF fp16 judge scores it gives 61.4%. Together, cosine+slots + judge gives 75.6%.
- **The judge adds little to response time, because a RAG call takes about 390 times as long as a cache hit with the judge.**
  - A hit takes 7.84 ms without the judge and 29.2 ms with it (p50, vLLM fp16, top-5). One RAG call takes 11.4 s at the median.
  - In the cold live run, the judge takes 22 ms per query on average. This is about 0.3% of the 6.95 s that the cache saves per query, using the measured RAG time of each query, not the fixed 3 s of Section 4.
  - Over the three 460-query streams of the live run, the mean response time falls from 11.9 s without a cache to 4.9 s, and the p90 from 18.4 s to 14.4 s. These are computed from [live_queries.csv](results/h200_part3/2026-12-16_004827_vllm-fp16/live_queries.csv) (bench, no spot checks), with each miss charged its measured RAG time from [rag_latency.csv](results/rag_pipeline/rag_latency.csv).
- **Lower precision did not cut latency under Hugging Face.** We expected int8 to be faster (half the bytes, faster tensor cores), but HF int8 was 6× slower than fp16 and nf4 2× slower. At batch 1 the judge uses under 2% of the GPU's compute and bandwidth (3.2), so fewer bytes save little, while int8 adds outlier handling and nf4 converts weights back to fp16 before every multiply. Memory still fell (int8 0.57×, nf4 0.37× of fp16). The profiler op tables of the 1.5B judge show these extra steps on every multiply ([int8](results/h200_149/profile/ops_judge_hf-int8-fp16.txt), [nf4](results/h200_149/profile/ops_judge_hf-nf4-fp16.txt)).
- **vLLM cut judge latency, because at batch 1 most of the time is a fixed cost per call.**
  - At batch 1, the 1.5B judge in the profiler run reaches 12.0 of the card's 801 TFLOP/s and 70.5 of its 4,203 GB/s. Both are under 2%.
  - Batch 64 scores 64 times as many pairs as batch 1 in 3 times the time (131.2 vs 43.8 ms). So most of the batch-1 time does not depend on the amount of math.
  - vLLM has less fixed cost per call. It cuts the Qwen3-4B p50 from 20.7 to 7.4 ms (2.8×) with fp16 and to 7.9 ms (2.6×) with fp8, with the same correct hits within 0.3 points.
- **A larger judge gives more correct hits, because it separates look-alikes better, but it needs more memory.**
  - The AUC against look-alikes grows with size (HF fp16): Qwen3-0.6B 0.64, 1.7B 0.79, 4B 0.90, 8B 0.95.
  - Correct @2% (top-5, `learned LR+slots` + judge with the band rule) grows the same way: 44.7%, 52.4%, 61.1% and 74.0%.
  - With cosine+slots + judge, Qwen3-8B gives 85.9% @2% against 75.6% for Qwen3-4B, and 77.5% against 54.0% at 0.5% wrong (HF fp16, [heldout.csv](results/h200_149/judge_canon/summary/heldout.csv)). With vLLM fp8 it gives 86.2% @2%, as in Section 4.
  - Peak memory doubles from 8.6 to 16.9 GB. The batch-1 p50 stays about the same (20.7 vs 21.3 ms).
  - The 0.6B judge is worse than plain cosine on pairs with cosine below 0.80 (AUC 0.58 vs 0.75).
- **Band uses far fewer judge calls than blend, but it gives fewer correct hits at the looser budgets.**
  - At 5% wrong (top-5), band uses 0.35 judge calls per query against 2.46 for blend, which is 7.0× fewer. Correct hits fall from 83.3% to 74.0%.
  - At this budget, the band's thresholds let the scorer decide most queries alone, and the scorer alone gives 69.8% @5%.
  - At 2% wrong, band gives 60.5% at 0.96 (top-3) or 1.15 (top-5) calls per query, against 75.6% for blend.
  - At 1% wrong, band gives more correct hits than blend (59.8% vs 57.6% at top-5) with 1.39 calls per query.

**Trade-offs.**

| Choice | Gain | Cost |
| --- | --- | --- |
| Add slot rules to cosine | Correct @2% 29.3 → 49.8% (warm), at 0.11 ms per query for the slot rules and scorer | The lexicon of periods, products, companies and regions was written while looking at this corpus ([verify.py](src/safecache/verify.py)). A new domain needs a new lexicon, and the slot results here are optimistic |
| Add the Qwen3-4B judge (blend) | Correct @2% 49.8 → 75.6% (warm) | 1.70 (top-3) or 2.46 (top-5) judge calls per query. Hit p50 7.84 → 29.2 ms (cold, vLLM fp16, top-5) |
| Band instead of blend | 7.0× fewer judge calls @5% (0.35 vs 2.46, top-5) | Correct @5% 83.3 → 74.0% |
| Qwen3-8B instead of Qwen3-4B | Correct @2% 75.6 → 85.9% (HF fp16) | Peak memory 8.6 → 16.9 GB |
| HF nf4 instead of HF fp16 | Peak memory 8.6 → 3.2 GB, correct @2% 61.7% vs 61.1% (band rule) | p50 20.7 → 40.4 ms |
| "Judge unsure" spot checks | Wrong hits 3.7 → 1.2% (cold, top-5) | Correct 55.5 → 42.8%, and 15.7% of queries go through RAG again |

All results come from one corpus of 149 questions. One query is 0.32 points of the 311 warm queries, so a difference of 1 to 2 points is only 3 to 6 queries.

**What did not work.**
- HF int8 and nf4 did not make the judge faster (see above).
- The bf16 encoder is slower at batch 1, with a hit time of 9.13 ms against 7.91 ms for fp32. At batch 1 the encoder runs at 4.0 TFLOP/s in both fp32 and bf16, far below the 51 TFLOP/s fp32 peak, so the faster bf16 math does not help. bf16 helps only at large batches, with 5.1× the fp32 throughput at batch 128.
- The automatic look-alike check reaches 59.8% @5% against 91.5% with the true families (W6, every phrasing as a query and all other phrasings cached, top-5). It finds only 41% of the look-alikes, and it also removes 1.7% of the paraphrases.
- Quantizing the other judges cost more quality than for Qwen3-4B. Correct @2% fell by 5.5 points for Qwen3-1.7B with vLLM fp8, by 3.9 points for Qwen3-8B with HF int8 or nf4, and by 6.8 points for Qwen2.5-3B with GPTQ-Int4 ([baseline_vs_optimized.csv](results/h200_149/report/tables/baseline_vs_optimized.csv)). For Qwen3-4B, the change was from 1.9 points lower (AWQ) to 1.0 point higher.
- A lower cosine cutoff does not help. On the cold cache, plain cosine at 0.70 serves 34.5% correct, but 37.9% of all queries get a wrong answer ([cold_baseline_cosine_top3.csv](results/h200_149/report/tables/cold_baseline_cosine_top3.csv)).

![Correct hits with and without the judge](results/h200_149/report/figures/w2_families_judge_families_judge_Qwen3-4B.png)

![Judge latency and memory vs correct hits](results/h200_149/report/figures/tradeoff_latency_memory_vs_correct.png)

More figures: [cold: live per-query time](results/h200_149/cold/c3_judge_precision_latency/plots/cold_latency.png) · [cold: spot checks](results/h200_149/report/figures/c2_capacity_spotchecks_plots_cold_spotchecks.png)

---

## 9. AI Use Disclosure

*Required by the HPML AI Use Policy. The same block goes in the appendix of the final report.*

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude Code (Anthropic) | Merging the team's branches into `gpu-pipeline` (moves, configs per experiment, CLI options), cleaning commit metadata | `configs/experiments/`, `scripts/run_experiment.py`, `scripts/cold_cache.py`, `scripts/plot_cold.py`, `jobs/run_all.sh` (CPU_ONLY), `jobs/make_report.py`, `jobs/export_dashboard.py` | Re-ran every config from a fresh clone and compared every table with the committed H200 numbers (identical); 35 unit tests |
| Claude Code (Anthropic) | Documentation: Setup, protocols, decision rules, measurement method, tables of numbers, COMMANDS.md, docs/CODE_STRUCTURE.md, docs/EXPERIMENTS.md | `README.md`, `COMMANDS.md`, `docs/` | Checked every number against `results/`; every link and path verified |
| Claude (chat, Anthropic) | Help with writing and debugging code during development; scripts that collect the H200 results and draw the report figures (`scripts/make_figs.py`, `scripts/sim_extra.py`, `scripts/inventory.py`); drafting and editing the report text | `scripts/`, report figures and text | Every number checked manually against `results/` and the run logs; figures re-generated and compared with the result tables; a teammate cross-checked the report numbers against the repository |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the [MIT](LICENSE) License. 

```bibtex
@misc{team7_2026hpml,
  title  = {SafeCache: a Safe Semantic Cache in Front of RAG},
  author = {Palti, Ramyasri and Varma, Shubham Anil and Karmakar, Rishabh and Pyltsov, Vlad},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/ramyapalti/Safe-Semantic-Caching-for-Enterprise-RAG}
}
```

**Contact:** open a GitHub Issue.
