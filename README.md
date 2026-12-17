# SafeCache: a safe semantic cache in front of RAG

HPML Fall 2026 final project, **Team 7**.

SafeCache sits in front of a retrieval-augmented generation (RAG) pipeline. When a new question means the same as one already answered, it serves the saved answer and skips retrieval and generation. The danger is a **wrong hit**: a question that looks similar but asks something different (another year, product or metric) gets someone else's answer. So every result here is reported as **correct hits at a fixed budget of wrong hits** (1%, 2% or 5% of queries), together with the time, memory and GPU cost of reaching it.

| | |
|---|---|
| Code (this repository) | `<public GitHub URL>` |
| Original (private) development repository | https://github.com/Sentarian/Safe-Semantic-Caching-for-RAG (full history; this repository mirrors its `gpu-pipeline` branch) |
| Experiment dashboard (public) | W&B: `<public W&B project URL>`; static export: [`results/h200_149/dashboard/index.html`](results/h200_149/dashboard/index.html) |
| Full results report | [`results/h200_149/report/REPORT.md`](results/h200_149/report/REPORT.md) |
| Report and slides | [`deliverables/`](deliverables/) |
| Every command | [COMMANDS.md](COMMANDS.md) · experiment map: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) · code structure: [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md) |

---

## 1. Team information

| Member | GitHub | Main parts |
|---|---|---|
| Ramyasri Palti | `ramya-rp3402` | scorer families, LLM judge and its quantization sweep, blend/band policies, merge of the branches (`judge` branch) |
| Shubham Anil Varma | `<GitHub handle>` | warm-cache ablation, automatic look-alike check, cold cache, cache capacity and eviction, spot checks (`sv-main`) |
| `<name>` | `starship204` | data pipeline, slot rules and verifiers, prompt variants, adapter research track (`pipeline`) |
| Rishabh Karmakar | `<GitHub handle>` | H200 orchestration, profiling, report and dashboard export, H200 runs (`h200_testing_1512`) |

Where each file came from: [docs/BRANCH_SUMMARY.md](docs/BRANCH_SUMMARY.md).

### Contribution statements

> TODO: each member writes their own statement (a few sentences, own words), naming their commits or PRs.

- **Ramyasri Palti:** _TODO_
- **Shubham Anil Varma:** _TODO_
- **starship204:** _TODO_
- **Rishabh Karmakar:** _TODO_

---

## 2. Problem and workload

- **Corpus:** internal market and pricing documents (`data/processed/docs.jsonl`), with access-control lists (`acl.jsonl`).
- **Questions:** 149 canonical questions, each with a prepared answer and its source documents, plus 311 paraphrases (460 phrasings in all). Look-alike families group questions that differ only in a detail (`data/processed/miss_answers_149.jsonl`).
- **Request path:** embed the query with BGE-M3 → cosine search over the cache (top-k candidates) → checks on the candidates (slot rules, learned scorer, look-alike check, Qwen3 LLM judge reading P(Yes) from one forward pass) → access and document-version re-check → serve or miss.
- **Two protocols:**
  - **Warm cache:** the cache already holds the 149 canonical questions; the 311 paraphrases are the queries. Operating points are chosen on 4 of 5 look-alike-family folds and scored on the 5th (held out).
  - **Cold cache:** the cache starts empty and fills from misses. 460-query streams (every phrasing once, several seeds), and a 5,000-query Zipf workload with popularity shifts and a size limit (cache holds 10/25/50% of the questions).

## 3. Setup

| | |
|---|---|
| GPU runs | NVIDIA H200 (shared card), driver 580.173.02, CUDA 13.0; earlier sweeps on a GCP L4 (`results/gcp_l4_149`) |
| Software | Python 3.12, torch 2.12.1, transformers 5.24.0, sentence-transformers 6.3.0, faiss-cpu 1.16.0, bitsandbytes 0.51.0; vLLM 0.34.0 in its own environment. All pinned in [`requirements.txt`](requirements.txt) and [`requirements-vllm.txt`](requirements-vllm.txt) |
| Encoder | BAAI/bge-m3 (dense, sparse and ColBERT heads), fp32 baseline |
| Judges | Qwen3-0.6B / 1.7B / 4B / 8B, Qwen2.5-3B-Instruct; HF fp16 (baseline), HF int8 / nf4, vLLM fp16 / fp8, AWQ / GPTQ checkpoints |
| Profiling | `torch.profiler` traces (Perfetto), per-stage timers with GPU synchronization, roofline points, `nvidia-smi` sampled every second |

## 4. Quickstart: reproduce every table and figure without a GPU

The GPU runs saved their embeddings and every judge score. The commands below replay them on a CPU and give the same numbers.

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate        # or python -m venv
uv pip install -r requirements.txt && uv pip install -e . --no-deps
pytest -q                                                       # 35 tests
CPU_ONLY=1 bash jobs/run_all.sh                                 # ~7 min after a one-time 2.3 GB BGE-M3 download
```

This runs every config in [`configs/experiments/`](configs/experiments/) with `--cpu-only`, then rebuilds [`REPORT.md`](results/h200_149/report/REPORT.md) and the static dashboard. Steps that need a GPU are listed as skipped. Checked from a fresh clone: every summary table matches the committed one.

Full GPU run (H200, about 1.5 hours): `bash jobs/setup_server.sh && bash jobs/run_all.sh`; cold cache on the GPU: `bash h200/run_all.sh`. See [COMMANDS.md](COMMANDS.md).

---

## 5. Performance workflow

### 01 Baseline

Both baselines are **plain cosine similarity over the top-3 dense candidates**, with no other check.

| Protocol | Setup | Correct hits | Wrong hits | Judge calls / query |
|---|---|---|---|---|
| Warm (held out, 2% budget) | cosine, top-3 | 29.3% | 2.9% | 0 |
| Cold (460-query streams) | cosine ≥ 0.87, top-3 | 18.4% | 13.3% | 0 |

Configs: [`w0_baseline_cosine_top3.yaml`](configs/experiments/w0_baseline_cosine_top3.yaml), [`c0_baseline_cosine_top3.yaml`](configs/experiments/c0_baseline_cosine_top3.yaml). Top-3 equals top-5 hit for hit here: without a judge only the best candidate decides.

### 02 Measure

Hit-path stages on the H200 (warm cache, batch 1, p50): embed 7.7 ms, cosine lookup 0.23 ms, access re-check 0.02 ms, **total hit 7.9 ms**. Judge, one forward pass (Qwen3-4B, HF fp16, batch 1): 20.7 ms p50, 62.5 ms p99. Peak memory of the judge: 8.6 GB (Qwen3-4B fp16), 16.9 GB (Qwen3-8B fp16). Report section 12; traces in `results/h200_149/profile/traces/`.

### 03 Bottleneck

> TODO (team, own words): what the profile shows is the bottleneck (accuracy at a wrong-hit budget, and judge latency/memory on the hit path), with the evidence above.

### 04 Hypotheses

> TODO (team, own words): one line per optimization below on why it should help.

### 05 Optimizations

| # | Optimization | Where |
|---|---|---|
| 1 | Better candidate scorers: slot rules, learned scorer, ColBERT, sparse, cross-encoder (14 families) | `src/safecache/{verify,scorer,m3}.py`, W1 / C1 |
| 2 | LLM judge on the best two families, as blend or band policy with a P(Yes) floor | `src/safecache/judge.py`, `scripts/canon_heldout.py`, W2 / W5 / C1 |
| 3 | Judge precision and serving backend: HF int8 / nf4, vLLM fp16 / fp8, AWQ / GPTQ | `scripts/eval_judge_canon.py`, W4 / C3 |
| 4 | Look-alike checks (automatic families), checks ablation | `src/safecache/lookalikes.py`, W6 |
| 5 | Cold cache: eviction policies (group-aware GDSF), spot checks | `scripts/cache_capacity.py`, `scripts/cold_cache.py`, C2 |
| 6 | Prompt variants and number of phrasings stored per question | `scripts/h200_experiments.py`, W3 (needs a GPU; script provided, no results yet) |

### 06 Re-measure: before and after

**Accuracy at the same wrong-hit budget** (Qwen3-4B judge, vLLM fp16):

| Protocol | Setup | Correct | Wrong | Judge calls / query |
|---|---|---|---|---|
| Warm, 2% budget | cosine, top-3 (baseline 1) | 29.3% | 2.9% | 0 |
| | cosine+slots, top-3 | 49.8% | 2.3% | 0 |
| | cosine+slots + judge (blend), top-3 | **75.6%** | 1.9% | 1.7 |
| Cold, bench streams | cosine ≥ 0.87, top-3 (baseline 2) | 18.4% | 13.3% | 0 |
| | cosine+slots ≥ 0.87 | 22.4% | 3.6% | 0 |
| | cosine+slots + judge, top-3 | **55.2%** | 3.5% | 0.91 |

**Judge serving cost** (Qwen3-4B, batch 1; held-out correct at 2% with `learned LR+slots` + judge):

| Precision | p50 ms | p99 ms | Pairs / s | Peak memory | Correct@2% |
|---|---|---|---|---|---|
| HF fp16 (baseline) | 20.7 | 62.5 | 199 | 8.6 GB | 61.1% |
| HF int8 | 125.0 | 166.8 | 85 | 4.9 GB | 62.1% |
| HF nf4 | 40.4 | 75.2 | 185 | 3.2 GB | 61.7% |
| vLLM fp16 | 7.5 | 8.6 | 452 | n/a | 61.1% |
| vLLM fp8 | 7.9 | 8.9 | 648 | n/a | 61.4% |

Every model and precision: report section 13, `results/h200_149/report/tables/baseline_vs_optimized.csv`.

### 07 Correctness and quality

- The task metric is itself the correctness check: every hit is compared with the prepared answer of the query's question, and wrong hits are capped. Operating points are picked on training folds and reported on held-out folds (warm), or on fresh seeds (cold).
- Quantized judges are compared with the fp16 judge on the same pairs: AUC against look-alikes and held-out correct@2% (report sections 9 and 13).
- The CPU replay of the cold cache uses the H200 judge scores; agreement with fresh laptop scores: Spearman 0.997, mean |ΔP(Yes)| 0.001 (`agreement.json`).
- 35 unit tests (`tests/`): the cache fails closed, the access re-check blocks other tenants and outdated documents, a verifier can only remove candidates, the learned scorer rejects month look-alikes even at cosine 1, and top-3 candidates are a prefix of top-5.

### 08 Explain the result and trade-offs

> TODO (team, own words): why the judge helps most at tight budgets, why HF int8 is slower than fp16 while vLLM is faster, what the cold cache adds (spot checks, eviction), and what did not work.

Trade-off figures: `results/h200_149/report/figures/tradeoff_latency_memory_vs_correct.png` (warm) and `results/h200_149/cold/c3_judge_precision_latency/plots/cold_latency.png` (cold, live per-query time).

---

## 6. Experiment tracking

Every result is one run with its configuration, metrics and a tag: **`baseline`** (plain cosine, HF fp16 judge, fp32 encoder) or **`optimized`**, plus `warm` / `cold` and the component (`scorer-family`, `judge`, `spot-checks`, `embedder`, `cache-policy`). GPU memory, utilization and power over the H200 run are logged as a system run.

- Public W&B project: `<public W&B project URL>`
- Static export (no account needed): [`results/h200_149/dashboard/index.html`](results/h200_149/dashboard/index.html), `runs.csv`, `runs.json`
- Rebuild / upload: `python jobs/export_dashboard.py --res results/h200_149 --logs logs/h200_149 [--wandb <project> --entity <team>]`

## 7. Repository layout

Module-by-module walkthrough of the code and every script by stage: [docs/CODE_STRUCTURE.md](docs/CODE_STRUCTURE.md).

```
configs/                base configs (default, local_149, h200_shared_149, gcp_*), scorer and judge settings
configs/experiments/    one YAML per experiment: w0–w6 (warm), c0–c3 (cold); run with scripts/run_experiment.py
src/safecache/          the library: cache, store, adapter, embedder, scorers, slot rules, judge, look-alikes
scripts/                one module per step: data, evaluation, sweeps, plots (python -m scripts.<name>)
jobs/                   H200 orchestration (run_all.sh), report (make_report.py), dashboard (export_dashboard.py)
h200/                   cold-cache job for the H200 (runs scripts/cold_cache.py)
data/processed/         documents, ACLs, questions, look-alike families, query streams
results/h200_149/       H200 results: warm/, cold/, judge_canon/, profile/, report/, dashboard/, embeddings/
results/h200_part3/     cold cache on the H200 (HF bf16 and vLLM fp16): judge scores, timings, live replay
results/gcp_l4_149/     the same sweeps on a GCP L4
logs/h200_149/          run logs, stage timings, GPU monitor
tests/                  unit tests
docs/                   branch summary, merge plan, experiment map, older notes (docs/README.md)
deliverables/           final report PDF and presentation
```

## 8. Data and models

- `data/processed/` is committed (2.6 MB). The raw source documents are not.
- Models are downloaded from Hugging Face on first use: `BAAI/bge-m3` into `models/bge-m3`, Qwen judges into `HF_HOME`. Nothing over 100 MB is committed; the largest profiler traces are left out (link: `<external link>`).

## 9. License

[GPL-3.0](LICENSE). (The course recommends MIT, Apache-2.0 or BSD; changing it needs every member's agreement.)

## 10. AI use disclosure

> TODO (team): fill in following the HPML AI Use Policy, and add the same block as an appendix to the report. It must state which AI tools were used and for what: for example, Claude Code was used to merge the branches, adapt scripts to configs, and write plotting and documentation code.
