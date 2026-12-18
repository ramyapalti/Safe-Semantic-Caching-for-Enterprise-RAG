# Code structure

How the code is organised: the library in `src/safecache/`, the scripts in `scripts/` grouped by stage, the job runners, configs and tests. For the commands see [COMMANDS.md](../COMMANDS.md); for which experiment uses which script see [EXPERIMENTS.md](EXPERIMENTS.md). Who wrote what: [BRANCH_SUMMARY.md](BRANCH_SUMMARY.md).

Everything runs from the repository root as `python -m scripts.<name>` (or `python jobs/<name>.py`). `scripts/__init__.py` puts `src/` on the path, so the library imports as `safecache` with or without `pip install -e .`.

## 1. Two ways the code is used

1. **The cache itself** (`SafeCache` in `src/safecache/cache.py`), driven query by query by `scripts/run_bench.py`. It embeds, searches, applies the cosine or learned scorer and an optional verifier, re-checks access and document versions, and writes misses back. This is the path that is profiled for latency.
2. **Offline evaluators** that score the same decisions in bulk and are much faster to sweep: they precompute embeddings once, build the top-k candidates for every query, and apply scorers, slot rules, look-alike checks and the LLM judge to the candidate pairs. All warm-cache experiments (`eval_scorers_canon`, `eval_judge_canon`, `canon_heldout`, `warm_ablation`) and the cold-cache simulators (`end_to_end`, `cache_capacity`, `cold_cache`) work this way. Judge scores are saved per pair (judge caches), so a GPU run can be replayed on a CPU.

## 2. The request path, module by module (`src/safecache/`)

```
question ──► embed.py / m3.py ──► store.py (cosine top-k) ──► scorer / verify / lookalikes / judge ──► adapter.recheck ──► hit
                                                                                     │ no candidate passes
                                                                                     └──► miss: providers (simulated RAG) ──► cache.write
```

| Step | Module | What it does |
|---|---|---|
| Config | `config.py` | Loads YAML; `extends:` lets a config start from another and override parts. Every number lives in `configs/*.yaml`. |
| Device | `device.py` | Picks CPU / CUDA / Apple GPU and precision; timers that synchronise CUDA so latencies are real. |
| Embed | `embed.py` | BGE-M3 dense embeddings, 1024 floats, normalised (dot product = cosine). `Embedder` (sentence-transformers) or `M3Embedder`. |
| Embed (all heads) | `m3.py` | One BGE-M3 forward pass giving dense, sparse (lexical weights) and ColBERT vectors, used by the richer scorers. |
| Store | `store.py` | SQLite for the entries (question, answer, sources, versions, scope) and a vector index for the vectors: FAISS on CPU or a torch matrix on GPU. `search` returns the cosine top-k. |
| Contract | `contract.py` | The inputs and outputs of `lookup`, `write`, `invalidate`. |
| Cache | `cache.py` | `SafeCache.lookup`: cosine threshold on the top-k (or the learned scorer), optional `verifier` per candidate; any error is a miss (fails closed). `write` rejects malformed, outdated or out-of-scope entries. (Its module docstring still says "Step 2: lookup always misses"; that is out of date.) |
| Scorer | `scorer.py` | Learned match scorer (logistic regression over dense, sparse and slot features) with Learn-then-Test thresholds per wrong-hit cap; models in `configs/scorers/*.json`. |
| Slot rules | `verify.py`, `slot_lexicon.py` | Rejects a candidate whose question names a different detail (year, month, quarter, product, region, metric); also a cross-encoder scorer and an answer check. `make_verifier(spec)` builds one from a name. |
| Look-alikes | `lookalikes.py` | Finds look-alike families from the cache itself (no labels) and rejects a candidate when the query names the detail that separates it from its look-alike. |
| Frames | `frames.py`, `llm.py` | Question frames (the meaning of a question as named slots) from a small local LLM; used in the frame experiments and to generate question families. |
| Judge | `judge.py` | Gate 3: a Qwen LLM answers "same question?" and P(Yes) is read from one forward pass. Backends: Hugging Face (fp16, int8, nf4) and vLLM (fp16, fp8, AWQ, GPTQ). Prompts for question pairs (`kind="q"`) and question-answer pairs (`kind="a"`). |
| Hit / miss | `adapter.py` | Runs one query end to end: lookup → `recheck` (user may still read every source, each source is the same version) → serve, or miss → simulated pipeline → write. Records time per stage. |
| Fakes | `providers.py` | Stand-ins for what the project does not have: permissions, document versions, and the RAG pipeline (prepared answer + configured latency). |
| Baselines | `baselines.py` | No cache, and exact text match. |

## 3. Scripts by stage (`scripts/`)

### Data pipeline
| Script | Purpose |
|---|---|
| `ingest.py` | Raw documents (PDF, DOCX, XLSX, TXT) → `data/processed/docs.jsonl` |
| `list_docs.py`, `show_question_docs.py` | Print documents / a question's source documents |
| `make_acl.py` | Fake users and scopes → `acl.jsonl` |
| `check_questions.py` | Validates `miss_answers*.jsonl` before a benchmark |
| `generate_families.py` | Question families (question, paraphrases, look-alikes) from documents with a local LLM |
| `generate_paraphrases.py` | Extra paraphrases per question |
| `append_questions.py`, `patch_benchmark.py`, `fix_append.py` | How the 149-question set was built (provenance, one-offs) |
| `make_bench.py` | Shuffled query stream (`bench149_seed{N}.jsonl`) |

### Measure and profile
| Script | Purpose |
|---|---|
| `check_env.py` | Packages, GPU, other GPU users, model, data, tiny end-to-end test |
| `profile_hit_path.py` | Hit-path stage timings, `torch.profiler` traces, roofline points, judge latency per batch and precision |
| `bench_scaling.py` | Lookup latency vs cache size, encoder throughput vs batch and precision |
| `precompute_embeddings.py` | Embeddings per precision (reused by every CPU replay); checks precision never changes a decision |
| `judge_parity_spike.py`, `summarize_spike.py` | vLLM vs Hugging Face judge give the same P(Yes) |

### Baselines and streams (cache driven query by query)
| Script | Purpose |
|---|---|
| `run_bench.py` | Replays one stream through `SafeCache`; saves per-query rows and metrics |
| `run_baselines.py` | No cache, exact match and cosine over seeds × thresholds (Baseline 2 = cosine) |
| `make_plots.py` | Figures for a baseline sweep |
| `analyze_hard_negatives.py`, `analyze_diff_types.py` | Can the embedding tell look-alikes apart; which differences fool it |
| `run_learned_holdout.py`, `train_scorer.py`, `calibrate_ltt.py` | Train the learned scorer, certify thresholds, run it inside the cache |
| `bench_regimes.py`, `cache_metrics.py` | Workload regimes with oracle labels; metrics over every stream (CIs, held-out operating points, McNemar, latency tails) |

### Warm cache (Baseline 1 and improvements)
| Script | Purpose | Experiment |
|---|---|---|
| `scorer_registry.py` | The 14 scorer families by name; `--scorers` parsing (`all`, `shortlist`, `@top_scorers.json`); top-k candidates | W0–W2 |
| `eval_scorers_canon.py`, `plot_scorers.py` | Scorer families without a judge, held out; picks the top 2 | W0, W1 |
| `eval_scorers.py`, `eval_scorer_compare.py` | Earlier scorer comparisons (streams and warm cache) | – |
| `eval_judge_canon.py` | Runs a judge (GPU) on the candidates of the chosen scorers; saves every P(Yes) | W2, W4 |
| `gate3_common.py`, `canon_heldout.py` | Held-out correct / wrong / judge calls for scorer, judge, blend, band, best of both | W2, W4 |
| `plot_families_judge.py` | Families with and without the judge | W2 |
| `experiments.py`, `h200_experiments.py`, `plot_clear.py` | Prompt variants, judge sizes, phrasings stored per question | W3 |
| `plot_canon_{curves,quant,latency,top}.py`, `table_canon_best_config.py`, `print_canon_operating_points.py` | Quantization sweep tables and figures | W4 |
| `eval_canon_variants.py`, `eval_canon_floor.py`, `eval_judge_bands.py`, `plot_bands.py`, `fit_gate3_config.py` | Blend vs band vs P(Yes) floor; judge quality per cosine band; the final operating point | W5 |
| `warm_ablation.py` | Checks (slots, look-alike, scorer) × judge size | W6 |
| `diagnostic.py`, `summarize_diagnostic.py` | Cosine + slots + judge diagnostic per precision | – |
| `eval_judge.py`, `eval_judge_heldout.py`, `eval_judge_quant.py`, `plot_judge.py` | Judge on the stream protocol (earlier) | – |
| `eval_frames.py`, `eval_pair_frames.py` | Question frames vs the yes/no judge | – |
| `eval_verifiers.py`, `eval_probes.py`, `eval_final.py`, `plot_stream_verifiers.py` | Verifier comparison, no-answer probes, final 7-pipeline comparison | – |
| `train_adapter.py`, `summarize_adapter.py` | Research track: detail-aware projection on BGE-M3 | – |

### Cold cache (Baseline 2 and improvements)
| Script | Purpose | Experiment |
|---|---|---|
| `end_to_end.py` | Live-stream simulator and the named setups (`SETUPS`: cosine, slots, learned scorer, auto look-alike, judge) | C1 |
| `cache_capacity.py` | Limited space: eviction policies (random … group-aware GDSF), spot-check rates, Zipf workload | C2 |
| `cold_cache.py` | One runner for every cold experiment: stages `check, prefill, timing, replay, live`; `--setups`, `--top-k`, `--spots`, `--fractions`, `--backend/--dtype/--quant`, `--judge-cache` | C1–C3 |
| `plot_cold.py` | Bench hits per setup, hits vs cache hold %, spot checks, eviction policies, latency | C1–C3 |

### Runners and sweeps
| File | Purpose |
|---|---|
| `scripts/run_experiment.py` | Runs one `configs/experiments/*.yaml`: fills variables, skips GPU steps with `--cpu-only`, writes `experiment_run.json` |
| `jobs/run_all.sh` | Full H200 run by stages; `CPU_ONLY=1` replays every experiment config on a CPU |
| `jobs/setup_server.sh`, `scripts/setup_env.sh`, `scripts/setup_judge_envs.sh` | Environments (`.venv`, `.venv-vllm`) and BGE-M3 |
| `jobs/make_report.py` | `REPORT.md` with tables and figures from a results folder |
| `jobs/export_dashboard.py` | Static dashboard and W&B upload, runs tagged baseline / optimized, warm / cold |
| `h200/run_all.sh`, `h200/setup.sh`, `h200/config.yaml` | Cold cache on the H200 (`scripts.cold_cache`) |
| `scripts/run_{canon,band,diagnostic,judge}_sweep.sh`, `scripts/run_experiments_gcp.sh` | Hand-run GPU sweeps (L4 / H200) |

## 4. Configs

| File | Purpose |
|---|---|
| `configs/default.yaml` | Every default: model path, top-k, thresholds, scorer, judge, miss latency, paths |
| `configs/local_149.yaml`, `local_149_aug.yaml` | The 149-question set on a laptop (with extra paraphrases) |
| `configs/h200*.yaml`, `gcp_*.yaml` | GPU machines (device, store backend, results folder) |
| `configs/experiments/*.yaml` | One experiment each: `extends:` a base config, then an `experiment:` block with `title`, `vars` and `steps` (module + arguments) |
| `configs/scorers/*.json` | Trained learned scorers with certified thresholds |
| `configs/gate3_qwen3_4b.json` | The fitted judge operating point (blend and band constants) |

## 5. Data and results

| Folder | Contents |
|---|---|
| `data/processed/` | `docs.jsonl`, `acl.jsonl`, `miss_answers_149.jsonl` (questions, answers, paraphrases, families), query streams. Only `acl.jsonl` is in the public copy |
| `data/mock/` | The same files with invented content, written by `scripts/make_mock_data.py`; run with `configs/mock_149.yaml` |
| `results/h200_149/` | H200 run: `embeddings/`, `judge_canon/` (judge scores and tables), `profile/`, `scorers_canon/`, `bands/`, `warm/`, `cold/`, `report/`, `dashboard/` |
| `results/h200_part3/` | Cold cache on the H200: judge caches, timings, live replay (HF bf16, vLLM fp16) |
| `results/gcp_l4_149/` | The same judge sweep on a GCP L4 |
| `logs/h200_149/` | Run logs, stage timings, GPU monitor |

## 6. Tests (`tests/`)

| File | Checks |
|---|---|
| `test_safety.py` | Fails closed, access and version re-check, write rejections, verifier only removes candidates |
| `test_scorer.py` | Learned scorer features, thresholds, rejects month look-alikes even at cosine 1 |
| `test_lookalikes.py` | Automatic look-alike check |
| `test_judge_backend.py` | Judge prompt id, backend and quantization arguments |
| `test_scorer_registry.py` | Scorer names, aliases, top-3 is a prefix of top-5 |
