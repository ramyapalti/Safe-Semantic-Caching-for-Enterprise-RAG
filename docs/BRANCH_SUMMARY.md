# Which branch has which code

This page is for the team. It records where each part of SafeCache came from, so that the merge into `gpu-pipeline` can be checked and each person's work can be credited. The merge steps are in [MERGE_PLAN.md](MERGE_PLAN.md).

## How the branches relate

| Branch | Author(s) | Relation to `gpu-pipeline` | How it was merged |
|---|---|---|---|
| `judge` | Ramya (ramya-rp3402, Ramyasri Palti) | `gpu-pipeline` started as `judge` (8ea624a on GitHub; 22d6033 here after the commit messages were cleaned) | base |
| `judge-gpu-runs`, `h200`, `main` | Ramya, starship204 | already inside `judge` | nothing to do |
| `sv-main` | Shubham Anil Varma | 12 commits on top of `judge`. It already contains `warm-cache-ablation` and `scoring-experiments` | `git merge --no-ff` (clean), commit 969b08f |
| `warm-cache-ablation`, `scoring-experiments` | Shubham Anil Varma | inside `sv-main` | through `sv-main` |
| `h200_testing_1512` | Rishabh Karmakar | 3 commits on top of `judge` | `git merge --no-ff` (clean), commit 8637872 |
| `pipeline` | starship204 (one commit by Shubham) | forked early (14ef3d2). Its `safecache/` is older than `judge`'s | files that exist only on `pipeline` were copied with `Co-authored-by` trailers, commit ae18a13 |

A merge keeps each author's original commits in the history. For `pipeline`, the copied files carry a `Co-authored-by` trailer for starship204.

## Components and where they come from

| Component | Branch | Key files |
|---|---|---|
| Data ingest and benchmark build | `pipeline` (already on `judge`) | `scripts/{ingest,list_docs,make_acl,check_questions,make_bench,show_question_docs}.py`, `data/processed/*` |
| How the 149-question set grew | `pipeline` | `scripts/{append_questions,patch_benchmark}.py`, `data/processed/miss_answers.{v1,backup}.jsonl` |
| Look-alike families | `judge` | `scripts/generate_families.py` |
| Extra paraphrases (local LLM) | `sv-main` | `scripts/generate_paraphrases.py`, `configs/local_149_aug.yaml` |
| Core cache: contract, store, adapter, providers | `pipeline`, extended on `judge` | `safecache/{contract,cache,store,adapter,providers,baselines,embed,config,device}.py` |
| Slot rules and verifiers | `pipeline` → `judge`; lexicon split out on `sv-main` | `safecache/verify.py`, `safecache/slot_lexicon.py` |
| Scorer families: cosine, centred cosine, ColBERT, sparse, learned LR and its variants, cross-encoder, with and without slots (14) | `judge` | `safecache/{scorer,m3,frames}.py`, `scripts/{eval_scorers,eval_scorers_canon,eval_scorer_compare,plot_scorers,train_scorer,calibrate_ltt,run_learned_holdout}.py`, `configs/scorers/*.json` |
| LLM judge: backends and precisions (HF fp16/int8/nf4, vLLM fp16/fp8, AWQ/GPTQ) | `judge` | `safecache/judge.py`, `scripts/{eval_judge_canon,eval_judge,eval_judge_quant,judge_parity_spike}.py`, `scripts/{run_canon_sweep,setup_judge_envs}.sh` |
| Judge answer prompt (`ANS_*`, `kind="a"`) | `sv-main` | `safecache/judge.py` |
| Judge policies: blend, band, P(Yes) floor, operating point | `judge` | `scripts/{canon_heldout,gate3_common,eval_canon_variants,eval_canon_floor,eval_judge_bands,plot_bands,table_canon_best_config,fit_gate3_config}.py`, `configs/gate3_qwen3_4b.json` |
| Judge plots | `judge` | `scripts/plot_canon_{curves,quant,latency,top}.py`, `scripts/plot_judge.py` |
| Prompt variants, phrasings stored per question, judge sizes | `pipeline` | `scripts/{experiments,h200_experiments,plot_clear}.py` |
| Verifier, probe and final 7-pipeline comparison | `pipeline` | `scripts/{eval_verifiers,eval_probes,eval_final,analyze_diff_types,plot_stream_verifiers}.py` |
| Detail-aware adapter (research track) | `pipeline` | `scripts/{train_adapter,summarize_adapter}.py` |
| Warm-cache ablation: checks × judge size; automatic look-alike check | `sv-main` | `scripts/warm_ablation.py`, `safecache/lookalikes.py`, `tests/test_lookalikes.py` |
| Cold cache: streams, capacity and eviction, spot checks, end to end | `sv-main` | `scripts/{end_to_end,cache_capacity}.py` |
| Cold cache on the H200 with real GPU latency (Part 3) | `sv-main` | `h200/{part3.py,run_all.sh,setup.sh,config.yaml,README.md}` |
| Plain cosine baseline sweep, hard negatives, plots | `judge` (stream configs fixed on `h200_testing_1512`) | `scripts/{run_bench,run_baselines,analyze_hard_negatives,make_plots}.py` |
| Profiling: hit-path stages, torch.profiler traces, roofline | `h200_testing_1512` | `scripts/profile_hit_path.py` |
| Scaling: lookup latency against cache size, encoder throughput | `judge` | `scripts/bench_scaling.py`, `scripts/precompute_embeddings.py` |
| Cache benchmark suite: workload regimes, CIs, McNemar, net savings | `h200_testing_1512` | `scripts/{bench_regimes,cache_metrics}.py` |
| H200 orchestration, report, dashboard export | `h200_testing_1512` | `jobs/{run_all.sh,setup_server.sh,make_report.py,export_dashboard.py}` |

## Results and where they come from

| Folder | Branch | What it holds |
|---|---|---|
| `results/h200_149/` | `h200_testing_1512` | Full H200 run on the 149-question set: cosine baseline, scorers, judge canonical sweep (with the judged-pair caches, 13 MB), bands, diagnostic, profile, scaling, cache suite, `report/REPORT.md`, static `dashboard/` |
| `results/h200_part3/` | `h200_testing_1512` (code from `sv-main`) | Cold cache on the H200: HF bf16 and vLLM fp16 runs, with judge caches, replay and live latency |
| `results/gcp_l4_149/`, `results/gcp_l4/` | `judge` | The same judge sweeps on an NVIDIA L4 |
| `results/h200/` | `h200` (on `judge`) | The earlier 53-question H200 baseline (fp32) |
| `results/local/` | `sv-main`, `judge` | Laptop runs: scorers, learned scorer, LTT, judge |

The `pipeline` branch's own results (verifiers, adapter, final comparison, prompt variants) were never committed. Those experiments must be re-run to get numbers.

## Where the details live now

The working notes written during development (per-branch details, run logs, GCP setup) were not committed. What they covered is in [`COMMANDS.md`](../COMMANDS.md) (every command), [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) (experiment map) and [`docs/CODE_STRUCTURE.md`](CODE_STRUCTURE.md) (modules and scripts).
