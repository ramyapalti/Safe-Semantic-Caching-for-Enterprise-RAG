# Merge plan: building `gpu-pipeline` for the final submission

This page is for the team. It is the step-by-step plan for putting every branch into `gpu-pipeline`, in the layout the HPML submission instructions ask for. Each script is tagged as kept as is (ADOPT), changed a little (ADAPT) or new (NEW), with the branch it comes from. [BRANCH_SUMMARY.md](BRANCH_SUMMARY.md) records which branch holds what. [../COMMANDS.md](../COMMANDS.md) collects the commands as scripts land.

The story follows `structure.txt`:
- data pipeline;
- **Baseline 1, warm cache: cosine with top-k = 3 candidates.** Improvements: scorer families; the top-2 families with the judge; prompt and data variants; judge quantization; blend against band for the P(Yes) gate; trade-offs.
- **Baseline 2, cold cache: cosine with top-k = 3.** The same improvements, plus cache hold %, spot checks and latency/TTFT/memory trade-offs.

Decisions:
- Top-3 is the first 3 of the cosine-sorted top-5 candidates, so it reuses the H200 judge caches. It needs no new GPU run.
- `safecache/` moves to `src/safecache/`, installed with `pip install -e .`.
- Clean branches are merged with `git merge`. Branches that would conflict are copied as new commits with `Co-authored-by:` trailers, which the course accepts when they use the teammate's GitHub-linked email.
- The final repo is this branch pushed with its history to a new public repo. Its README links the original repo.

## Tag legend used below
- **ADOPT[branch]**: copy as is.
- **ADAPT[branch]**: an existing script with small changes (CLI flags, paths, config).
- **NEW**: a script to write, porting logic from the named source where one exists.

## Target layout of `gpu-pipeline`

```
README.md  COMMANDS.md  LICENSE  pyproject.toml  requirements.txt  requirements-vllm.txt
src/safecache/                 # git mv safecache src/safecache
configs/
  base/                        # default, local_149, local_149_aug, h200_shared_149, gcp_l4_149, gcp_h200_149 (moved, `extends:` paths fixed)
  experiments/                 # one YAML per experiment below (scorer, top_k, judge, precision, policy, workload)
  prompts.yaml                 # judge prompt variants (ported from pipeline)
  scorers/  gate3_qwen3_4b.json
scripts/                       # flat python modules (keeps `python -m scripts.x` and cross-imports)
scripts/run/                   # NEW numbered entry points, one per structure.txt item
jobs/                          # run_all.sh, setup_server.sh, make_report.py, export_dashboard.py
results/<gpu>/{warm,cold,profile,report,dashboard}/   # committed outputs needed for every figure and table
deliverables/                  # Team7_HPML_Final_Report.pdf, Team7_HPML_Final_Presentation.pptx
docs/  BRANCH_SUMMARY.md  MERGE_PLAN.md  EXPERIMENTS.md  archive/ (older notes)
tests/
```

Keep `scripts/` flat on purpose: dozens of `from scripts.x import` lines would break if the files moved. Grouping happens in `scripts/run/` and `configs/experiments/`.

---

## Experiment map (structure.txt → code). Every row writes results files plus a plot script.

### 0. Data pipeline
| Item | Script | Tag |
|---|---|---|
| Ingest → docs/acl → questions → streams | `ingest, make_acl, check_questions, make_bench, generate_families` | ADOPT[judge] (from pipeline) |
| Question provenance | `append_questions.py`, `patch_benchmark.py` | ADOPT[pipeline] |
| Extra paraphrases | `generate_paraphrases.py` | ADOPT[sv-main] |
| Entry point | `scripts/run/00_data.sh` | NEW |

### Measure / profile (shared by both baselines: "where does the time go")
`profile_hit_path.py` ADOPT[h200_testing_1512]; `bench_scaling.py`, `precompute_embeddings.py`, `check_env.py` ADOPT[judge]. Entry point `scripts/run/05_profile.sh` NEW.

### Baseline 1: warm cache
Protocol: the canonical cache, which holds all 149 canonical questions, queried by 311 paraphrases. Results are held out with 5 folds by look-alike family, at 1/2/5% wrong-hit caps.

| # | Experiment | Script(s) | Tag | GPU? |
|---|---|---|---|---|
| W0 | **Baseline: cosine, top-k=3** | `eval_scorers_canon.py` + `--scorers cosine --top-k 3` | ADAPT[judge]: add `--scorers`, `--top-k`, `--out` | CPU |
| W1 | Scorer families (all 14) | same script, `--scorers all`; `plot_scorers.py`; `--select-top 2` writes `top_scorers.json` | ADAPT[judge] | CPU |
| W2 | Cosine top-5 + judge; cosine+slots + judge; **any family + judge** | `eval_judge_canon.py` with `--scorers <names or @top_scorers.json> --top-k {3,5}`; `canon_heldout`, `gate3_common.Setup(scorer)`, `table_canon_best_config`, `plot_canon_curves/top` | ADAPT[judge] | CPU, replays the committed H200 judge caches |
| — | Scorer registry used by W0–W2 and C* | `src/safecache/scorer_registry.py`: lifts `build_scorers` (eval_judge_canon) and `learned_scores`/`slot_ok_matrix` (eval_scorers) into one name → matrix registry | NEW | – |
| W3 | Prompt variants (q_current/short/minimal/fewshot, a_*, qa_combined); phrasings stored per question ("data structure"); judge size | `scripts/warm_prompt_variants.py`, which ports `PROMPTS`, `part_checks`, `part_phrasings`, `part_sizes` from `h200_experiments.py`/`experiments.py`, with prompts read from `configs/prompts.yaml`, on the gpu-pipeline judge backend (so `--backend/--quant` work) | NEW (port from pipeline) | **GPU** (Qwen3-4B; no committed results anywhere) |
| W4 | Quantization sweep (hf fp16/int8/nf4, vLLM fp16/fp8, AWQ/GPTQ) | `eval_judge_canon.py`, `run_canon_sweep.sh`, `plot_canon_quant.py` | ADOPT[judge]; results ADOPT[h200_testing_1512] | done on H200 and L4 |
| W5 | Blend vs band vs P(Yes) floor | `eval_canon_variants`, `eval_canon_floor`, `eval_judge_bands`, `plot_bands`, `fit_gate3_config` | ADOPT[judge] | CPU, from caches |
| W6 | Checks ablation (slots / auto look-alike / oracle × judge size) | `warm_ablation.py` | ADOPT[sv-main] | from judge cache |
| W7 | Trade-offs: latency, TTFT, memory vs correct | `plot_canon_latency.py` (TTFT = batch-1 latency); `make_report.py` §13 `tradeoff_latency_memory_vs_correct` | ADOPT[judge], ADAPT[h200_testing_1512] | CPU |

### Baseline 2: cold cache
The cache starts empty. Workloads: the 460-query streams `bench149_seed{0..4}`, and a 5,000-query Zipf workload with capacity limits.

| # | Experiment | Script(s) | Tag | GPU? |
|---|---|---|---|---|
| C0 | **Baseline: cosine, top-k=3** | `run_baselines.py`/`run_bench.py` (h200_testing_1512 version reads `paths.streams`) + `configs/experiments/cold_baseline_cosine_top3.yaml` (`prefilter.top_k: 3`); plots `make_plots.py` | ADAPT[h200_testing_1512] (config only) | CPU or GPU embed |
| C1 | Scorer families, cold | `scripts/cold_cache.py` = `h200/part3.py` moved (`git mv`) + `--scorer` from the registry, `--top-k`, `--setups` | ADAPT[sv-main] | CPU replay |
| C2 | Cosine top-5 + judge; cosine+slots + judge (= part3 "baseline"/"ours") | `cold_cache.py --stages replay` from the committed `results/h200_part3/*/judge_cache` | ADOPT[sv-main]; results ADOPT[h200_testing_1512] | CPU replay |
| C3 | Prompt variants / augmented phrasings | `cold_cache.py --prompt {q,a,min}`; `configs/base/local_149_aug.yaml` | ADAPT[sv-main] | GPU for new prompts |
| C4 | Quantization, blend/band in cold | `cold_cache.py --backend --dtype --quant` (pass `quant` to `make_judge`); `--policy threshold\|blend\|band` reading `gate3_qwen3_4b.json` | ADAPT (quant) + NEW (policy option), **stretch** | GPU |
| C5 | Cache hold % (10/25/50%) and eviction policies | `cache_capacity.py` | ADOPT[sv-main] | CPU |
| C6 | Spot checks (none / random 2% / sure-but-alone / judge-unsure) | built into `cache_capacity.py`, `end_to_end.py`, `cold_cache.py` | ADOPT[sv-main] | CPU |
| C7 | Trade-offs: latency, TTFT, memory; CIs, McNemar, warm-up curve | `cold_cache.py --stages timing,live`; `cache_metrics.py`, `bench_regimes.py` | ADOPT[sv-main, h200_testing_1512] | GPU (results exist) |
| C8 | Cold-cache plots (part3 has only md tables today) | `scripts/plot_cold.py`: correct vs wrong per capacity, time saved vs spot-check rate, hit/miss p50/p95, judge ms per query, memory | NEW | CPU |

### Cross-cutting
- `scripts/run/{00_data,05_profile,10_warm_baseline,11_warm_families,12_warm_judge,13_warm_prompts,14_warm_quant,15_warm_policies,16_warm_tradeoffs,20_cold_baseline,21_cold_judge,22_cold_capacity,23_cold_spotchecks,24_cold_tradeoffs,90_report}.sh` (**NEW**). Each is a thin wrapper with `CONFIG=`/`SCORERS=`/`TOPK=` env overrides.
- `jobs/run_all.sh` **ADAPT[h200_testing_1512]**: stages renamed to the list above. Add `CPU_ONLY=1`, which regenerates every table and figure from committed embeddings and judge caches. This is the grader's quickstart. `QUICK=1` is kept.
- `jobs/make_report.py` **ADAPT**: sections ordered Data → Profile → Warm (B1 + I1–I6) → Cold (B2 + I1–I7).
- `jobs/export_dashboard.py` **ADAPT**: add `warm`/`cold` tags, keep `baseline`/`optimized`, and upload to public W&B.
- Tests: ADOPT all, plus `tests/test_lookalikes.py`[sv-main]. **NEW** `tests/test_scorer_registry.py` checks that every name resolves and that top-3 is a prefix of top-5.
- Drop from the public repo: `jobs/pack.ps1` (Windows paths), `repo.zip`/`results.zip`, `scripts/__pycache__/*.pyc` (tracked now!), `.DS_Store`, and profile traces over 50 MB (164 MB in total; link them externally).

---

## Steps

Owner in brackets: each person should push their own steps from their own account where possible.

- [x] 1. **Hygiene** [Ramya]: `.gitignore` tracks `*.md` and `results/`, untracks `__pycache__`/`.DS_Store`, drops the 71 MB int8 profiler trace and the duplicate `.tar.gz` archives. This page and [BRANCH_SUMMARY.md](BRANCH_SUMMARY.md).
- [x] 2. **Merge `sv-main`** (`git merge --no-ff`, clean).
- [x] 3. **Merge `h200_testing_1512`** (`git merge --no-ff`, clean).
- [x] 4. **Copy the `pipeline`-only files** (co-author starship204). `plots_clear.py` was renamed to `plot_clear.py`. `SafeCache`/`run_stream` take an optional `verifier` again, with a test. `h200_experiments.py` writes to `results/h200_pipeline_suite/`.
- [x] 5. **src layout** [Ramya]: `git mv safecache src/safecache`, `pyproject.toml` (`pip install -e .`), `src` on the path for `scripts/`, `pytest` and `jobs/run_all.sh`.
- [x] 6. **Configs** [Ramya]: `configs/experiments/*.yaml`, one per experiment (W0–W6, C0–C3), run by NEW `scripts/run_experiment.py`. *Changed from the plan:* base configs stay in `configs/` (every `extends:` path and job script keeps working); prompts stay in `scripts/h200_experiments.py`.
- [x] 7. **Scorer registry, `--scorers`/`--top-k`** [Ramya]: NEW `scripts/scorer_registry.py` (in `scripts/`, not `src/`, since it builds on the evaluation scripts). ADAPT `eval_scorers_canon`, `eval_judge_canon`, `canon_heldout`, `gate3_common`; NEW `plot_families_judge.py`. Top-2 selection writes `top_scorers.json`.
- [x] 8. **Warm runs** [Ramya]: W0, W1, W2, W5 and W6 regenerated on CPU from the H200 caches into `results/h200_149/warm/`. *Changed from the plan:* `scripts/run/*.sh` wrappers replaced by `run_experiment.py` + YAML configs.
- [ ] 9. **Warm prompt variants** [starship204]: config `w3_prompt_variants.yaml` runs `scripts/h200_experiments.py` (parts checks, sizes, phrasings) instead of a new port. Needs a GPU; no results yet.
- [x] 10. **Cold cache** [Shubham, Rishabh]: `h200/part3.py` → `scripts/cold_cache.py` with `--setups/--extra-setups/--top-k/--quant/--judge-cache/--spots/--fractions`; `cache_capacity.py --out`; NEW `scripts/plot_cold.py`; configs C0–C3; results in `results/h200_149/cold/`. C0 top-3 equals the H200 top-5 run hit for hit; C2 replay equals the committed H200 summary. *Changed from the plan:* the cold simulator covers cosine, slots, learned scorer and auto look-alike setups, not all 14 families; C0 uses the torch store (exact, like faiss_cpu, which segfaults next to torch on macOS arm64).
- [x] 11. **Orchestrator, report, dashboard** [Rishabh]: `CPU_ONLY=1 bash jobs/run_all.sh` (all experiment configs on a CPU, then report and dashboard; checked from a fresh clone), report sections A (warm) and B (cold) plus a baseline-vs-best summary, dashboard runs tagged `warm`/`cold` and `baseline`/`optimized`. Still to do: upload to a public W&B project (needs a W&B account).
- [x] 12. **Pinned requirements** [Ramya]: versions from `logs/h200_149/preflight.log`; vLLM in `requirements-vllm.txt`.
- [x] 13. **Docs** [all]: `README.md` (sections from the submission PDF; check against the HPML template), `COMMANDS.md`, `docs/EXPERIMENTS.md`, `docs/README.md`. *Changed from the plan:* older notes stay in `docs/` (code comments point to them) and are marked historical in `docs/README.md`. Still to do by each member, in their own words: contribution statements, bottleneck / hypotheses / explanation sections, AI use disclosure.
- [ ] 14. **Deliverables and license** [all]: report PDF and slides in `deliverables/`. The license is GPL-3.0 now and the course recommends MIT/Apache/BSD; change it only if everyone agrees.
- [ ] 15. **Publish**: check the history (no file over 100 MB, nothing private), then `git push <new repo> gpu-pipeline:main`.

## Checks before submitting

- `pip install -e . && pytest -q tests` passes.
- `CPU_ONLY=1 bash jobs/run_all.sh` on a fresh clone rebuilds every table and figure. The key numbers should match the H200 run:
  - cosine+slots, held-out: 29.6 / 49.8 / 69.5% at 1 / 2 / 5%;
  - Part 3 "ours + none": 55.5% correct, 3.7% wrong;
  - Qwen3-4B blend at 2%: about 76%.
- Plain cosine gives the same numbers at top-3 and top-5 when there is no judge, because the best candidate is always the first one.
- The dashboard opens in a private browser window and has baseline and optimized tags.
- The checklist on pages 4–5 of the submission instructions.

## Open items

- GPU time is needed for W3 (prompt variants) and C4 (quantization and blend/band on the cold cache). If it is not available, ship the scripts and mark the results as pending.
- The HPML README template file is not in the repo yet.
- Each teammate's GitHub-linked email, for the co-author trailers.
