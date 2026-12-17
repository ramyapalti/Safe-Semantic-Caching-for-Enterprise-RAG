# Running the judge-branch benchmarks on the shared H200 (149-question set)

One script, `jobs/run_all.sh`, runs every experiment on the `judge` branch on the shared H200. It then writes a report, a static dashboard and an archive to copy back.

- **Code:** only the `judge` branch, plus `jobs/` and the small fixes listed at the end. The `pipeline` branch is no longer used: its verifier (`safecache/verify.py`) and `scripts/diagnostic.py` are now on `judge`.
- **Same data everywhere:** 149 questions; 460-query streams `bench149_seed{0-4}`; the same 1555 (query, candidate) pairs for the canon sweep on every model and precision.

## 1. Laptop: pack and copy (the server needs no git)

The code lives in the worktree `.claude\worktrees\semantic-cache-rag-benchmarks-701adf`, not in the main checkout. `pack.ps1` packs the folder it sits in.

```powershell
powershell -ExecutionPolicy Bypass -File "D:\!Columbia\COMS6998_HPML\Project\Safe-Semantic-Caching-for-RAG\.claude\worktrees\semantic-cache-rag-benchmarks-701adf\jobs\pack.ps1" -OutDir $HOME\Downloads
```

```powershell
scp $HOME\Downloads\safecache.tgz <user>@<server>:~/
```

`safecache.tgz` (~12 MB) is the folder as it is on disk, without `.git`, environments and models.

## 2. Server: one-time setup (~25 min, ~60 GB of disk)

```bash
mkdir -p ~/safecache && tar -xzf ~/safecache.tgz -C ~/safecache
cd ~/safecache && bash jobs/setup_server.sh 2>&1 | tee setup.log
```

What it does:
- **Environments.** `.venv` (torch cu130, transformers, bitsandbytes, sentence-transformers, faiss) and `.venv-vllm` (vLLM 0.34.0, the L4 version, plus the packages `diagnostic.py` needs).
- **Models.** `models/bge-m3`, then into `.hf`: Qwen3 0.6B / 1.7B / 4B / 8B, Qwen2.5 1.5B / 3B, the AWQ / GPTQ checkpoints (Qwen3-4B/8B-AWQ, Qwen2.5-3B AWQ / GPTQ-Int4 / GPTQ-Int8), and the quora cross-encoder.
- **Checks.** Import checks for both environments, then the unit tests.

It needs no sudo and is safe to re-run.

## 3. Smoke test (~45 min)

```bash
cd ~/safecache && nvidia-smi
QUICK=1 bash jobs/run_all.sh
```

QUICK settings:
- 1 seed;
- Qwen3-0.6B only, at hf fp16 and vLLM fp8, for canon, bands and diagnostic;
- smaller band samples;
- a shorter profile.

Output goes to `results/h200_149_quick` and `logs/h200_149_quick`. Check `results/h200_149_quick/report/REPORT.md`; section 1 lists any failed step.

## 4. Full run (~6.5 h, estimated from the L4 logs)

```bash
cd ~/safecache && nohup bash jobs/run_all.sh > run_all.out 2>&1 &
tail -f logs/h200_149/run_all.log
cat logs/h200_149/stages.csv
```

You can log out; it keeps running. Stages, in order:

| Stage | What runs | Report section | Rough time |
|---|---|---|---|
| preflight | `nvidia-smi`, package list, `check_env`, unit tests | 1 | 2 min |
| baseline | `run_baselines`: none / exact / cosine, 5 seeds × 8 thresholds. Embedder precision parity, hard negatives, plots | 3 | 10 min |
| profile | `scripts/profile_hit_path.py`: hit-path stage timings (embed / lookup / recheck), fp32 vs bf16 embedder. torch.profiler traces (Perfetto). Judge forward at batch 1/4/16/64 for hf none/int8/nf4. Roofline points; measured matmul and copy-bandwidth peaks | 12 | 10 min |
| scorer | `eval_scorers`, `calibrate_ltt`, `train_scorer`, `run_learned_holdout`, learned streams. `eval_scorers_canon` + `plot_scorers` (the 3-scorer shortlist), `eval_scorer_compare` | 5 | 40 min |
| canon | `eval_judge_canon` for Qwen3-0.6B/1.7B/4B and Qwen2.5-3B × {hf fp16, int8, nf4, vLLM fp16, fp8}. Qwen3-8B at nf4/int8/vLLM fp8 (and hf fp16 if it fits). AWQ / GPTQ checkpoints on vLLM. Then the team's Part C analysis (`docs/L4_SWEEP_COMMANDS.md` C1): `canon_heldout`, `plot_canon_curves/quant/latency/top`, `table_canon_best_config`, `eval_canon_variants`, `eval_canon_floor` (main and `--group quant`) | 9, 13 | 2 h |
| bands | `eval_judge_bands` for Qwen3-0.6B/1.7B/4B × 5 precisions (edge 0.80, 400/400/200 pairs per band), `plot_bands` | 10 | 60 min |
| diagnostic | `diagnostic.py` for Qwen3-4B: baseline, then 5 precisions; `summarize_diagnostic` | 11 | 45 min |
| judge | Stream protocol, `eval_judge`: HF-vs-vLLM parity, 5 precisions × Qwen2.5-1.5B/3B and Qwen3-0.6B, quant table, held out | 6 | 60-80 min |
| scaling | Lookup latency at 10k/100k/1M vectors, BGE-M3 throughput vs batch / precision | 4 | 10 min |
| cachebench | `bench_regimes` (6 workloads with oracle safety labels) + `cache_metrics` (CIs, held-out operating points, McNemar, savings) | 8 | 15 min |
| report | `jobs/make_report.py` → `REPORT.md`, `tables/*.csv`, `figures/*.png` | all | 1 min |
| dashboard | `jobs/export_dashboard.py` → `<results>/dashboard/` (static HTML + `runs.csv`) | – | 1 min |
| pack | `~/h200_149_results.tgz` | – | 1 min |

The stage order puts the new judge-branch sweeps early, so if time runs out, the older stream-protocol stages (`judge`, `scaling`) are the ones left over.

**Running parts again.** Each of these is its own command:

```bash
bash jobs/run_all.sh canon report dashboard pack
```

```bash
FORCE=1 bash jobs/run_all.sh profile
```

```bash
CANON_MODELS="Qwen/Qwen3-4B" CANON_BIG= bash jobs/run_all.sh canon
```

```bash
DIAG_MODEL=Qwen/Qwen2.5-3B-Instruct FORCE=1 bash jobs/run_all.sh diagnostic
```

- **Failures don't stop the run.** A failed step, for example an OOM, is logged in `logs/h200_149/steps.csv` and the run continues. Its stage is marked FAIL, and the next plain run retries it.
- **Judge scores are cached** in the output folder, so a retry only re-judges pairs that are missing.
- **Equivalent team scripts.** These stages run the same commands as `scripts/run_canon_sweep.sh`, `run_band_sweep.sh` and `run_diagnostic_sweep.sh`. The difference is that each (model, precision) is a separate logged and timed step, and vLLM runs check for free memory first.

## 5. Bring results back

```powershell
scp <user>@<server>:~/h200_149_results.tgz .
```

```powershell
tar -xzf h200_149_results.tgz
```

Open `results/h200_149/report/REPORT.md`. Its figures are copied into `report/figures/`, so the folder is self-contained.

## 6. Experiment-tracking dashboard (20% of the grade)

The submission wants a public dashboard, with baseline and optimized runs tagged. On the laptop, after the results are back:

```powershell
pip install wandb; wandb login
```

```powershell
python jobs/export_dashboard.py --res results/h200_149 --logs logs/h200_149 --wandb safecache-hpml --entity <team-entity>
```

Then in W&B, set the project's visibility to public under Project → Settings, and check the link in a private window. The exporter creates:
- **Judge runs:** one per (model, precision), for canon and bands. HF fp16 is tagged `baseline`; int8, nf4, vLLM fp16 and vLLM fp8 are tagged `optimized`.
- **Cache-policy runs:** cosine thresholds are `baseline`; the learned scorer and held-out operating points are `optimized`.
- **Profile runs:** the fp32 embedder is `baseline`, bf16 is `optimized`.
- **A "system" run:** GPU memory, utilisation and power over the whole job.
- **A "report figures" run.**

If a public W&B link is not possible, commit the static export instead, as the template allows:

```powershell
Copy-Item -Recurse results/h200_149/dashboard results/dashboard; git add -f results/dashboard
```

## 7. Where each deliverable item comes from

| README template / slide | Source in the report |
|---|---|
| §2 Model / setup, slide 4 | Section 1 (`env_report.json`, package list), the canon JSON `runtime` field |
| §3 Baseline, slide 5 "where the time goes" | Section 12: `profile_timings`, `hit_path.png`, `ops_*.txt` |
| §3 Bottleneck evidence, slide 6 roofline | Section 12: `roofline.png`, `profile_roofline`, measured peaks |
| Slide 8 profiler before/after | `results/h200_149/profile/traces/*.json`; open in https://ui.perfetto.dev, compare `judge_hf-none-*` with `judge_hf-nf4-*` |
| §4 Results table, slide 9 | Section 13: `baseline_vs_optimized` (task metric, p50/p99 latency, throughput, peak memory, weights size, speedup) |
| §8 / slide 10 correctness | Section 9: held-out correct / wrong at 1/2/5% caps for every precision; section 8: the safety invariant (0 stale, 0 unauthorized) |
| Slide 11 trade-offs | Section 13: `tradeoff_latency_memory_vs_correct.png`; section 10: per-band quality vs precision |
| H200 vs L4 | Sections 6 and 9: same runs on both GPUs |
| §7 Dashboard | Step 6 above |

The report generator writes numbers, tables and figures only. The course AI policy requires that the explanations be your own: what the bottleneck is, the hypotheses, and why a result came out as it did.

## Shared-GPU notes

- **vLLM memory.** vLLM pre-allocates `judge.gpu_memory_utilization` × the whole card: 0.11 ≈ 16 GB, set in `configs/h200_shared.yaml`.
  - Before each vLLM run, `run_all.sh` checks that this much plus 2 GB is free, and skips the run if not.
  - vLLM fp16 for 8B (~16 GB of weights) cannot fit that share, so it is not attempted.
  - For vLLM rows, the report leaves `peak_alloc_mb` empty: the reserved share is the footprint.
- **Latency depends on the other user's job.** Every stage logs GPU use at its start, and every canon run records utilisation before timing (`gpu_util_before_pct`). For clean latency, re-run `profile` and `canon` while `nvidia-smi` shows 0%. Scores are cached, so a re-run only re-times.
- **The profile peaks are measured on the shared card.** They are lower bounds on the H200's real peaks if the other job was busy.

## Code changes made for this run

| File | Change |
|---|---|
| `configs/h200_shared_149.yaml` | The team's (on `judge`). `run_all.sh` extends it with `runtime.device: cuda:0` and `results: results/h200_149` |
| `scripts/run_baselines.py` | Streams follow `paths.streams` from the config. The old line is kept as a comment |
| `scripts/analyze_hard_negatives.py` | No crash on questions without paraphrases |
| `scripts/setup_judge_envs.sh` | Optional `VLLM_VERSION` pin |
| `scripts/profile_hit_path.py` | New: stage timings, torch.profiler traces, roofline points, GPU peaks |
| `scripts/bench_regimes.py`, `scripts/cache_metrics.py` | New: the semantic-cache benchmark suite |
| `jobs/` | `pack.ps1` (judge only now), `setup_server.sh`, `run_all.sh`, `make_report.py` (sections 9-13 new), `export_dashboard.py` (new) |

`.gitignore` ignores `*.md`/`*.MD` and `results/`. To commit this file or results, use `git add -f`.
