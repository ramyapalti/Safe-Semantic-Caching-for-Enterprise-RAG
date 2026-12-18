# Judge sweep (canonical cache): setup and run commands only
Part A = L4 VM, Part B = H200 (own VM), Part B2 = shared H200. Precisions: hf fp16/int8/nf4, vllm fp16/fp8. Part A ran on the L4 (4 models x 5 precisions, 20 runs, all passed). Parts B, B2 and the AWQ/GPTQ runs (A3b/B3b) are untested.
Current commands: [`COMMANDS.md`](../COMMANDS.md) section W4. Do not compare L4 and H200 latencies; agreement and accuracy transfer.

## 0. On the laptop, once: push the new code (both parts need it)
These files are untracked or modified on the laptop; the VMs cannot pull them until they are committed and pushed. The first group is what the GPU sweep needs. The second group are the plot and table scripts (they run on the laptop only, Part C) and the shared helpers; commit them too so they are not lost.
```bash
# needed on the VM
git add safecache/verify.py scripts/eval_judge_canon.py scripts/eval_scorer_compare.py scripts/eval_scorers_canon.py \
        scripts/plot_scorers.py scripts/run_canon_sweep.sh \
        configs/gcp_h200_149.yaml configs/h200_shared_149.yaml
# plots, tables, shared helpers (laptop, Part C)
git add scripts/gate3_common.py scripts/canon_heldout.py scripts/plot_canon_curves.py scripts/plot_canon_quant.py \
        scripts/plot_canon_latency.py scripts/plot_canon_top.py scripts/table_canon_best_config.py \
        scripts/eval_canon_variants.py scripts/eval_canon_floor.py scripts/fit_gate3_config.py scripts/print_canon_operating_points.py
git rm scripts/plot_judge_canon.py            # replaced by Part C; the sweep script no longer calls it
git commit -m "canonical-cache judge sweep"
git push origin judge
```

---

# PART A: L4 (24 GB), models Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen2.5-3B-Instruct

## A1. Setup on the L4 VM, once
```bash
cd ~/Safe-Semantic-Caching-for-RAG
git switch judge && git pull
nvidia-smi                                   # must show the L4
bash scripts/setup_judge_envs.sh             # builds .venv and .venv-vllm, downloads BGE-M3 (20-40 min, once)
ls safecache/verify.py scripts/eval_judge_canon.py scripts/run_canon_sweep.sh \
   data/processed/miss_answers_149.jsonl models/bge-m3 >/dev/null && echo "files ok"
```
No token is needed for these four models. For a gated model only: `export HF_TOKEN=hf_xxx` (same terminal, never in a file).

## A2. Smoke test (about 3 min)
```bash
tmux new -s canon                            # reattach later: tmux attach -t canon
export CFG=configs/gcp_l4_149.yaml OUT=results/gcp_l4_149/judge_canon
MODELS=Qwen/Qwen3-0.6B PRECISIONS="hf:none vllm:fp8" bash scripts/run_canon_sweep.sh
```

## A3. The sweep (one run after the other; a failed run is skipped and listed at the end)
```bash
# all four models x all five precisions (about 1-2 h, estimate)
time bash scripts/run_canon_sweep.sh

# or one model at a time
MODELS=Qwen/Qwen3-0.6B bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen3-1.7B bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen3-4B bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen2.5-3B-Instruct bash scripts/run_canon_sweep.sh

# or by precision (fast vLLM first, slow bitsandbytes later)
PRECISIONS="vllm:fp8 vllm:none" bash scripts/run_canon_sweep.sh
PRECISIONS="hf:none hf:int8 hf:nf4" bash scripts/run_canon_sweep.sh

# unattended (survives logout)
nohup bash scripts/run_canon_sweep.sh > canon_nohup.log 2>&1 &
tail -f results/gcp_l4_149/canon_sweep.log
```
The L4 runs one sweep at a time (vLLM takes 80% of the memory). If a vLLM run runs out of memory: `GPU_UTIL=0.70 MAX_LEN=1024 PRECISIONS="vllm:none vllm:fp8" bash scripts/run_canon_sweep.sh`. No 8B on the L4.

## A3b. Pre-quantized weights on vLLM (AWQ / GPTQ), optional, untested
`vllm:fp8` already quantizes the fp16 checkpoint when it loads. AWQ and GPTQ need a checkpoint that was quantized beforehand, so each run uses a different repo name: run them separately from the main sweep, one `PRECISIONS` per command. Repos that exist on the Hub (checked): `Qwen/Qwen3-4B-AWQ`, `Qwen/Qwen3-8B-AWQ`, `Qwen/Qwen3-0.6B-GPTQ-Int8`, `Qwen/Qwen3-1.7B-GPTQ-Int8`, `Qwen/Qwen2.5-3B-Instruct-AWQ`, `-GPTQ-Int4`, `-GPTQ-Int8`, `Qwen/Qwen2.5-1.5B-Instruct-AWQ`. No Qwen3 AWQ for 0.6B/1.7B and no Qwen3-4B GPTQ-Int8.
```bash
MODELS="Qwen/Qwen3-4B-AWQ Qwen/Qwen2.5-3B-Instruct-AWQ" PRECISIONS="vllm:awq" bash scripts/run_canon_sweep.sh
MODELS="Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4" PRECISIONS="vllm:gptq" bash scripts/run_canon_sweep.sh
MODELS="Qwen/Qwen3-0.6B-GPTQ-Int8 Qwen/Qwen3-1.7B-GPTQ-Int8 Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8" PRECISIONS="vllm:gptq" bash scripts/run_canon_sweep.sh
```
Each repo is a different model name, so its results and judged-pair cache are separate. Part C plots AWQ/GPTQ runs separately (`summary_quant/`), apart from the main runs. Compare it with the fp16 and fp8 runs of the base model (same scores should be close). Each download is a few GB, so check `df -h /` first.

## A4. Results, bring back (plots are made on the laptop, Part C)
```bash
# on the VM: commit the results folder to a results branch, not to `judge`
git switch -c results-l4-canon && git add -f results/gcp_l4_149 && git commit -m "L4 canon sweep results" && git push origin results-l4-canon
git switch judge
# on the laptop
git fetch && git checkout origin/results-l4-canon -- results/gcp_l4_149
```
Files: `results/gcp_l4_149/judge_canon/*_canon.json` (one per run), `cache_*.json` (keep, never delete), `results/gcp_l4_149/canon_sweep.log`.

---

# PART B: H200 on its own VM (whole card, 141 GB), Qwen3 0.6B / 1.7B / 4B / 8B and Qwen2.5-3B-Instruct

## B0. Fresh VM, before B1 (skip any step that is already done)
```bash
# tools (usually already installed; tmux is used in B2)
sudo apt-get update && sudo apt-get install -y git curl tmux

# get the code
git clone https://github.com/Sentarian/Safe-Semantic-Caching-for-RAG.git
cd Safe-Semantic-Caching-for-RAG
git switch judge

# checks before the 20-40 min setup
nvidia-smi                 # must list the H200 and a driver version; if this fails, fix the driver first
df -h /                    # about 200 GB free is comfortable for the whole sweep (weights are a few GB each)
```
Needs internet access to PyPI, pytorch.org and the Hugging Face Hub. If the repo is private, git will ask for GitHub credentials. No `HF_TOKEN` is needed for the Qwen models.
B1 then installs everything else (uv, Python 3.12, PyTorch for the driver's CUDA version, both venvs, BGE-M3); no manual `pip install`.

## B1. Setup on the H200 VM, once
```bash
cd ~/Safe-Semantic-Caching-for-RAG
git switch judge && git pull
nvidia-smi                                   # must show the H200
bash scripts/setup_judge_envs.sh             # .venv + .venv-vllm + BGE-M3 (20-40 min, once)
ls safecache/verify.py scripts/eval_judge_canon.py scripts/run_canon_sweep.sh configs/gcp_h200_149.yaml \
   data/processed/miss_answers_149.jsonl models/bge-m3 >/dev/null && echo "files ok"
```

## B2. Smoke test (about 3 min)
```bash
tmux new -s canon
export CFG=configs/gcp_h200_149.yaml OUT=results/gcp_h200_149/judge_canon
MODELS=Qwen/Qwen3-0.6B PRECISIONS="hf:none vllm:fp8" bash scripts/run_canon_sweep.sh
```

## B3. The sweep
```bash
# all five models x all five precisions (HF int8/nf4 are slow, as on the L4)
time MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen2.5-3B-Instruct" bash scripts/run_canon_sweep.sh

# or one model at a time
MODELS=Qwen/Qwen3-8B bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen3-4B bash scripts/run_canon_sweep.sh

# or by precision
PRECISIONS="vllm:fp8 vllm:none" bash scripts/run_canon_sweep.sh
PRECISIONS="hf:none hf:int8 hf:nf4" bash scripts/run_canon_sweep.sh

# unattended
nohup env MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B" bash scripts/run_canon_sweep.sh > canon_nohup.log 2>&1 &
tail -f results/gcp_h200_149/canon_sweep.log
```
(`MODELS` default in the script is the L4 list of four; set it as above to add 8B.) `configs/gcp_h200_149.yaml` (it extends `gcp_h200.yaml`, which sets the GPU share, and adds the 149-question data paths) gives vLLM only 14% of the card (about 20 GB, the same budget as the L4, so L4 and H200 stay comparable). 8B fp16 weights are about 16 GB, which leaves little room: run it with `GPU_UTIL=0.30 MODELS=Qwen/Qwen3-8B PRECISIONS="vllm:none vllm:fp8" bash scripts/run_canon_sweep.sh` (HF runs are not limited by `GPU_UTIL`). Optional latency under real load needs the GPU idle: check `nvidia-smi` shows no other jobs before timing runs.

## B3b. Pre-quantized weights on vLLM (AWQ / GPTQ), optional, untested
Same idea as A3b: `vllm:fp8` already quantizes at load time, AWQ and GPTQ need a checkpoint quantized beforehand, so each run uses its own repo name and its own `PRECISIONS`. Run after the main sweep (B3), with `CFG=configs/gcp_h200_149.yaml OUT=results/gcp_h200_149/judge_canon` exported as in B2. On the whole H200 the 8B AWQ also fits. Check `df -h /` first (each repo is a few GB).
```bash
# 4-bit AWQ: Qwen3 4B and 8B, Qwen2.5 3B
MODELS="Qwen/Qwen3-4B-AWQ Qwen/Qwen3-8B-AWQ Qwen/Qwen2.5-3B-Instruct-AWQ" PRECISIONS="vllm:awq" bash scripts/run_canon_sweep.sh
# GPTQ int4 and int8 (Qwen2.5 3B)
MODELS="Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8" PRECISIONS="vllm:gptq" bash scripts/run_canon_sweep.sh
# optional: GPTQ-Int8 of the small Qwen3 models (weak judges, low priority)
MODELS="Qwen/Qwen3-0.6B-GPTQ-Int8 Qwen/Qwen3-1.7B-GPTQ-Int8" PRECISIONS="vllm:gptq" bash scripts/run_canon_sweep.sh
```
Compare each with the fp16 and fp8 runs of its base model (`Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen2.5-3B-Instruct`). Repos that exist (checked): Qwen3-4B-AWQ, Qwen3-8B-AWQ, Qwen3-0.6B/1.7B-GPTQ-Int8, Qwen2.5-3B-Instruct AWQ / GPTQ-Int4 / GPTQ-Int8. There is no Qwen3 AWQ for 0.6B/1.7B and no Qwen3-4B GPTQ-Int8. Latencies from the H200 are not comparable with the L4.

## B4. Results, bring back (plots are made on the laptop, Part C)
```bash
git switch -c results-h200-canon && git add -f results/gcp_h200_149 && git commit -m "H200 canon sweep results" && git push origin results-h200-canon
git switch judge
# on the laptop
git fetch && git checkout origin/results-h200-canon -- results/gcp_h200_149
```
Files: `results/gcp_h200_149/judge_canon/*_canon.json`, `cache_*.json`, `results/gcp_h200_149/canon_sweep.log`.

---

# PART B2: shared team H200 (about 15 GB share, the config `h200_shared_149.yaml`, which extends `h200_shared.yaml`)
Use only if you do not have your own H200 VM. 8B fp16 will not fit the share; keep to four-bit/fp8 for 8B.
```bash
export CFG=configs/h200_shared_149.yaml OUT=results/h200_shared_149/judge_canon
nvidia-smi                                                       # see what the others are using first
MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen2.5-3B-Instruct" bash scripts/run_canon_sweep.sh
MODELS=Qwen/Qwen3-8B PRECISIONS="hf:nf4 vllm:fp8" bash scripts/run_canon_sweep.sh
```
Latencies on a shared GPU are noisy; each result JSON records the GPU utilization before timing.

---

# PART C: plots and tables (laptop, CPU only, no GPU)
Run after pulling the results of Part A or B (`git checkout origin/<branch> -- results/<dir>`). Needs `.venv`, `models/bge-m3`, and `data/processed/miss_answers_149.jsonl` (the scorer is rebuilt on CPU from the judged pairs; nothing is judged again). Do one results folder at a time, and never put L4 and H200 runs in the same folder: latency is read from each run's JSON and the GPU name on the plots comes from there too.

**AWQ / GPTQ runs are kept separate.** A run whose precision is `awq` or `gptq` (the pre-quantized repos of A3b / B3b) goes to `summary_quant/`; every other run goes to `summary/`. Each script has `--group main` (default) or `--group quant`; with no runs in a group it prints "no ... runs" and does nothing.

## C1. Commands (L4 shown; the H200 block is C1b)
```bash
cd ~/Safe-Semantic-Caching-for-RAG           # the laptop checkout
export PYTHONPATH=.
D=results/gcp_l4_149/judge_canon
CFG=configs/local_149.yaml

# step 1: held-out numbers from the judged pairs, for every run (a few minutes). Writes summary/heldout.csv, and summary_quant/heldout.csv if AWQ/GPTQ runs exist.
.venv/bin/python -m scripts.canon_heldout --config $CFG --dir $D

# main runs (fp16 / int8 / nf4 / fp8): the plots
.venv/bin/python -m scripts.plot_canon_curves  --dir $D                 # --tags vllm-none-fp16 ... to pick judge settings; default = all
.venv/bin/python -m scripts.plot_canon_quant   --dir $D
.venv/bin/python -m scripts.plot_canon_latency --dir $D
.venv/bin/python -m scripts.plot_canon_top     --dir $D --top 3 --models 2

# main runs: tables and the policy-variant plot (analysis on the same judged pairs)
.venv/bin/python -m scripts.table_canon_best_config --config $CFG --dir $D
.venv/bin/python -m scripts.eval_canon_variants     --config $CFG --dir $D --tags vllm-none-fp16 vllm-fp8-fp16
.venv/bin/python -m scripts.eval_canon_floor        --config $CFG --dir $D --tags vllm-none-fp16 vllm-fp8-fp16

# AWQ / GPTQ runs, separate folder summary_quant/ (skipped if there are none)
for S in plot_canon_curves plot_canon_quant plot_canon_latency plot_canon_top; do .venv/bin/python -m scripts.$S --dir $D --group quant; done
.venv/bin/python -m scripts.table_canon_best_config --config $CFG --dir $D --group quant

# optional, before the judge: scorer comparison (cosine, learned, slots, cross-encoder, ColBERT) on the canonical cache, results/local149/scorers_canon
.venv/bin/python -m scripts.eval_scorers_canon --config $CFG --device cpu
.venv/bin/python -m scripts.plot_scorers --dir results/local149/scorers_canon
```

## C1b. Same plots for the H200 (or the shared H200)
Only `D` changes. Use the same `CFG=configs/local_149.yaml` (the dataset config, not the GPU config: the scorer is rebuilt on the laptop CPU). Run the C1 commands again with:
```bash
D=results/gcp_h200_149/judge_canon          # shared H200: results/h200_shared_149/judge_canon
```
The GPU name in the latency and top-settings titles, the latency axes and the model/precision legends all come from that folder's run files, so nothing else needs editing. 8B runs appear as their own model in every plot. Keep each GPU in its own folder: the plots label the whole folder with the first run's GPU name.

## C2. What gets generated
Images go to `$D/plots/` and tables/csv/md to `$D/summary/` (main runs); the same names in `$D/plots_quant/` and `$D/summary_quant/` for AWQ/GPTQ (the `variants` and `blend_floor` files are main only). `heldout.csv` is in `summary/`.

| File | Made by | What it shows |
|---|---|---|
| `heldout.csv` | canon_heldout | Held-out correct %, wrong % and judge calls per query for scorer / judge / blend / band / scorer+judge (best of blend and band), every model and judge setting, 9 wrong-hit caps (0.5 to 8%). The `family` column says which policy the best-of-both pick chose (blend, band, or mixed over the 5 folds). Input to the plots below. |
| `curves_<tag>.png` (one per judge setting, e.g. `curves_vllm-none-fp16.png`) | plot_canon_curves | Correct hits against the allowed wrong-hit cap for scorer alone, judge alone, and scorer+judge as blend and as band (separate lines); one panel per model. Best setting per model and cap, held-out; settings not shown. |
| `curves_all_<tag>.png` | plot_canon_curves | The same, all models on one axes (colour = model, line style = method). |
| `quant.png`, `quant.csv` | plot_canon_quant | Effect of quantization/precision: scorer+judge correct hits at 1%, 2%, 5% caps and judge AUC (same question vs look-alike), one line per model, zoomed y axes. |
| `latency.png`, `ttft.png`, `latency.csv` | plot_canon_latency | Judge call latency (batch 1 and batch 5, p50 with p95/p99) per model and precision; time to first token against model size. The judge emits one token, so TTFT = the batch-1 latency. GPU name from the run files. |
| `top_settings_model1.png`, `top_settings_model2.png`, `top_settings.csv`, `top_settings.md` | plot_canon_top | Top 3 settings (backend and precision) of the best and the second-best model at the 2% and 5% caps: correct hits, TTFT, estimated added time per query. Bars use the best of blend and band; the label under each bar names the policy picked (blend / band / mixed). The md has the table and a generated analysis. |
| `best_config.md`, `best_config.csv` | table_canon_best_config | Best picked settings per model and judge setting at the 2% and 5% caps (blend a and threshold, band lo/hi/tau/K), in-sample and held-out. |
| `variants.png`, `variants.md`, `variants.csv` | eval_canon_variants | Band policy vs veto gate vs blend, per scorer and judge setting (main only). |
| `blend_floor.md` | eval_canon_floor | Blend with a hard P(Yes) floor (main only). |
| `results/local149/scorers_canon/plots/scorers_bars.png`, `scorers_frontier.png`, `scorers_cosine.png` | plot_scorers | The scorer comparison before the judge (optional step). |

Where the table says `.png` it is in `plots/`, all others in `summary/`. Notes: held-out means the setting was picked on 4/5 of the look-alike families and scored on the other 1/5; with 311 queries, differences under about 3 points are noise. Older stream-protocol plots (`plot_judge`, `plot_bands`) are not part of this flow; they run in the `judge` and `bands` stages of [`jobs/run_all.sh`](../jobs/run_all.sh).
