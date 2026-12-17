#!/usr/bin/env bash
# One-time setup on the H200 server, after copying safecache.tgz from jobs/pack.ps1 (judge branch only now).
#   mkdir -p ~/safecache && tar -xzf ~/safecache.tgz -C ~/safecache
#   cd ~/safecache && bash jobs/setup_server.sh
# What it does (no sudo, safe to re-run):
#   1. (old) unpacks ~/safecache-pipeline.tgz into ~/safecache-pipeline, only if that archive was copied
#   2. .venv (PyTorch cu13x + sentence-transformers/faiss + transformers/bitsandbytes/sklearn) and
#      .venv-vllm (vLLM, pinned to the L4's 0.34.0) via scripts/setup_judge_envs.sh; BGE-M3 -> models/bge-m3
#   3. points the pipeline copy at the same models/ folder
#   4. downloads every judge / verifier model once into .hf (~60 GB with Qwen3-8B and the AWQ/GPTQ checkpoints)
#   5. import checks for both code trees + the unit tests
# Env: PIPE (pipeline folder, default ~/safecache-pipeline), VLLM_VERSION (default 0.34.0; empty = newest),
#      SKIP_DOWNLOADS=1 to skip step 4.
set -euo pipefail
MAIN="$(cd "$(dirname "$0")/.." && pwd)"
cd "$MAIN"
PIPE="${PIPE:-$HOME/safecache-pipeline}"
export VLLM_VERSION="${VLLM_VERSION-0.34.0}"
export HF_HOME="${HF_HOME:-$MAIN/.hf}"
export PATH="$HOME/.local/bin:$PATH"

echo ">> 1/5 pipeline branch copy: $PIPE"
if [ ! -d "$PIPE" ]; then
  if [ -f "$HOME/safecache-pipeline.tgz" ]; then
    mkdir -p "$PIPE" && tar -xzf "$HOME/safecache-pipeline.tgz" -C "$PIPE"
  else
    echo "   no ~/safecache-pipeline.tgz: fine, the judge branch is all we run"
  fi
fi

echo ">> 2/5 environments (.venv, .venv-vllm with vllm ${VLLM_VERSION:-latest}) and models/bge-m3"
bash scripts/setup_judge_envs.sh
# diagnostic.py runs its vLLM judges from .venv-vllm and needs these there too (scripts/run_diagnostic_sweep.sh checks)
uv pip install --python .venv-vllm/bin/python sentence-transformers matplotlib

echo ">> 3/5 share models/ with the pipeline copy"
if [ -d "$PIPE" ] && [ ! -e "$PIPE/models" ]; then ln -s "$MAIN/models" "$PIPE/models"; fi

if [ "${SKIP_DOWNLOADS:-0}" != 1 ]; then
  echo ">> 4/5 pre-download judge / verifier models into $HF_HOME"
  .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
models = [
    "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen3-0.6B",   # judge track
    "Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B",                                             # canon / bands / diagnostic
    "Qwen/Qwen3-8B",                                                                 # canon (quantized only on the share)
    "Qwen/Qwen3-4B-AWQ", "Qwen/Qwen3-8B-AWQ", "Qwen/Qwen2.5-3B-Instruct-AWQ",       # canon, pre-quantized checkpoints
    "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4", "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8",
    "cross-encoder/quora-distilroberta-base",                                        # eval_scorers_canon cross-encoder
]
for m in models:
    path = snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken",
                                                "tokenizer*", "merges.txt", "vocab.*"])
    print("ok", m, "->", path)
PY
fi

echo ">> 5/5 import checks and unit tests"
.venv/bin/python - <<'PY'
import importlib, sys
mods = ["torch", "faiss", "sentence_transformers", "transformers", "bitsandbytes", "sklearn", "scipy",
        "pandas", "matplotlib", "tabulate", "yaml"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:22} {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        bad.append(m); print(f"  {m:22} MISSING ({e})")
import torch, transformers
print("  cuda available:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
if (major, minor) < (4, 56):
    bad.append("transformers>=4.56 (judge.py passes dtype= to from_pretrained)")
if bad:
    sys.exit("!! fix: " + ", ".join(bad))
PY
.venv-vllm/bin/python -c "import vllm, torch, pandas, sklearn, sentence_transformers; print('  vllm', vllm.__version__, '| torch', torch.__version__)"
.venv/bin/python -c "import safecache.verify, scripts.eval_judge_canon, scripts.eval_judge_bands, scripts.diagnostic, scripts.profile_hit_path, scripts.canon_heldout, scripts.plot_canon_top, scripts.table_canon_best_config; print('  judge-branch imports ok')"
.venv/bin/python -m pytest -q tests
if [ -d "$PIPE" ]; then
  (cd "$PIPE" && "$MAIN/.venv/bin/python" -c "import safecache.verify, safecache.judge, scripts.eval_final, scripts.diagnostic; print('  pipeline imports ok')")
fi
echo ">> setup done. Next:  bash jobs/run_all.sh   (see docs/H200_JOBS.md)"
