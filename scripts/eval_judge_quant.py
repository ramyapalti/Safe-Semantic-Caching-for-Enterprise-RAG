"""Compare quantized judges with the full-precision reference, from runs of scripts/eval_judge.py.

Each eval_judge run leaves a result JSON and a pair-score cache in --dir. This script needs no GPU and loads no
judge. For one model it takes the reference run (default tag hf-none-fp16) and every other run of that model
and reports, per precision:

  agreement   share of pairs whose Yes/No decision flips at tau 0.5/0.8/0.9, mean |change in P(Yes)|,
              Spearman correlation with the reference, and the change in the look-alike Yes-rate
              (a look-alike that flips to Yes is the unsafe direction)
  quality     AUC of the judge on same-question vs different-question pairs
  outcome     best correct hits under 1/2/5% wrong-hit caps with this judge in the policy
  cost        batch-1 latency p50/p95/p99, batch-5 p50, weights and GPU memory (from the run's own JSON)

Usage (the pairs and labels are rebuilt from the same questions, so pass the same --config and --device):
  python -m scripts.eval_judge_quant --config configs/gcp_l4.yaml --device cuda:0 \
      --dir results/gcp_l4/judge --model Qwen/Qwen2.5-1.5B-Instruct [Qwen/Qwen2.5-1.5B-Instruct-AWQ ...]
Writes summary_<model>.csv and summary_<model>.md next to the runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from safecache.scorer import LearnedScorer
from scripts.eval_judge import CAPS, TOP_K, best_by_cap, pairs_to_judge, policy_grid, prepare

TAUS = (0.5, 0.8, 0.9)


def latest_runs(folder, models):
    """Newest result JSON per precision tag. models[0] is the base model; runs of the other models
    (pre-quantized checkpoints such as an AWQ or GPTQ repo) get the model's short name added to the tag."""
    runs = {}
    for p in sorted(Path(folder).glob("*.json")):
        if p.name.startswith("cache_"):
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        j = r.get("judge") or {}
        if j.get("model") in models:
            label = j["tag"] if j["model"] == models[0] else f"{j['tag']}:{j['model'].split('/')[-1]}"
            runs[label] = (p, r)               # sorted by name = by time, so the last one wins
    return runs


def load_matrix(folder, run, texts, need):
    j = run["judge"]
    path = Path(folder) / f"cache_{j['model'].replace('/', '_')}_{j['tag']}_{j['prompt_id']}.json"
    cache = json.loads(path.read_text(encoding="utf-8"))
    J = np.full((len(texts), len(texts)), np.nan)
    for i, k in need:
        J[i, k] = cache[f"{texts[i]}\t{texts[k]}"]      # KeyError = this run did not judge every pair
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dir", required=True, help="folder with eval_judge results, e.g. results/gcp_l4/judge")
    ap.add_argument("--model", required=True, nargs="+",
                    help="base model first, then any pre-quantized checkpoints to compare with it")
    ap.add_argument("--ref-tag", default="hf-none-fp16")
    ap.add_argument("--scorer", default="configs/scorers/learned_all.json")
    args = ap.parse_args()

    runs = latest_runs(args.dir, args.model)
    base = args.model[0]
    if args.ref_tag not in runs:
        raise SystemExit(f"no reference run with tag {args.ref_tag!r} for {base} in {args.dir}; found {sorted(runs)}")
    device, cfg, setup, S = prepare(args)
    owner, fam_of, texts, orders = setup["owner"], setup["fam_of"], setup["texts"], setup["orders"]
    D = setup["F"]["dense"]
    need = pairs_to_judge(S)
    ii, jj = np.array([p[0] for p in need]), np.array([p[1] for p in need])
    y = (owner[ii] == owner[jj]).astype(int)
    fam = np.array([fam_of[q] for q in owner])
    look = (fam[ii] == fam[jj]) & (y == 0)
    thresholds = LearnedScorer.load(args.scorer).thresholds

    ref_J = load_matrix(args.dir, runs[args.ref_tag][1], texts, need)
    ref_v = ref_J[ii, jj]
    from sklearn.metrics import roc_auc_score
    rows = []
    for tag, (path, run) in sorted(runs.items(), key=lambda kv: (kv[0] != args.ref_tag, kv[0])):
        try:
            J = load_matrix(args.dir, run, texts, need)
        except KeyError:
            print(f"skipping {tag}: its cache does not cover every pair")
            continue
        v = J[ii, jj]
        lat, q = run["latency"], run["quality"]
        best = best_by_cap(policy_grid(S, J, D, owner, orders, thresholds, lat["p50_ms"]))
        row = {"tag": tag, "auc": roc_auc_score(y, v),
               "mean_abs_dP": float(np.abs(v - ref_v).mean()),
               "spearman": float(spearmanr(v, ref_v).statistic),
               "lookalike_yes@0.5": float((v[look] >= 0.5).mean()) if look.any() else None,
               "lookalike_yes_change": float((v[look] >= 0.5).mean() - (ref_v[look] >= 0.5).mean()) if look.any() else None}
        for t in TAUS:
            row[f"flips@{t}"] = float(((v >= t) != (ref_v >= t)).mean())
        for cap in CAPS:
            b = best[str(cap)]["scorer_plus_judge"]
            row[f"correct@{cap:.0%}"] = b["correct"] if b else None
            row[f"judge_rate@{cap:.0%}"] = b["judge_rate"] if b else None
        row.update({"b1_p50_ms": lat["batch1_p50_ms"], "b1_p95_ms": lat["batch1_p95_ms"], "b1_p99_ms": lat["batch1_p99_ms"],
                    f"b{TOP_K}_p50_ms": lat[f"batch{TOP_K}_p50_ms"],
                    "weights_mb": run["judge"].get("weights_mb"), "gpu_used_mb": lat.get("gpu_used_mb_nvidia_smi"),
                    "gpu": (run.get("runtime") or {}).get("gpu_name"), "file": path.name})
        rows.append(row)

    df = pd.DataFrame(rows)
    stem = Path(args.dir) / f"summary_{base.replace('/', '_')}"
    df.to_csv(f"{stem}.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print(df.drop(columns=["file"]).round(3).to_string(index=False))
    Path(f"{stem}.md").write_text(
        f"# Judge precision comparison: {base}\n\nReference: `{args.ref_tag}`. Source runs: {args.dir}\n\n"
        + df.drop(columns=["file"]).round(3).to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"wrote {stem}.csv and {stem}.md")


if __name__ == "__main__":
    main()
