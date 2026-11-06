"""Run no-cache, exact-match, and cosine baselines across seeds and thresholds."""
import copy
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from safecache.config import load_config
from safecache.embed import Embedder
from scripts.make_bench import main as make_bench
from scripts.run_bench import run_stream

SEEDS = [0, 1, 2, 3, 4]
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98]


def nested(metrics, section, field):
    value = metrics["latency_breakdown"].get(section)
    return value[field] if value else None


def add_row(rows, mode, threshold, seed, metrics, path):
    rows.append({
        "mode": mode,
        "threshold": threshold,
        "seed": seed,
        "queries": metrics["queries"],
        "hits": metrics["hits"],
        "hit_rate": metrics["hit_rate"],
        "max_possible_hit_rate": metrics["max_possible_hit_rate"],
        "wrong_hits": metrics["wrong_hits"],
        "wrong_hits_per_hit": metrics["wrong_hits_per_hit"],
        "missed_opportunities": metrics["missed_opportunities"],
        "hit_p50_s": nested(metrics, "hit_total", "p50_s"),
        "hit_p95_s": nested(metrics, "hit_total", "p95_s"),
        "embed_mean_s": nested(metrics, "embed", "mean_s"),
        "lookup_mean_s": nested(metrics, "lookup", "mean_s"),
        "recheck_mean_s": nested(metrics, "recheck", "mean_s"),
        "write_mean_s": nested(metrics, "write", "mean_s"),
        "saved_1s": metrics["saved_by_miss_cost_s"]["1"],
        "saved_5s": metrics["saved_by_miss_cost_s"]["5"],
        "saved_10s": metrics["saved_by_miss_cost_s"]["10"],
        "result_file": str(path),
    })


def main():
    base_cfg = load_config()
    embedder = Embedder(base_cfg["embedding"]["model_path"])
    embedder.encode(["warm up"])
    rows = []

    for seed in SEEDS:
        queries = make_bench(seed, f"data/processed/bench_seed{seed}.jsonl")

        metrics, path = run_stream(f"none_s{seed}", queries, copy.deepcopy(base_cfg), "none", None, seed)
        add_row(rows, "none", "", seed, metrics, path)

        metrics, path = run_stream(f"exact_s{seed}", queries, copy.deepcopy(base_cfg), "exact", None, seed)
        add_row(rows, "exact", "", seed, metrics, path)

        for threshold in THRESHOLDS:
            cfg = copy.deepcopy(base_cfg)
            cfg["prefilter"]["cosine_threshold"] = threshold
            metrics, path = run_stream(f"cosine_t{threshold:.2f}_s{seed}", queries, cfg, "cosine", embedder, seed)
            add_row(rows, "cosine", threshold, seed, metrics, path)

    result_dir = Path(base_cfg["paths"]["results"])
    result_dir.mkdir(parents=True, exist_ok=True)
    out = result_dir / f"{datetime.now():%Y-%m-%d_%H%M%S}_baseline_summary.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("mode    threshold  hit_rate  min-max        wrong_hits  saved_at_5s")
    for mode, threshold in sorted({(r["mode"], r["threshold"]) for r in rows}, key=str):
        group = [r for r in rows if r["mode"] == mode and r["threshold"] == threshold]
        hit_rates = [r["hit_rate"] for r in group]
        print(f"{mode:7} {str(threshold):9} {np.mean(hit_rates):.3f}     "
              f"{min(hit_rates):.3f}-{max(hit_rates):.3f}  "
              f"{np.mean([r['wrong_hits'] for r in group]):10.2f}  "
              f"{np.mean([r['saved_5s'] for r in group]):.3f}")
    print(f"saved summary to {out}")


if __name__ == "__main__":
    main()