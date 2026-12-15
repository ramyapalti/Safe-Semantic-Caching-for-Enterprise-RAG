"""Run no-cache, exact-match, and cosine baselines across seeds and thresholds.

Each run is one sequential query stream (the cache's state depends on query order), exactly as before.
Independent runs are spread over worker processes with --workers: on GPU, one worker per GPU.

Usage:
  python -m scripts.run_baselines                                                  # laptop, as before
  python -m scripts.run_baselines --config configs/h200.yaml                        # 1 GPU, fp32
  python -m scripts.run_baselines --config configs/h200.yaml --dtype bf16
  python -m scripts.run_baselines --config configs/h200.yaml --device cpu --store faiss_cpu
  --workers N runs N streams at once, one per GPU (needs N visible GPUs).
"""
import argparse
import copy
import csv
import multiprocessing as mp
import os
import queue
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

from safecache.config import apply_overrides, load_config
from safecache.device import DTYPES, resolve_device
from scripts.make_bench import main as make_bench
from scripts.run_bench import run_stream

SEEDS = [0, 1, 2, 3, 4]
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98]

_worker = {}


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
        "cache_errors": metrics.get("cache_errors", 0),
        "result_file": str(path),
    })


def init_worker(devices, cfg, threads, embeddings):
    """Once per worker process: claim a device, cap CPU threads, load the embedder once."""
    import faiss
    import torch
    from safecache.embed import make_embedder

    device = devices.get()
    torch.set_num_threads(threads)
    faiss.omp_set_num_threads(threads)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    _worker["device"] = device
    _worker["embedder"] = make_embedder(cfg, device=device, embeddings=embeddings)
    _worker["embedder"].warm_up()


def run_task(task):
    name, queries, cfg, mode, seed, threshold = task
    cfg = copy.deepcopy(cfg)
    cfg["runtime"]["device"] = _worker["device"]
    if mode == "cosine":
        cfg["prefilter"]["cosine_threshold"] = threshold
    metrics, path = run_stream(name, queries, cfg, mode, _worker["embedder"] if mode == "cosine" else None, seed)
    print(f"[{_worker['device']}] {name}: hit_rate {metrics['hit_rate']:.3f}, "
          f"wrong_hits {metrics['wrong_hits']}", flush=True)
    return mode, threshold, seed, metrics, str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", help="auto | cuda | cuda:N | cpu (default: from config)")
    ap.add_argument("--dtype", choices=DTYPES, help="embedder precision (default: from config)")
    ap.add_argument("--store", choices=["faiss_cpu", "torch"], help="vector index backend")
    ap.add_argument("--workers", type=int, default=1, help="parallel runs; on GPU at most one per GPU")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    ap.add_argument("--embeddings", help="precomputed .npz: quality-only sweep, embed timings meaningless")
    ap.add_argument("--tag", help="results subfolder (default <device>_<dtype>_<store> if paths.tag_results)")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.device, args.dtype, args.store)
    device = resolve_device(cfg["runtime"]["device"])
    if device.startswith("cuda"):
        import torch
        n_gpus = torch.cuda.device_count()
        if args.workers > n_gpus:
            raise SystemExit(f"--workers {args.workers} but only {n_gpus} GPUs are visible")
        devices = [f"cuda:{i}" for i in range(args.workers)] if args.workers > 1 else [device]
    else:
        devices = ["cpu"] * args.workers

    if args.tag or cfg["paths"].get("tag_results"):
        tag = args.tag or f"{device.split(':')[0]}_{cfg['runtime']['dtype']}_{cfg['store']['backend']}"
        if args.embeddings and not args.tag:
            tag += "_precomputed"
        cfg["paths"]["results"] = str(Path(cfg["paths"]["results"]) / tag)
    result_dir = Path(cfg["paths"]["results"])
    result_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for seed in args.seeds:
        # queries = str(make_bench(seed, f"data/processed/bench_seed{seed}.jsonl"))
        # streams follow the config, so a 149-question config replays bench149_seed{seed}.jsonl
        stream = cfg["paths"].get("streams", "data/processed/bench_seed{seed}.jsonl").format(seed=seed)
        queries = str(make_bench(seed, stream, cfg["paths"]["miss_answers"]))
        tasks.append((f"none_s{seed}", queries, cfg, "none", seed, ""))
        tasks.append((f"exact_s{seed}", queries, cfg, "exact", seed, ""))
        for t in args.thresholds:
            tasks.append((f"cosine_t{t:.2f}_s{seed}", queries, cfg, "cosine", seed, t))

    threads = max(1, (os.cpu_count() or 1) // args.workers)   # no thread oversubscription across workers
    if args.workers == 1:
        q = queue.SimpleQueue()
        q.put(devices[0])
        init_worker(q, cfg, threads, args.embeddings)
        results = [run_task(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        for d in devices:
            q.put(d)
        with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                                 initargs=(q, cfg, threads, args.embeddings)) as pool:
            futures = [pool.submit(run_task, t) for t in tasks]
            results = [f.result() for f in as_completed(futures)]

    rows = []
    for mode, threshold, seed, metrics, path in sorted(results, key=lambda r: (r[0], str(r[1]), r[2])):
        add_row(rows, mode, threshold, seed, metrics, path)
    for r in rows:
        r.update({"device_kind": device.split(":")[0], "dtype": cfg["runtime"]["dtype"],
                  "store": cfg["store"]["backend"], "workers": args.workers})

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
    errors = sum(r["cache_errors"] for r in rows)
    if errors:
        print(f"WARNING: {errors} cache errors across runs; these numbers are not trustworthy.")
    print(f"saved summary to {out}")


if __name__ == "__main__":
    main()


# """Run no-cache, exact-match, and cosine baselines across seeds and thresholds."""
# import copy
# import csv
# from datetime import datetime
# from pathlib import Path

# import numpy as np

# from safecache.config import load_config
# from safecache.embed import Embedder
# from scripts.make_bench import main as make_bench
# from scripts.run_bench import run_stream

# SEEDS = [0, 1, 2, 3, 4]
# THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98]


# def nested(metrics, section, field):
#     value = metrics["latency_breakdown"].get(section)
#     return value[field] if value else None


# def add_row(rows, mode, threshold, seed, metrics, path):
#     rows.append({
#         "mode": mode,
#         "threshold": threshold,
#         "seed": seed,
#         "queries": metrics["queries"],
#         "hits": metrics["hits"],
#         "hit_rate": metrics["hit_rate"],
#         "max_possible_hit_rate": metrics["max_possible_hit_rate"],
#         "wrong_hits": metrics["wrong_hits"],
#         "wrong_hits_per_hit": metrics["wrong_hits_per_hit"],
#         "missed_opportunities": metrics["missed_opportunities"],
#         "hit_p50_s": nested(metrics, "hit_total", "p50_s"),
#         "hit_p95_s": nested(metrics, "hit_total", "p95_s"),
#         "embed_mean_s": nested(metrics, "embed", "mean_s"),
#         "lookup_mean_s": nested(metrics, "lookup", "mean_s"),
#         "recheck_mean_s": nested(metrics, "recheck", "mean_s"),
#         "write_mean_s": nested(metrics, "write", "mean_s"),
#         "saved_1s": metrics["saved_by_miss_cost_s"]["1"],
#         "saved_5s": metrics["saved_by_miss_cost_s"]["5"],
#         "saved_10s": metrics["saved_by_miss_cost_s"]["10"],
#         "result_file": str(path),
#     })


# def main():
#     base_cfg = load_config()
#     embedder = Embedder(base_cfg["embedding"]["model_path"])
#     embedder.encode(["warm up"])
#     rows = []

#     for seed in SEEDS:
#         queries = make_bench(seed, f"data/processed/bench_seed{seed}.jsonl")

#         metrics, path = run_stream(f"none_s{seed}", queries, copy.deepcopy(base_cfg), "none", None, seed)
#         add_row(rows, "none", "", seed, metrics, path)

#         metrics, path = run_stream(f"exact_s{seed}", queries, copy.deepcopy(base_cfg), "exact", None, seed)
#         add_row(rows, "exact", "", seed, metrics, path)

#         for threshold in THRESHOLDS:
#             cfg = copy.deepcopy(base_cfg)
#             cfg["prefilter"]["cosine_threshold"] = threshold
#             metrics, path = run_stream(f"cosine_t{threshold:.2f}_s{seed}", queries, cfg, "cosine", embedder, seed)
#             add_row(rows, "cosine", threshold, seed, metrics, path)

#     result_dir = Path(base_cfg["paths"]["results"])
#     result_dir.mkdir(parents=True, exist_ok=True)
#     out = result_dir / f"{datetime.now():%Y-%m-%d_%H%M%S}_baseline_summary.csv"
#     with out.open("w", newline="", encoding="utf-8") as f:
#         writer = csv.DictWriter(f, fieldnames=rows[0].keys())
#         writer.writeheader()
#         writer.writerows(rows)

#     print("mode    threshold  hit_rate  min-max        wrong_hits  saved_at_5s")
#     for mode, threshold in sorted({(r["mode"], r["threshold"]) for r in rows}, key=str):
#         group = [r for r in rows if r["mode"] == mode and r["threshold"] == threshold]
#         hit_rates = [r["hit_rate"] for r in group]
#         print(f"{mode:7} {str(threshold):9} {np.mean(hit_rates):.3f}     "
#               f"{min(hit_rates):.3f}-{max(hit_rates):.3f}  "
#               f"{np.mean([r['wrong_hits'] for r in group]):10.2f}  "
#               f"{np.mean([r['saved_5s'] for r in group]):.3f}")
#     print(f"saved summary to {out}")


# if __name__ == "__main__":
#     main()