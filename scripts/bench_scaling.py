"""Where does the GPU start to matter? A synthetic benchmark, separate from the query stream.

(a) Exact top-5 search over N cached vectors: FAISS flat on CPU vs PyTorch on one GPU, N = 10k..10M,
    several query batch sizes. Timed end to end: query copied to the GPU, results copied back.
(b) BGE-M3 encode latency and throughput vs batch size, per precision, plus CPU for reference.

Usage: python -m scripts.bench_scaling --config configs/h200.yaml
Writes <results>/scaling/{search.csv, embed.csv, env.json, search.png, embed.png}
"""
import argparse
import csv
import gc
import json
import time
from pathlib import Path

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from safecache.config import apply_overrides, load_config
from safecache.device import DTYPES, TORCH_DTYPES, resolve_device, runtime_info, set_precision, sync
from safecache.embed import Embedder
from safecache.providers import read_jsonl

DIMS, K = 1024, 5


def timed(fn, device, reps, warmup=3):
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - t0)
    ms = np.array(times) * 1000
    return float(np.percentile(ms, 50)), float(np.percentile(ms, 95))


def unit_rows(n, rng):
    x = rng.standard_normal((n, DIMS), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def record(out, backend, dtype, n, batch, p50, p95):
    out.append({"backend": backend, "dtype": dtype, "n": n, "batch": batch, "p50_ms": round(p50, 4),
                "p95_ms": round(p95, 4), "queries_per_s": round(batch / (p50 / 1000), 1)})
    print(f"  {backend:10} {dtype:5} n={n:>11,} batch={batch:>4}  p50 {p50:9.3f} ms  p95 {p95:9.3f} ms", flush=True)


def bench_cpu_search(sizes, batches, rng, out):
    for n in sizes:
        index = faiss.IndexFlatIP(DIMS)
        for start in range(0, n, 1_000_000):
            index.add(unit_rows(min(1_000_000, n - start), rng))
        for b in batches:
            q = unit_rows(b, rng)
            p50, p95 = timed(lambda: index.search(q, K), "cpu", reps=20 if n >= 1_000_000 else 50)
            record(out, "faiss_cpu", "fp32", n, b, p50, p95)
        del index
        gc.collect()


def bench_gpu_search(sizes, batches, dtypes, device, rng, out):
    gen = torch.Generator(device=device).manual_seed(0)
    for dtype in dtypes:
        set_precision(dtype)
        tdt = TORCH_DTYPES[dtype]
        for n in sizes:
            need = n * DIMS * (torch.finfo(tdt).bits // 8) + 2 * max(batches) * n * 4
            free, _ = torch.cuda.mem_get_info(device)
            if need > 0.9 * free:
                print(f"  skip torch {dtype} n={n:,}: needs ~{need / 1e9:.0f} GB, {free / 1e9:.0f} GB free")
                continue
            x = torch.randn(n, DIMS, device=device, dtype=tdt, generator=gen)
            for s in range(0, n, 1_000_000):
                blk = x[s:s + 1_000_000]
                blk.div_(blk.float().norm(dim=1, keepdim=True).to(tdt))
            for b in batches:
                q_cpu = unit_rows(b, rng)

                def search():
                    q = torch.from_numpy(q_cpu).to(device, tdt)
                    scores, ids = torch.topk(q @ x.T, K, dim=1)
                    return scores.float().cpu(), ids.cpu()

                p50, p95 = timed(search, device, reps=20 if n >= 1_000_000 else 50)
                record(out, "torch_gpu", dtype, n, b, p50, p95)
            del x
            torch.cuda.empty_cache()


def bench_embed(model_path, device, dtypes, batches, cpu_batches, texts, out):
    runs = [(device, d, batches) for d in dtypes] + ([("cpu", "fp32", cpu_batches)] if cpu_batches else [])
    for dev, dtype, sizes in runs:
        emb = Embedder(model_path, device=dev, dtype=dtype, batch_size=max(sizes))
        emb.warm_up()
        for b in sizes:
            batch = [texts[i % len(texts)] for i in range(b)]
            p50, p95 = timed(lambda: emb.encode(batch), dev, reps=10 if dev == "cpu" else 30)
            out.append({"device": dev.split(":")[0], "dtype": dtype, "batch": b, "p50_ms": round(p50, 3),
                        "p95_ms": round(p95, 3), "texts_per_s": round(b / (p50 / 1000), 1)})
            print(f"  embed {dev:7} {dtype:5} batch={b:>4}  p50 {p50:8.2f} ms  ({b / (p50 / 1000):,.0f} texts/s)",
                  flush=True)
        del emb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def plot(rows, groups, x, y, where, xlabel, ylabel, title, path, ylog=True):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for g in sorted({tuple(r[k] for k in groups) for r in rows}):
        pts = sorted((r[x], r[y]) for r in rows if tuple(r[k] for k in groups) == g and where(r))
        if pts:
            ax.plot(*zip(*pts), "o-", label=" ".join(map(str, g)))
    ax.set(xscale="log", yscale="log" if ylog else "linear", xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/h200.yaml")
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000, 10_000_000])
    ap.add_argument("--cpu-max-n", type=int, default=1_000_000, help="largest N for the CPU FAISS runs")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 32, 256])
    ap.add_argument("--search-dtypes", nargs="+", choices=DTYPES, default=["fp32", "tf32", "bf16", "fp16"])
    ap.add_argument("--embed-dtypes", nargs="+", choices=DTYPES, default=["fp32", "tf32", "bf16", "fp16"])
    ap.add_argument("--embed-batches", type=int, nargs="+", default=[1, 8, 32, 128, 512])
    ap.add_argument("--cpu-embed-batches", type=int, nargs="*", default=[1, 8, 32])
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--skip-embed", action="store_true")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config))
    device = resolve_device(cfg["runtime"]["device"])
    if not device.startswith("cuda"):
        raise SystemExit("no GPU visible; this benchmark compares CPU and GPU")
    out = Path(cfg["paths"]["results"]) / "scaling"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    (out / "env.json").write_text(json.dumps({"runtime": runtime_info(device),
                                              "faiss_threads": faiss.omp_get_max_threads()}, indent=2))

    search_rows, embed_rows = [], []
    if not args.skip_search:
        print("search, CPU (FAISS flat):")
        bench_cpu_search([n for n in args.sizes if n <= args.cpu_max_n], args.batches, rng, search_rows)
        print("search, GPU (PyTorch exact):")
        bench_gpu_search(args.sizes, args.batches, args.search_dtypes, device, rng, search_rows)
        write_csv(out / "search.csv", search_rows)
        plot(search_rows, ["backend", "dtype"], "n", "p50_ms", lambda r: r["batch"] == 1, "cached entries",
             "p50 ms per lookup (batch 1, top-5)", "Exact search latency vs cache size", out / "search.png")
    if not args.skip_embed:
        rows = read_jsonl(cfg["paths"]["miss_answers"])
        texts = [t for r in rows for t in [r["question"], *r.get("paraphrases", [])]]
        print("embedding:")
        bench_embed(cfg["embedding"]["model_path"], device, args.embed_dtypes, args.embed_batches,
                    args.cpu_embed_batches, texts, embed_rows)
        write_csv(out / "embed.csv", embed_rows)
        plot(embed_rows, ["device", "dtype"], "batch", "texts_per_s", lambda r: True, "batch size",
             "texts per second", "BGE-M3 encode throughput", out / "embed.png")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()