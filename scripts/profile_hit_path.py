"""Profiling measurements for the cache hit path and the judge (numbers and traces only, no interpretation).

1. Hit path on a warm cache (every canonical question stored, paraphrases as queries): per-stage timings
   embed / lookup / recheck for each embedder precision, GPU synchronized (the embedder returns CPU arrays).
2. torch.profiler traces (Chrome / Perfetto JSON, open in https://ui.perfetto.dev) of
   - 20 hit-path queries per embedder precision (record_function ranges: embed, lookup, recheck)
   - judge forward passes (HF backend) per quantization, batch 1
   plus the top operators by device time (ops_*.txt).
3. Roofline points for the encoder and the judge at several batch sizes:
     FLOPs  ~ 2 x parameters x tokens            (dense matmul estimate; attention not counted)
     bytes  ~ weight bytes read once per forward  (a lower bound on memory traffic)
     arithmetic intensity = FLOPs / bytes,  achieved FLOP/s = FLOPs / measured time
   Peaks measured on this GPU: dense matmul (fp32 with TF32 off, bf16) and device-to-device copy bandwidth.
   On a shared GPU the peaks and timings include interference from other jobs: check the GPU is idle first.

Usage:
  python -m scripts.profile_hit_path --config configs/h200_shared_149.yaml
  python -m scripts.profile_hit_path --config configs/h200_shared_149.yaml --judge-model Qwen/Qwen2.5-1.5B-Instruct \
      --judge-quants none int8 nf4
Writes <results>/profile/{timings.csv, roofline.csv, peaks.json, hit_path.png, roofline.png, ops_*.txt, traces/*.json}
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

import safecache.adapter as adapter_mod
from safecache.adapter import serve
from safecache.config import apply_overrides, load_config
from safecache.contract import LookupRequest, Scope
from safecache.device import resolve_device, runtime_info
from safecache.embed import make_embedder
from safecache.providers import AuthProvider, MissAnswerTable, VersionProvider, read_jsonl
from scripts.run_bench import build_cache

USER = "u_a_analyst"


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


# ------------------------------------------------------------------ peaks
def measure_peaks(device):
    if not str(device).startswith("cuda"):
        return {}
    out = {}
    n = 8192
    for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        torch.backends.cuda.matmul.allow_tf32 = False
        a = torch.randn(n, n, device=device, dtype=dt)
        b = torch.randn(n, n, device=device, dtype=dt)
        for _ in range(3):
            a @ b
        sync(device)
        reps = 10 if dt == torch.bfloat16 else 3
        t0 = time.perf_counter()
        for _ in range(reps):
            a @ b
        sync(device)
        out[f"matmul_{name}_tflops"] = 2 * n ** 3 * reps / (time.perf_counter() - t0) / 1e12
        del a, b
    x = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device=device)    # 512 MB
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(20):
        y.copy_(x)
    sync(device)
    out["copy_bandwidth_gbs"] = 2 * x.numel() * 20 / (time.perf_counter() - t0) / 1e9       # read + write
    del x, y
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ hit path
def build_warm_cache(cfg, embedder, rows):
    auth, ver = AuthProvider(cfg["paths"]["acl"]), VersionProvider(cfg["paths"]["acl"])
    table = MissAnswerTable(cfg["paths"]["miss_answers"], cfg["miss"]["latency_seconds"])
    cache = build_cache("cosine", cfg, auth, ver)
    user = auth.user(USER)
    scope = Scope(user["tenant_id"], USER, user["role"], list(user["access_scopes"]))
    for r in rows:                                  # a miss on every canonical question writes it
        req = LookupRequest(question=r["question"], embedding=embedder.encode([r["question"]])[0], scope=scope,
                            request_time="2010-04-05T09:00:00")
        serve(cache, auth, ver, table, req, r["qid"], cfg)
    return cache, auth, ver, table, scope


def hit_path(cfg, embedder, cache, auth, ver, table, scope, queries, device, trace_path=None):
    """Time embed / lookup / recheck per query; optionally trace the first 20 queries."""
    inner_lookup, inner_recheck = cache.lookup, adapter_mod.recheck
    times = {"embed": [], "lookup": [], "recheck": [], "hit": []}

    def lookup(req):
        with record_function("lookup"):
            return inner_lookup(req)

    def recheck(*a):
        with record_function("recheck"):
            return inner_recheck(*a)
    cache.lookup, adapter_mod.recheck = lookup, recheck
    try:
        def one(qid, text):
            sync(device)
            t0 = time.perf_counter()
            with record_function("embed"):
                emb = embedder.encode([text])[0]
            t1 = time.perf_counter()
            req = LookupRequest(question=text, embedding=emb, scope=scope, request_time="2010-04-05T10:00:00")
            s = serve(cache, auth, ver, table, req, qid, cfg)
            return t1 - t0, s
        for qid, text in queries[:10]:            # warm-up
            one(qid, text)
        for qid, text in queries:
            e, s = one(qid, text)
            times["embed"].append(e)
            times["lookup"].append(s.lookup_s)
            if s.hit:
                times["recheck"].append(s.recheck_s)
                times["hit"].append(e + s.latency_s)
        if trace_path:
            acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if str(device).startswith("cuda") else [])
            with profile(activities=acts) as prof:
                for qid, text in queries[:20]:
                    with record_function("query"):
                        one(qid, text)
            prof.export_chrome_trace(str(trace_path))
            key = "cuda_time_total" if str(device).startswith("cuda") else "cpu_time_total"
            trace_path = Path(trace_path)
            (trace_path.parent.parent / f"ops_{trace_path.stem}.txt").write_text(
                prof.key_averages().table(sort_by=key, row_limit=30), encoding="utf-8")
    finally:
        cache.lookup, adapter_mod.recheck = inner_lookup, inner_recheck
    return times


def encoder_roofline(embedder, texts, dtype, device, batches):
    model = embedder.model
    params = sum(p.numel() for p in model.parameters())
    wbytes = sum(p.numel() * p.element_size() for p in model.parameters())
    tok = model.tokenizer
    rows = []
    for b in batches:
        batch = (texts * (b // len(texts) + 1))[:b]
        tokens = sum(len(tok(t)["input_ids"]) for t in batch)
        for _ in range(2):
            embedder.encode(batch)
        reps = max(3, 30 // b)
        sync(device)
        t0 = time.perf_counter()
        for _ in range(reps):
            embedder.encode(batch)
        sync(device)
        dt = (time.perf_counter() - t0) / reps
        flops = 2 * params * tokens
        rows.append({"component": f"encoder {dtype}", "batch": b, "tokens": tokens, "params": params,
                     "weight_bytes": wbytes, "seconds": dt, "flops": flops, "intensity": flops / wbytes,
                     "achieved_tflops": flops / dt / 1e12, "achieved_weight_gbs": wbytes / dt / 1e9})
    return rows


# ------------------------------------------------------------------ judge
def judge_profile(model_name, quants, pairs, device, out, batches, base_params):
    from safecache.judge import make_judge
    timing, roof = [], []
    for q in quants:
        if q != "none" and not str(device).startswith("cuda"):
            print(f"  judge {q}: needs CUDA, skipped")
            continue
        dtype = "fp16" if str(device).startswith("cuda") else "fp32"
        try:
            j = make_judge(model_name, backend="hf", device=device, dtype=dtype, quant=q)
        except Exception as e:  # noqa: BLE001
            print(f"  judge {q}: failed to load ({e})")
            continue
        if base_params[0] is None:
            base_params[0] = sum(p.numel() for p in j.model.parameters())
        params = base_params[0]
        wbytes = j.weights_mb() * 1e6
        avg_tokens = float(np.mean([len(j.tok(j.prompt(a, b))["input_ids"]) for a, b in pairs[:64]]))
        j.score(pairs[:4], batch_size=4)       # warm-up
        for b in batches:
            lat = []
            for k in range(max(5, 40 // b)):
                chunk = [pairs[(k * b + i) % len(pairs)] for i in range(b)]
                sync(device)
                t0 = time.perf_counter()
                j.score(chunk, batch_size=b)
                sync(device)
                lat.append(time.perf_counter() - t0)
            dt = float(np.median(lat))
            flops = 2 * params * avg_tokens * b
            timing.append({"stage": f"judge {j.tag}", "batch": b, "p50_ms": 1000 * dt, "p95_ms": 1000 * pct(lat, 95),
                           "p99_ms": 1000 * pct(lat, 99), "pairs_per_s": b / dt})
            roof.append({"component": f"judge {j.tag}", "batch": b, "tokens": avg_tokens * b, "params": params,
                         "weight_bytes": wbytes, "seconds": dt, "flops": flops, "intensity": flops / wbytes,
                         "achieved_tflops": flops / dt / 1e12, "achieved_weight_gbs": wbytes / dt / 1e9})
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if str(device).startswith("cuda") else [])
        with profile(activities=acts) as prof:
            for a, b in pairs[:5]:
                with record_function("judge_forward_b1"):
                    j.score([(a, b)], batch_size=1)
        prof.export_chrome_trace(str(out / "traces" / f"judge_{j.tag}_b1.json"))
        key = "cuda_time_total" if str(device).startswith("cuda") else "cpu_time_total"
        (out / f"ops_judge_{j.tag}.txt").write_text(prof.key_averages().table(sort_by=key, row_limit=30),
                                                    encoding="utf-8")
        del j
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return timing, roof


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/h200_shared_149.yaml")
    ap.add_argument("--device")
    ap.add_argument("--dtypes", nargs="+", default=["fp32", "bf16"], help="embedder precisions to profile")
    ap.add_argument("--queries", type=int, default=200, help="paraphrase queries timed per precision")
    ap.add_argument("--encoder-batches", type=int, nargs="+", default=[1, 8, 32, 128])
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-1.5B-Instruct", help="'' to skip the judge")
    ap.add_argument("--judge-quants", nargs="+", default=["none", "int8", "nf4"])
    ap.add_argument("--judge-batches", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--out")
    args = ap.parse_args()

    base = apply_overrides(load_config(args.config), args.device)
    device = resolve_device(base["runtime"]["device"])
    out = Path(args.out) if args.out else Path(base["paths"]["results"]) / "profile"
    (out / "traces").mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(base["paths"]["miss_answers"])
    queries = [(r["qid"], p) for r in rows for p in r.get("paraphrases", [])][:args.queries]
    pairs = [(p, r["question"]) for r in rows for p in r.get("paraphrases", [])]

    peaks = measure_peaks(device)
    print("peaks:", json.dumps(peaks))

    timing, roof = [], []
    for dt in args.dtypes:
        cfg = copy.deepcopy(base)
        cfg["runtime"]["dtype"] = dt
        try:
            embedder = make_embedder(cfg)
        except Exception as e:  # noqa: BLE001
            print(f"embedder {dt}: failed ({e})")
            continue
        embedder.warm_up()
        cache, auth, ver, table, scope = build_warm_cache(cfg, embedder, rows)
        t = hit_path(cfg, embedder, cache, auth, ver, table, scope, queries, device,
                     trace_path=out / "traces" / f"hit_path_embed_{dt}.json")
        for stage, vals in t.items():
            a = np.array(vals) * 1000
            timing.append({"stage": f"{stage}", "embed_dtype": dt, "n": len(a), "p50_ms": pct(a, 50),
                           "p95_ms": pct(a, 95), "p99_ms": pct(a, 99), "mean_ms": float(a.mean()) if len(a) else None})
        roof += encoder_roofline(embedder, [q for _, q in queries[:64]], dt, device, args.encoder_batches)
        print(f"embed {dt}: p50 embed {pct(np.array(t['embed']) * 1000, 50):.2f} ms, "
              f"lookup {pct(np.array(t['lookup']) * 1000, 50):.3f} ms, hits {len(t['hit'])}/{len(queries)}")
        del embedder, cache
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    if args.judge_model:
        jt, jr = judge_profile(args.judge_model, args.judge_quants, pairs, device, out, args.judge_batches, [None])
        timing += [{**r, "embed_dtype": ""} for r in jt]
        roof += jr

    for name, data in (("timings.csv", timing), ("roofline.csv", roof)):
        if data:
            keys = list(dict.fromkeys(k for r in data for k in r))
            with (out / name).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(data)
    (out / "peaks.json").write_text(json.dumps({**peaks, "runtime": runtime_info(device),
                                                "judge_model": args.judge_model}, indent=1), encoding="utf-8")

    # where the time goes: p50 per stage
    hp = [r for r in timing if r["stage"] in ("embed", "lookup", "recheck")]
    if hp:
        fig, ax = plt.subplots(figsize=(7, 4))
        dts = list(dict.fromkeys(r["embed_dtype"] for r in hp))
        bottom = np.zeros(len(dts))
        for k, st in enumerate(("embed", "lookup", "recheck")):
            vals = np.array([next((r["p50_ms"] for r in hp if r["stage"] == st and r["embed_dtype"] == d), 0) for d in dts])
            ax.bar(dts, vals, bottom=bottom, label=st, color=f"C{k}")
            bottom += vals
        jb1 = [r for r in timing if r["stage"].startswith("judge") and r["batch"] == 1]
        for r in jb1:
            ax.bar(r["stage"].replace("judge ", "+judge\n"), r["p50_ms"], color="C3")
        ax.set_ylabel("p50 latency (ms)")
        ax.set_title("Cache hit path per stage (p50) and judge forward, batch 1")
        ax.legend()
        plt.xticks(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "hit_path.png", dpi=150)
        plt.close(fig)
    if roof:
        fig, ax = plt.subplots(figsize=(7.5, 5))
        I = np.logspace(-1, 4, 200)
        bw = peaks.get("copy_bandwidth_gbs")
        for k, key in enumerate(("matmul_bf16_tflops", "matmul_fp32_tflops")):
            if bw and key in peaks:
                ax.plot(I, np.minimum(peaks[key], bw * I / 1000), "k-" if k == 0 else "k--", lw=1,
                        label=f"roof: {key.split('_')[1]} {peaks[key]:.0f} TFLOP/s, {bw:.0f} GB/s")
        for k, comp in enumerate(dict.fromkeys(r["component"] for r in roof)):
            pts = [r for r in roof if r["component"] == comp]
            ax.plot([r["intensity"] for r in pts], [r["achieved_tflops"] for r in pts], "o-", ms=4,
                    color=f"C{k}", label=comp)
            for r in pts:
                ax.annotate(f"b{r['batch']}", (r["intensity"], r["achieved_tflops"]), fontsize=6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("arithmetic intensity (FLOP per weight byte, log)")
        ax.set_ylabel("achieved TFLOP/s (log)")
        ax.set_title("Roofline: encoder and judge forward passes (estimate)")
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(out / "roofline.png", dpi=150)
        plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
