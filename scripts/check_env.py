"""Check the machine before benchmarking: packages, GPU, other GPU users, model, data, and a tiny end-to-end test.

Prints one PASS / WARN / FAIL line per check and saves the details to <results>/env_report.json.
Exit code 1 if anything FAILs.

Usage: python -m scripts.check_env --config configs/h200.yaml
"""
import argparse
import importlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from safecache.config import apply_overrides, load_config

REPORT = {"checks": []}
FAILED = False


def check(name, status, detail="", **data):
    global FAILED
    FAILED = FAILED or status == "FAIL"
    print(f"{status:4}  {name}" + (f": {detail}" if detail else ""), flush=True)
    REPORT["checks"].append({"name": name, "status": status, "detail": detail, **data})


def nvidia_smi(query, kind="gpu"):
    try:
        out = subprocess.check_output(["nvidia-smi", f"--query-{kind}={query}", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=20)
        return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]
    except Exception:
        return None


def check_packages():
    versions = {}
    for mod in ["numpy", "yaml", "torch", "faiss", "sentence_transformers", "pandas", "matplotlib"]:
        try:
            m = importlib.import_module(mod)
            versions[mod] = getattr(m, "__version__", "ok")
        except Exception as e:
            check(f"import {mod}", "FAIL", f"{type(e).__name__}: {e}")
    if len(versions) == 7:
        check("packages", "PASS", ", ".join(f"{k} {v}" for k, v in versions.items()), versions=versions)
    REPORT["python"] = platform.python_version()
    REPORT["platform"] = platform.platform()


def check_gpu(device):
    import torch
    if not device.startswith("cuda"):
        check("GPU", "WARN", f"config device resolves to {device}; GPU runs need runtime.device auto or cuda")
        return False
    if not torch.cuda.is_available():
        check("GPU", "FAIL", f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) cannot see a GPU. "
                             "See docs/H200.MD, Part 9")
        return False
    idx = torch.device(device).index or 0
    p = torch.cuda.get_device_properties(idx)
    free, total = torch.cuda.mem_get_info(idx)
    gpu = {"name": p.name, "count": torch.cuda.device_count(), "memory_gb": round(total / 1e9, 1),
           "free_gb": round(free / 1e9, 1), "compute_capability": f"{p.major}.{p.minor}",
           "torch": torch.__version__, "torch_cuda": torch.version.cuda}
    smi = nvidia_smi("driver_version")
    gpu["driver"] = smi[0][0] if smi else None
    REPORT["gpu"] = gpu
    check("GPU", "PASS", f"{gpu['count']}x {p.name}, {gpu['memory_gb']} GB, driver {gpu['driver']}, "
                         f"torch {torch.__version__} built for CUDA {torch.version.cuda}")
    status = "PASS" if free / total > 0.5 else "WARN"
    check("GPU free memory", status, f"{gpu['free_gb']} of {gpu['memory_gb']} GB free "
                                     "(BGE-M3 needs ~3-4 GB; bench_scaling skips sizes that don't fit)")
    return True


def check_other_gpu_users():
    import os
    apps = nvidia_smi("pid,process_name,used_memory", kind="compute-apps")
    util = nvidia_smi("utilization.gpu")
    if apps is None:
        check("other GPU processes", "WARN", "nvidia-smi query failed")
        return
    others = [a for a in apps if a and a[0].isdigit() and int(a[0]) != os.getpid()]
    REPORT["other_gpu_processes"] = [{"pid": a[0], "name": a[1], "used_mib": a[2]} for a in others]
    REPORT["gpu_utilization_pct"] = util[0][0] if util else None
    if not others:
        check("other GPU processes", "PASS", "none: the GPU is yours, timings are clean")
        return
    names = "; ".join(f"pid {a[0]} {a[1]} ({a[2]} MiB)" for a in others)
    busy = util and util[0][0].isdigit() and int(util[0][0]) > 0
    check("other GPU processes", "WARN",
          f"{names}. GPU utilization now {util[0][0] if util else '?'}%. "
          + ("Someone is computing: timings will be noisy." if busy else
             "Idle right now, but re-check before timed runs (Part 7)."))


def check_matmul(device):
    import torch
    idx = torch.device(device).index or 0
    results = {}
    for name, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        torch.backends.cuda.matmul.allow_tf32 = False
        a = torch.randn(4096, 4096, device=device, dtype=dtype)
        b = torch.randn(4096, 4096, device=device, dtype=dtype)
        for _ in range(3):
            a @ b
        torch.cuda.synchronize(idx)
        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            a @ b
        torch.cuda.synchronize(idx)
        results[name] = round(2 * 4096 ** 3 * reps / (time.perf_counter() - t0) / 1e12, 1)
        del a, b
    torch.cuda.empty_cache()
    REPORT["matmul_tflops"] = results
    check("matmul speed", "PASS", f"fp32 {results['fp32']} TFLOP/s, bf16 {results['bf16']} TFLOP/s "
                                  "(H200 alone: roughly 50+ fp32 and 600+ bf16; much lower = shared or throttled)")


def check_data(cfg):
    paths = cfg["paths"]
    ok = True
    for key in ["acl", "miss_answers"]:
        p = Path(paths[key])
        if not p.exists():
            check(f"data {key}", "FAIL", f"{p} missing. Copy it from your laptop (docs/H200.MD, Part 5)")
            ok = False
            continue
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        try:
            [json.loads(l) for l in lines]
        except Exception as e:
            check(f"data {key}", "FAIL", f"{p} is not valid JSONL: {e}")
            ok = False
            continue
        check(f"data {key}", "PASS", f"{p}, {len(lines)} rows")
    return ok


def check_model(cfg):
    path = Path(cfg["embedding"]["model_path"])
    if not (path / "config.json").exists():
        check("model", "FAIL", f"{path}/config.json missing. Download BGE-M3 (docs/H200.MD, Part 5)")
        return False
    check("model", "PASS", str(path))
    return True


def check_embed_and_store(cfg, device):
    import numpy as np
    from safecache.embed import Embedder
    from safecache.store import TorchFlatIndex, FaissFlatIndex
    dtype = cfg["runtime"]["dtype"]
    try:
        emb = Embedder(cfg["embedding"]["model_path"], device=device, dtype=dtype)
        emb.warm_up(5)
        t0 = time.perf_counter()
        for _ in range(20):
            vecs = emb.encode(["What was the urea price in April 2010?", "How much did potash cost?"])
        ms = (time.perf_counter() - t0) / 20 * 1000
        norms = np.linalg.norm(vecs, axis=1)
        if vecs.shape != (2, cfg["embedding"]["dims"]) or np.abs(norms - 1).max() > 1e-3:
            check("embed", "FAIL", f"bad output: shape {vecs.shape}, norms {norms}")
            return
        REPORT["embed_ms_batch2"] = round(ms, 2)
        check("embed", "PASS", f"{Path(cfg['embedding']['model_path']).name} on {device} ({dtype}): "
                             f"{ms:.1f} ms per call of 2 questions")
    except Exception as e:
        check("embed", "FAIL", f"{type(e).__name__}: {e}")
        return
    try:
        for name, index in [("faiss_cpu", FaissFlatIndex(vecs.shape[1])),
                            ("torch", TorchFlatIndex(vecs.shape[1], device, cfg["store"]["dtype"]))]:
            index.add(vecs[0], 7)
            index.add(vecs[1], 8)
            top = index.search(vecs[0], 2)
            if top[0][0] != 7 or abs(top[0][1] - 1) > 1e-2:
                check(f"store {name}", "FAIL", f"unexpected search result {top}")
            else:
                check(f"store {name}", "PASS", f"top hit {top[0]}")
    except Exception as e:
        check("store", "FAIL", f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/h200.yaml")
    ap.add_argument("--skip-model", action="store_true", help="skip the BGE-M3 load and embed test")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config))
    check("python", "PASS" if sys.version_info >= (3, 10) else "FAIL", platform.python_version())
    check_packages()
    if FAILED:
        return finish(cfg)

    from safecache.device import resolve_device
    try:
        device = resolve_device(cfg["runtime"]["device"])
    except RuntimeError as e:
        check("device", "FAIL", str(e))
        return finish(cfg)
    if check_gpu(device):
        check_other_gpu_users()
        check_matmul(device)
    data_ok = check_data(cfg)
    model_ok = check_model(cfg)
    if model_ok and not args.skip_model:
        check_embed_and_store(cfg, device)
    if not data_ok:
        print("      (data is only needed for the benchmark runs, not for the GPU checks above)")
    finish(cfg)


def finish(cfg):
    out = Path(cfg["paths"]["results"]) / "env_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
    print(f"\n{'SOME CHECKS FAILED' if FAILED else 'all checks passed (WARN lines are informational)'}; "
          f"report saved to {out}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
