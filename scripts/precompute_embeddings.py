"""Does moving BGE-M3 to the GPU (or to lower precision) change any cache decision?

Encodes every phrasing in miss_answers.jsonl once per precision, saves the vectors (usable with
--embeddings), and compares each set with a CPU fp32 reference: same-text cosine, drift of every
pairwise similarity, and how many phrasing pairs land on the other side of each threshold.

Usage: python -m scripts.precompute_embeddings --config configs/h200.yaml --dtypes fp32 tf32 bf16 fp16
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from safecache.config import apply_overrides, load_config
from safecache.device import DTYPES, resolve_device, runtime_info
from safecache.embed import Embedder
from safecache.providers import normalize, read_jsonl

THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.98]


def encode(model_path, device, dtype, texts):
    emb = Embedder(model_path, device=device, dtype=dtype)
    vecs = emb.encode(texts)
    del emb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return vecs


def compare(ref, test):
    iu = np.triu_indices(len(ref), 1)
    s_ref, s_test = (ref @ ref.T)[iu], (test @ test.T)[iu]
    drift = np.abs(s_ref - s_test)
    return {
        "min_same_text_cosine": float(np.sum(ref * test, axis=1).min()),
        "max_pair_similarity_drift": float(drift.max()),
        "mean_pair_similarity_drift": float(drift.mean()),
        "pairs": int(len(drift)),
        "threshold_flips": {f"{t:.2f}": int(np.sum((s_ref >= t) != (s_test >= t))) for t in THRESHOLDS},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/h200.yaml")
    ap.add_argument("--dtypes", nargs="+", choices=DTYPES, default=["fp32", "bf16"])
    ap.add_argument("--no-cpu-reference", action="store_true")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config))
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    texts = [t for r in rows for t in [r["question"], *r.get("paraphrases", [])]]
    keys = np.array([normalize(t) for t in texts])
    model_path = cfg["embedding"]["model_path"]
    device = resolve_device(cfg["runtime"]["device"])
    kind = device.split(":")[0]
    out = Path(cfg["paths"]["results"]) / "embeddings"
    out.mkdir(parents=True, exist_ok=True)

    sets = {}
    if not args.no_cpu_reference:
        print("encoding on CPU (fp32 reference)...", flush=True)
        sets["cpu_fp32"] = encode(model_path, "cpu", "fp32", texts)
    for dtype in args.dtypes:
        if kind == "cpu" and "cpu_fp32" in sets:
            continue
        print(f"encoding on {device} ({dtype})...", flush=True)
        sets[f"{kind}_{dtype}"] = encode(model_path, device, dtype, texts)
    for name, vecs in sets.items():
        np.savez(out / f"{name}.npz", texts=keys, vectors=vecs)

    ref = "cpu_fp32" if "cpu_fp32" in sets else next(iter(sets))
    report = {"reference": ref, "phrasings": len(texts), "runtime": runtime_info(device),
              "comparisons": {n: compare(sets[ref], v) for n, v in sets.items() if n != ref}}
    (out / "parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{len(texts)} phrasings, reference = {ref}")
    for name, c in report["comparisons"].items():
        flips = c["threshold_flips"]
        print(f"  {name:10} min same-text cos {c['min_same_text_cosine']:.6f} | "
              f"max pair drift {c['max_pair_similarity_drift']:.2e} | "
              f"pairs flipped at 0.80/0.85/0.90: {flips['0.80']}/{flips['0.85']}/{flips['0.90']}")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()