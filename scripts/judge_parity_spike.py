"""Spike: does the vLLM judge give the same P(Yes) as the Hugging Face judge? Run this FIRST on a CUDA machine.

Needs no BGE-M3 and no scorer: it takes paraphrase pairs and look-alike pairs straight from miss_answers.jsonl.
Run each backend in its own process (vLLM wants the GPU to itself), then compare the two JSON files:

  python -m scripts.judge_parity_spike run --backend hf   --model Qwen/Qwen2.5-1.5B-Instruct --out results/gcp_l4/spike/hf.json
  python -m scripts.judge_parity_spike run --backend vllm --model Qwen/Qwen2.5-1.5B-Instruct --out results/gcp_l4/spike/vllm.json
  python -m scripts.judge_parity_spike compare results/gcp_l4/spike/hf.json results/gcp_l4/spike/vllm.json

Pass criteria for fp16 (written down before running): max |difference in P(Yes)| < 0.02, decision flips at 0.5 <= 1%,
Spearman > 0.99, and zero missing Yes/No logprobs. If it fails, do not build further on the vLLM path.
"""
import argparse
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np

from safecache.config import load_config
from safecache.judge import gpu_memory_used_mb, make_judge
from safecache.providers import read_jsonl


def build_pairs(cfg, n, seed=0):
    from scripts.eval_scorers import families, phrasings
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam = families(rows)
    by_q = {r["qid"]: phrasings(r) for r in rows}
    para = [(a, b, 1) for qs in by_q.values() for a, b in itertools.permutations(qs, 2)]
    look = []
    for q1, q2 in itertools.permutations(by_q, 2):
        if fam[q1] == fam[q2]:
            look += [(a, b, 0) for a in by_q[q1] for b in by_q[q2]]
    rng = random.Random(seed)
    half = n // 2
    pairs = rng.sample(para, min(half, len(para))) + rng.sample(look, min(n - half, len(look)))
    return pairs


def run(args):
    cfg = load_config(args.config)
    pairs = build_pairs(cfg, args.n)
    hint = (cfg.get("judge") or {}).get("domain_hint")
    jc = cfg.get("judge") or {}
    gpu = args.gpu_mem_util if args.gpu_mem_util is not None else jc.get("gpu_memory_utilization", 0.80)
    mlen = args.max_model_len if args.max_model_len is not None else jc.get("max_model_len", 1024)
    t0 = time.perf_counter()
    judge = make_judge(args.model, backend=args.backend, device=args.device, dtype=args.dtype, domain_hint=hint,
                       quant=args.quant, gpu_memory_utilization=gpu, max_model_len=mlen)
    load_s = time.perf_counter() - t0
    qa = [(a, b) for a, b, _ in pairs]
    judge.score(qa[:8], batch_size=8)                                    # warm-up
    t0 = time.perf_counter()
    p = judge.score(qa, batch_size=args.batch_size)
    bulk_s = time.perf_counter() - t0
    lat = [judge.timed_score_one(a, b)[1] * 1000 for a, b in qa[:50]]
    out = {"info": judge.info(), "load_s": load_s, "n": len(qa), "pairs_per_s": len(qa) / bulk_s,
           "batch1_p50_ms": float(np.percentile(lat, 50)), "batch1_p95_ms": float(np.percentile(lat, 95)),
           "gpu_used_mb": gpu_memory_used_mb(), "missing_logprobs": getattr(judge, "n_missing", None),
           "pairs": [{"a": a, "b": b, "same": s, "p_yes": pp} for (a, b, s), pp in zip(pairs, p)]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "pairs"}, indent=1))
    mean_same = np.mean([x["p_yes"] for x in out["pairs"] if x["same"]])
    mean_look = np.mean([x["p_yes"] for x in out["pairs"] if not x["same"]])
    print(f"mean P(Yes): paraphrases {mean_same:.3f}, look-alikes {mean_look:.3f} (should be clearly higher for paraphrases)")


def compare(args):
    from scipy.stats import spearmanr
    a, b = (json.loads(Path(f).read_text(encoding="utf-8")) for f in (args.a, args.b))
    assert [(x["a"], x["b"]) for x in a["pairs"]] == [(x["a"], x["b"]) for x in b["pairs"]], "different pair sets"
    pa, pb = np.array([x["p_yes"] for x in a["pairs"]]), np.array([x["p_yes"] for x in b["pairs"]])
    d = np.abs(pa - pb)
    res = {"a": a["info"]["tag"], "b": b["info"]["tag"], "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
           "flips@0.5": float(((pa >= 0.5) != (pb >= 0.5)).mean()), "spearman": float(spearmanr(pa, pb).statistic),
           "missing_logprobs_b": b.get("missing_logprobs")}
    res["PASS"] = bool(res["max_abs_diff"] < 0.02 and res["flips@0.5"] <= 0.01 and res["spearman"] > 0.99
                       and not res["missing_logprobs_b"])
    print(json.dumps(res, indent=1))
    for k in ("n", "load_s", "pairs_per_s", "batch1_p50_ms", "batch1_p95_ms", "gpu_used_mb"):
        print(f"{k:15} {a['info']['tag']}: {a.get(k)}    {b['info']['tag']}: {b.get(k)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", default="configs/default.yaml")
    r.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    r.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    r.add_argument("--quant", default="none")
    r.add_argument("--gpu-mem-util", type=float, default=None, help="default: judge.gpu_memory_utilization in the config, else 0.80")
    r.add_argument("--max-model-len", type=int, default=None, help="default: judge.max_model_len in the config, else 1024")
    r.add_argument("--batch-size", type=int, default=16)
    r.add_argument("--n", type=int, default=200)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap_args = ap.parse_args()
    run(args) if ap_args.cmd == "run" else compare(args)


if __name__ == "__main__":
    main()
