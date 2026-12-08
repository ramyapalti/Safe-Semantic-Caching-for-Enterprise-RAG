"""Gate 3 experiment: learned scorer for the clear cases, an LLM judge for the unclear band.

Policy for each query (top_k candidates from the dense prefilter, scored by the learned scorer):
  best probability p >= hi        -> serve (the scorer is sure)
  lo <= p < hi                    -> ask the judge about the best candidate; serve if P(Yes) >= tau
  p < lo                          -> miss

Scorer probabilities are family-grouped cross-validated (no pair is scored by a model that saw its
families). The judge is used zero-shot, so it never saw our data either.

Every ordered pair (new question, cached question) with scorer probability >= P_MIN is judged once
in batches and cached on disk, so the replay over many (lo, hi, tau) settings is instant. Request-path
latency is measured separately with batches of one (and of five, the top-k).

The judge backend and precision are arguments, so the same script covers a Mac, the GCP L4 and the H200:
  python -m scripts.eval_judge --model Qwen/Qwen3-0.6B                                  # Mac, fp16
  python -m scripts.eval_judge --config configs/gcp_l4.yaml --device cuda:0 \
      --model Qwen/Qwen2.5-1.5B-Instruct --backend hf --quant int8
  python -m scripts.eval_judge --config configs/gcp_l4.yaml --device cuda:0 \
      --model Qwen/Qwen2.5-1.5B-Instruct --backend vllm --quant fp8
Pair scores are cached per (model, backend, precision, prompt) so reruns and quantization comparisons
(scripts/eval_judge_quant.py) reuse them.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from safecache.config import load_config
from safecache.judge import gpu_memory_used_mb, gpu_utilization_pct, make_judge
from safecache.scorer import FEATURES, LearnedScorer
from scripts.eval_scorers import TOP_K, learned_scores, load_setup, pick_device

P_MIN = 0.3
CAPS = [0.01, 0.02, 0.05]
OUT = Path("results/local/judge")


def replay_policy(order, S, J, D, owner, lo, hi, tau):
    stored = []
    correct = wrong = judged = 0
    for i in order:
        hit = None
        if stored:
            st = np.asarray(stored)
            top = st[np.argsort(-D[i, st], kind="stable")[:TOP_K]]
            sc = S[i, top]
            b = int(np.argmax(sc))
            p, j = sc[b], top[b]
            if p >= hi:
                hit = j
            elif p >= lo:
                judged += 1
                if J[i, j] >= tau:
                    hit = j
        if hit is None:
            stored.append(i)
        elif owner[hit] == owner[i]:
            correct += 1
        else:
            wrong += 1
    return correct, wrong, judged


def pairs_to_judge(S):
    """Every ordered pair (i, j) the policy could ask the judge about."""
    n = S.shape[0]
    return [(i, j) for i in range(n) for j in range(n) if i != j and S[i, j] >= P_MIN]


def judge_scores(judge, texts, need, cache_dir, batch_size, log=print):
    """P(Yes) for every pair in `need`, from the on-disk cache where possible. Returns the (n, n) matrix J."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / cache_name(judge)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    key = lambda i, j: f"{texts[i]}\t{texts[j]}"
    todo = [(i, j) for i, j in need if key(i, j) not in cache]
    log(f"{len(need)} ordered pairs with scorer p >= {P_MIN}; {len(todo)} not judged yet ({cache_path.name})")
    t0 = time.perf_counter()
    for start in range(0, len(todo), 256):
        chunk = todo[start:start + 256]
        ps = judge.score([(texts[i], texts[j]) for i, j in chunk], batch_size=batch_size)
        for (i, j), p in zip(chunk, ps):
            cache[key(i, j)] = p
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        done = start + len(chunk)
        log(f"  judged {done}/{len(todo)} ({done / (time.perf_counter() - t0):.1f} pairs/s)")
    n = len(texts)
    J = np.full((n, n), np.nan)
    for i, j in need:
        J[i, j] = cache[key(i, j)]
    return J, {"pairs_per_s": (len(todo) / (time.perf_counter() - t0)) if todo else None}


def cache_name(judge):
    return f"cache_{judge.name.replace('/', '_')}_{judge.tag}_{judge.prompt_id}.json"


def measure_latency(judge, texts, need, device):
    """Request-path latency in ms: batch of one, and a batch of TOP_K pairs. Warm-up first."""
    rng = np.random.default_rng(0)
    sample = [need[k] for k in rng.choice(len(need), size=min(60, len(need)), replace=False)]
    for i, j in sample[:5]:
        judge.timed_score_one(texts[i], texts[j])
    busy = gpu_utilization_pct()
    if busy:
        print(f"WARNING: GPU is {busy:.0f}% busy before the timed run; latency will be noisy (shared GPU?)")
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    lat = [judge.timed_score_one(texts[i], texts[j])[1] * 1000 for i, j in sample]
    k_lat = []
    for s in range(0, len(sample) - TOP_K + 1, TOP_K):
        group = [(texts[i], texts[j]) for i, j in sample[s:s + TOP_K]]
        t0 = time.perf_counter()
        judge.score(group, batch_size=TOP_K)
        k_lat.append((time.perf_counter() - t0) * 1000)
    pct = lambda a, q: float(np.percentile(a, q))
    out = {"batch1_p50_ms": pct(lat, 50), "batch1_p95_ms": pct(lat, 95), "batch1_p99_ms": pct(lat, 99),
           f"batch{TOP_K}_p50_ms": pct(k_lat, 50), f"batch{TOP_K}_p95_ms": pct(k_lat, 95)}
    out["p50_ms"], out["p95_ms"] = out["batch1_p50_ms"], out["batch1_p95_ms"]   # keys the first version wrote
    if str(device).startswith("cuda") and torch.cuda.is_available():
        out["torch_peak_alloc_mb"] = torch.cuda.max_memory_allocated() / 1e6
    out["gpu_used_mb_nvidia_smi"] = gpu_memory_used_mb()
    out["gpu_util_before_timing_pct"] = busy
    return out


def judge_quality(need, S, J, owner, fam_of):
    ii, jj = np.array([p[0] for p in need]), np.array([p[1] for p in need])
    y = (owner[ii] == owner[jj]).astype(int)
    fam = np.array([fam_of[q] for q in owner])
    look = (fam[ii] == fam[jj]) & (y == 0)
    jv, sv = J[ii, jj], S[ii, jj]
    return {"pairs": len(need), "same_question": int(y.sum()), "lookalike_pairs": int(look.sum()),
            "auc_judge": float(roc_auc_score(y, jv)), "auc_scorer": float(roc_auc_score(y, sv)),
            "yes_rate_same_question_at_0.5": float((jv[y == 1] >= 0.5).mean()),
            "yes_rate_lookalike_at_0.5": float((jv[look] >= 0.5).mean()) if look.any() else None,
            "yes_rate_other_different_at_0.5": float((jv[(y == 0) & ~look] >= 0.5).mean())}


def policy_grid(S, J, D, owner, orders, scorer_thresholds, judge_p50_ms):
    """Replay every (hi, lo, tau). hi comes from the scorer's Learn-then-Test thresholds."""
    # the 3 Learn-then-Test thresholds plus a finer sweep, so "scorer alone" can reach the 5% cap too
    his = sorted({v for v in scorer_thresholds.values() if v is not None} | {1.01, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97}, reverse=True)
    rows = []
    for hi in his:
        for lo in [hi, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            if lo > hi:
                continue
            for tau in ([1.0] if lo == hi else [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]):
                r = np.array([replay_policy(o, S, J, D, owner, lo, hi, tau) for o in orders]) / len(orders[0])
                rows.append({"hi": hi, "lo": lo, "tau": tau, "correct": float(r[:, 0].mean()),
                             "wrong": float(r[:, 1].mean()), "judge_rate": float(r[:, 2].mean()),
                             "added_ms": float(r[:, 2].mean() * judge_p50_ms)})
    return rows


def best_by_cap(rows):
    best = {}
    for cap in CAPS:
        ok = [r for r in rows if r["wrong"] <= cap]
        alone = [r for r in ok if r["lo"] == r["hi"]]
        best[str(cap)] = {"scorer_alone": max(alone, key=lambda r: r["correct"]) if alone else None,
                          "scorer_plus_judge": max(ok, key=lambda r: r["correct"]) if ok else None}
    return best


def print_best(best):
    print("\nbest correct-hit rate under each wrong-hit cap (in-sample choice of lo, hi, tau):")
    for cap, b in best.items():
        a, j = b["scorer_alone"], b["scorer_plus_judge"]
        fa = f"{a['correct']:.1%} correct / {a['wrong']:.1%} wrong" if a else "none"
        fj = (f"{j['correct']:.1%} correct / {j['wrong']:.1%} wrong, judge on {j['judge_rate']:.1%} of queries "
              f"(lo {j['lo']}, hi {j['hi']:.3f}, tau {j['tau']}), +{j['added_ms']:.1f} ms per query on average"
              if j else "none")
        print(f"  cap {float(cap):4.0%}  scorer alone: {fa}\n             scorer + judge: {fj}")


def prepare(args):
    """Load the questions and the cross-validated scorer once. Shared with scripts/eval_judge_quant.py."""
    device = pick_device(args.device)
    cfg = load_config(args.config)
    setup = load_setup(device, cfg)
    print("scoring pairs with the cross-validated learned scorer ...")
    S, _ = learned_scores(setup["F"], setup["owner"], setup["fam_of"], FEATURES)
    if device == "mps":
        torch.mps.empty_cache()
    elif str(device).startswith("cuda"):
        torch.cuda.empty_cache()    # give BGE-M3's GPU memory back before the judge (vLLM checks free memory)
    return device, cfg, setup, S


def add_judge_args(ap):
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="auto", help="auto picks mps/cpu; on a GPU server pass cuda:0")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--quant", default="none", help="hf: none|int8|nf4|ckpt   vllm: none|fp8|awq|gptq|bitsandbytes|ckpt")
    ap.add_argument("--gpu-mem-util", type=float, default=None,
                    help="vllm only: share of the WHOLE GPU it may take. Default: judge.gpu_memory_utilization from the config, else 0.80")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="vllm only: longest prompt+output in tokens. Default: judge.max_model_len from the config, else 1024")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default=str(OUT), help="results folder, e.g. results/gcp_l4/judge")


def judge_settings(args, cfg):
    """GPU-dependent settings: a command-line flag wins, then the config (gcp_l4 / gcp_h200 / h200_shared), then a default."""
    j = cfg.get("judge") or {}
    gpu = args.gpu_mem_util if args.gpu_mem_util is not None else j.get("gpu_memory_utilization", 0.80)
    mlen = args.max_model_len if args.max_model_len is not None else j.get("max_model_len", 1024)
    return gpu, mlen


def build_judge(args, cfg, device):
    hint = (cfg.get("judge") or {}).get("domain_hint")
    gpu, mlen = judge_settings(args, cfg)
    print(f"judge settings: backend {args.backend}, quant {args.quant}, vllm gpu share {gpu}, max_model_len {mlen}")
    return make_judge(args.model, backend=args.backend, device=device, dtype=args.dtype, domain_hint=hint,
                      quant=args.quant, gpu_memory_utilization=gpu, max_model_len=mlen)


def main():
    ap = argparse.ArgumentParser()
    add_judge_args(ap)
    ap.add_argument("--scorer", default="configs/scorers/learned_all.json", help="for its LTT thresholds")
    args = ap.parse_args()
    out_dir = Path(args.out)

    device, cfg, setup, S = prepare(args)
    owner, fam_of, texts, orders = setup["owner"], setup["fam_of"], setup["texts"], setup["orders"]
    D = setup["F"]["dense"]
    need = pairs_to_judge(S)

    judge = build_judge(args, cfg, device)
    print("judge:", json.dumps(judge.info()))
    J, speed = judge_scores(judge, texts, need, out_dir, args.batch_size)

    latency = measure_latency(judge, texts, need, device)
    print(f"judge latency, batch of one: p50 {latency['batch1_p50_ms']:.1f} ms, p95 {latency['batch1_p95_ms']:.1f} ms, "
          f"p99 {latency['batch1_p99_ms']:.1f} ms; batch of {TOP_K}: p50 {latency[f'batch{TOP_K}_p50_ms']:.1f} ms")

    quality = judge_quality(need, S, J, owner, fam_of)
    print("judge quality:", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in quality.items()}))

    sc = LearnedScorer.load(args.scorer)
    rows = policy_grid(S, J, D, owner, orders, sc.thresholds, latency["p50_ms"])
    best = best_by_cap(rows)
    print_best(best)

    from safecache.device import runtime_info
    stamp = f"{datetime.now():%Y-%m-%d_%H%M%S}_{args.model.replace('/', '_')}_{judge.tag}"
    out = out_dir / f"{stamp}.json"
    out.write_text(json.dumps({"judge": judge.info(), "device": device, "runtime": runtime_info(device),
                               "vllm_missing_logprobs": getattr(judge, "n_missing", None), "p_min": P_MIN,
                               "domain_hint": (cfg.get("judge") or {}).get("domain_hint"),
                               "system_prompt": judge.system, "scoring_speed": speed,
                               "latency": latency, "quality": quality, "best": best, "grid": rows},
                              indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
