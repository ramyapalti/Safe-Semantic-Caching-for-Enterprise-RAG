"""Gate 3 experiment: learned scorer for the clear cases, an LLM judge for the unclear band.

Policy for each query (top_k candidates from the dense prefilter, scored by the learned scorer):
  best probability p >= hi        -> serve (the scorer is sure)
  lo <= p < hi                    -> ask the judge about the best candidate; serve if P(Yes) >= tau
  p < lo                          -> miss

Scorer probabilities are family-grouped cross-validated (no pair is scored by a model that saw its
families). The judge is used zero-shot, so it never saw our data either.

Every ordered pair (new question, cached question) with scorer probability >= P_MIN is judged once
in batches and cached on disk, so the replay over many (lo, hi, tau) settings is instant. Request-path
latency is measured separately with batches of one.

Usage:
  python -m scripts.eval_judge --model Qwen/Qwen3-0.6B
  python -m scripts.eval_judge --model Qwen/Qwen2.5-1.5B-Instruct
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
from safecache.judge import Judge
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--scorer", default="configs/scorers/learned_all.json", help="for its LTT thresholds")
    args = ap.parse_args()
    device = pick_device(args.device)

    cfg = load_config(args.config)
    hint = (cfg.get("judge") or {}).get("domain_hint")
    setup = load_setup(device, cfg)
    owner, fam_of, texts, F, orders = setup["owner"], setup["fam_of"], setup["texts"], setup["F"], setup["orders"]
    D = F["dense"]
    print("scoring pairs with the cross-validated learned scorer ...")
    S, _ = learned_scores(F, owner, fam_of, FEATURES)
    if device == "mps":
        torch.mps.empty_cache()

    # ---- judge every pair the policy could ask about
    n = len(texts)
    need = [(i, j) for i in range(n) for j in range(n) if i != j and S[i, j] >= P_MIN]
    OUT.mkdir(parents=True, exist_ok=True)
    judge = Judge(args.model, device=device, dtype=args.dtype, domain_hint=hint)
    cache_path = OUT / f"cache_{args.model.replace('/', '_')}_{args.dtype}_{judge.prompt_id}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    key = lambda i, j: f"{texts[i]}\t{texts[j]}"
    todo = [(i, j) for i, j in need if key(i, j) not in cache]
    print(f"{len(need)} ordered pairs with scorer p >= {P_MIN}; {len(todo)} not judged yet")

    t0 = time.perf_counter()
    for start in range(0, len(todo), 256):
        chunk = todo[start:start + 256]
        ps = judge.score([(texts[i], texts[j]) for i, j in chunk], batch_size=args.batch_size)
        for (i, j), p in zip(chunk, ps):
            cache[key(i, j)] = p
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        done = start + len(chunk)
        print(f"  judged {done}/{len(todo)} ({done / (time.perf_counter() - t0):.1f} pairs/s)", flush=True)
    J = np.full((n, n), np.nan)
    for i, j in need:
        J[i, j] = cache[key(i, j)]

    # ---- request-path latency: batch of one
    rng = np.random.default_rng(0)
    sample = [need[k] for k in rng.choice(len(need), size=min(60, len(need)), replace=False)]
    for i, j in sample[:5]:
        judge.timed_score_one(texts[i], texts[j])                     # warm up
    lat = [judge.timed_score_one(texts[i], texts[j])[1] * 1000 for i, j in sample]
    latency = {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95))}
    print(f"judge latency, batch of one on {device}: p50 {latency['p50_ms']:.1f} ms, p95 {latency['p95_ms']:.1f} ms")

    # ---- judge quality on the pairs it sees
    ii, jj = np.array([p[0] for p in need]), np.array([p[1] for p in need])
    y = (owner[ii] == owner[jj]).astype(int)
    fam = np.array([fam_of[q] for q in owner])
    look = (fam[ii] == fam[jj]) & (y == 0)
    jv, sv = J[ii, jj], S[ii, jj]
    quality = {"pairs": len(need), "same_question": int(y.sum()), "lookalike_pairs": int(look.sum()),
               "auc_judge": float(roc_auc_score(y, jv)), "auc_scorer": float(roc_auc_score(y, sv)),
               "yes_rate_same_question_at_0.5": float((jv[y == 1] >= 0.5).mean()),
               "yes_rate_lookalike_at_0.5": float((jv[look] >= 0.5).mean()) if look.any() else None,
               "yes_rate_other_different_at_0.5": float((jv[(y == 0) & ~look] >= 0.5).mean())}
    print("judge quality:", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in quality.items()}))

    # ---- replay the policy
    sc = LearnedScorer.load(args.scorer)
    his = sorted({v for v in sc.thresholds.values() if v is not None} | {1.01}, reverse=True)
    rows = []
    for hi in his:
        for lo in [hi, 0.3, 0.5, 0.7, 0.9]:
            if lo > hi:
                continue
            for tau in ([1.0] if lo == hi else [0.5, 0.8, 0.9, 0.95, 0.99]):
                r = np.array([replay_policy(o, S, J, D, owner, lo, hi, tau) for o in orders]) / len(orders[0])
                rows.append({"hi": hi, "lo": lo, "tau": tau, "correct": float(r[:, 0].mean()),
                             "wrong": float(r[:, 1].mean()), "judge_rate": float(r[:, 2].mean()),
                             "added_ms": float(r[:, 2].mean() * latency["p50_ms"])})
    best = {}
    for cap in CAPS:
        ok = [r for r in rows if r["wrong"] <= cap]
        alone = [r for r in ok if r["lo"] == r["hi"]]
        best[str(cap)] = {"scorer_alone": max(alone, key=lambda r: r["correct"]) if alone else None,
                          "scorer_plus_judge": max(ok, key=lambda r: r["correct"]) if ok else None}
    print("\nbest correct-hit rate under each wrong-hit cap (in-sample choice of lo, hi, tau):")
    for cap, b in best.items():
        a, j = b["scorer_alone"], b["scorer_plus_judge"]
        fa = f"{a['correct']:.1%} correct / {a['wrong']:.1%} wrong" if a else "none"
        fj = (f"{j['correct']:.1%} correct / {j['wrong']:.1%} wrong, judge on {j['judge_rate']:.1%} of queries "
              f"(lo {j['lo']}, hi {j['hi']:.3f}, tau {j['tau']}), +{j['added_ms']:.1f} ms per query on average"
              if j else "none")
        print(f"  cap {float(cap):4.0%}  scorer alone: {fa}\n             scorer + judge: {fj}")

    out = OUT / f"{datetime.now():%Y-%m-%d_%H%M%S}_{args.model.replace('/', '_')}_{args.dtype}.json"
    out.write_text(json.dumps({"model": args.model, "dtype": args.dtype, "device": device, "p_min": P_MIN,
                               "prompt_id": judge.prompt_id, "domain_hint": hint, "system_prompt": judge.system,
                               "latency_batch1": latency, "quality": quality, "best": best, "grid": rows},
                              indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
