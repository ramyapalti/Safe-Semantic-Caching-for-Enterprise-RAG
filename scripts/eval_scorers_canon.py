"""Scorers before the judge, on the 'canonical cache' protocol. No LLM, runs on CPU.

Protocol: the cache holds the canonical question of EVERY question (149 on the big set). Each paraphrase is a query and must
hit its own canonical question. The look-alike questions are in the cache too, so they are the wrong answers to avoid.
Ceiling 100% in principle; the real limit is whether the right canonical is among the dense top-k candidates (reported as recall@k).
Candidates = dense top-k canonicals (k = --top-k, default 5); the scorer picks the best of them; serve if score >= threshold.
Rates are shares of ALL queries. Held-out = threshold chosen on other look-alike families (5 folds), in-sample = chosen on the
same queries (optimistic).

  python -m scripts.eval_scorers_canon --config configs/local_149.yaml --device cpu                    # all 14 scorer families
  python -m scripts.eval_scorers_canon --scorers cosine --top-k 3 --out results/h200_149/warm/w0_cosine_top3   # warm baseline
  python -m scripts.eval_scorers_canon --select-top 2 --out results/h200_149/warm/w1_families          # + top_scorers.json
Scorer names and selectors: scripts/scorer_registry.py.
Output: <out>/summary.json (default <results parent>/scorers_canon), then: python -m scripts.plot_scorers --dir <out>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from safecache.config import load_config
from safecache.verify import CrossEncoderScorer
from scripts import scorer_registry as R
from scripts.eval_scorers import load_setup, pick_device

TOP_K, FOLDS, CAPS = 5, 5, (0.01, 0.02, 0.05)


def canon_eval(S, D, own, fam, canon, queries, k=TOP_K):
    """S, D: n x n over all phrasings. Cache = `canon` indices, queries = `queries` indices, k candidates per query."""
    q = np.asarray(queries)
    C = np.asarray(canon)
    top = C[np.argsort(-D[np.ix_(q, C)], 1, kind="stable")[:, :k]]           # nq x k, phrasing indices
    sc = S[q[:, None], top]
    b = sc.argmax(1)
    best = sc[np.arange(len(q)), b]
    right = own[top[np.arange(len(q)), b]] == own[q]
    recall = float((own[top] == own[q][:, None]).any(1).mean())
    fin = best[np.isfinite(best)]
    ts = np.append(np.unique(np.quantile(fin, np.linspace(0, 1, 300))), np.inf)
    roots = np.unique(fam[q])
    np.random.default_rng(0).shuffle(roots)
    fold_of = {r: i % FOLDS for i, r in enumerate(roots)}
    fold = np.array([fold_of[x] for x in fam[q]])
    n = len(q)
    curve = [(float(((best >= t) & ~right).mean()), float(((best >= t) & right).mean())) for t in ts]

    def pick(mask, cap):
        ok = [(((best >= t) & right & mask).sum() / mask.sum(), t) for t in ts
              if ((best >= t) & ~right & mask).sum() / mask.sum() <= cap]
        return max(ok)[1]

    res = {"queries": n, "top_k": k, f"recall_at_{k}": recall, "recall": recall, "curve": curve, "in_sample": {}, "held_out": {}}
    for cap in CAPS:
        t = pick(np.ones(n, bool), cap)
        res["in_sample"][str(cap)] = {"correct": float(((best >= t) & right).mean()), "wrong": float(((best >= t) & ~right).mean())}
        c = w = 0
        for f in range(FOLDS):
            tf = pick(fold != f, cap)
            te = fold == f
            c += ((best >= tf) & right & te).sum()
            w += ((best >= tf) & ~right & te).sum()
        res["held_out"][str(cap)] = {"correct": float(c / n), "wrong": float(w / n)}
    return res


def ce_matrix(texts, D, canon, queries, device, name, k=TOP_K):
    """Cross-encoder score only for the pairs it would be asked about (dense top-k canonicals of each query)."""
    ce = CrossEncoderScorer(name, device=device)
    q, C = np.asarray(queries), np.asarray(canon)
    top = C[np.argsort(-D[np.ix_(q, C)], 1, kind="stable")[:, :k]]
    pairs = [(texts[i], texts[j]) for i, row in zip(q, top) for j in row]
    s = ce.scores(pairs)
    S = np.full(D.shape, -np.inf, dtype=np.float32)
    k = 0
    for i, row in zip(q, top):
        for j in row:
            S[i, j] = s[k]
            k += 1
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ce", default=R.DEFAULT_CE, help="cross-encoder model for the cross-encoder scorers, or 'none'")
    ap.add_argument("--scorers", default="all", help="scorer names, comma separated, or all | shortlist | @file.json "
                                                     "(see scripts/scorer_registry.py)")
    ap.add_argument("--top-k", type=int, default=TOP_K, help="dense candidates per query (default 5)")
    ap.add_argument("--select-top", type=int, default=0, help="also write top_scorers.json with the N best scorers")
    ap.add_argument("--select-cap", type=float, default=0.02, help="rank scorers by held-out correct hits at this wrong-hit cap")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config(a.config)
    st = load_setup(pick_device(a.device), cfg)
    own, texts, fam_of, F = st["owner"], st["texts"], st["fam_of"], st["F"]
    fam = np.array([fam_of[q] for q in own])
    D = F["dense"]
    canon, queries = R.split_canonical(own)          # canonical = the row's main question (first phrasing)
    print(f"cache = {len(canon)} canonical questions, queries = {len(queries)} paraphrases, top-{a.top_k} candidates")
    names = R.resolve(a.scorers)
    if a.ce == "none":
        names = [n for n in names if not R.canonical(n).startswith("cross-encoder")]
    S = R.build(st, names, ce_model=a.ce, device=a.device, canon=canon, queries=queries, k=a.top_k)
    out = {"config": a.config, "cache": len(canon), "queries": len(queries), "top_k": a.top_k, "scorers": {}}
    for name, M in S.items():
        out["scorers"][name] = canon_eval(M, D, own, fam, canon, queries, k=a.top_k)
    # cosine of each query to its own canonical, to look-alike canonicals, and to the hardest other canonical
    qi, Ci = np.asarray(queries), np.asarray(canon)
    own_c, la_c, oth_c = [], [], []
    for i in qi:
        row = D[i, Ci]
        same = own[Ci] == own[i]
        look = (fam[Ci] == fam[i]) & ~same
        own_c.append(float(row[same][0]))
        la_c += [round(float(x), 4) for x in row[look]]
        oth_c.append(float(row[~same & ~look].max()))
    out["cosine"] = {"own_canonical": own_c, "lookalike_canonicals": la_c, "hardest_other_canonical": oth_c}
    root = Path(a.out) if a.out else Path(cfg["paths"]["results"]).parent / "scorers_canon"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"recall@{a.top_k} of the dense top-{a.top_k} (candidate ceiling): {next(iter(out['scorers'].values()))['recall']:.3f}")
    if a.select_top:
        if a.select_cap not in CAPS:
            raise SystemExit(f"--select-cap must be one of {CAPS}")
        rank = sorted(out["scorers"], key=lambda n: -out["scorers"][n]["held_out"][str(a.select_cap)]["correct"])
        top = rank[:a.select_top]
        (root / "top_scorers.json").write_text(json.dumps(
            {"top": top, "ranked_by": f"held-out correct at {100 * a.select_cap:g}% wrong", "top_k": a.top_k,
             "correct": {n: out["scorers"][n]["held_out"][str(a.select_cap)]["correct"] for n in rank}}, indent=1),
            encoding="utf-8")
        print(f"top {a.select_top} scorers at {100 * a.select_cap:g}% wrong (held-out):", top, "->", root / "top_scorers.json")
    print(f"{'scorer':28s} " + " ".join(f"cap{int(c*100)}% held-out (in-sample)" for c in CAPS))
    for name, r in out["scorers"].items():
        print(f"{name:28s} " + "  ".join(f"{100*r['held_out'][str(c)]['correct']:5.1f}/{100*r['held_out'][str(c)]['wrong']:.1f} ({100*r['in_sample'][str(c)]['correct']:5.1f})" for c in CAPS))
    print("wrote", root)


if __name__ == "__main__":
    main()
