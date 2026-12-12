"""Scorers before the judge, on the 'canonical cache' protocol. No LLM, runs on CPU.

Protocol: the cache holds the canonical question of EVERY question (149 on the big set). Each paraphrase is a query and must
hit its own canonical question. The look-alike questions are in the cache too, so they are the wrong answers to avoid.
Ceiling 100% in principle; the real limit is whether the right canonical is among the dense top-5 candidates (reported as recall@5).
Candidates = dense top-5 canonicals; the scorer picks the best of them; serve if score >= threshold. Rates are shares of ALL queries.
Held-out = threshold chosen on other look-alike families (5 folds), in-sample = chosen on the same queries (optimistic).

  python -m scripts.eval_scorers_canon --config configs/local_149.yaml --device cpu
Output: <results parent>/scorers_canon/summary.json  (then: python -m scripts.plot_scorers --dir <that folder>)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from safecache.config import load_config
from safecache.verify import CrossEncoderScorer
from scripts.eval_scorer_compare import slot_ok_matrix
from scripts.eval_scorers import LR_FEATURES, LR_NO_COLBERT, LR_NO_M3, LR_NO_SLOTS, learned_scores, load_setup, pick_device

TOP_K, FOLDS, CAPS = 5, 5, (0.01, 0.02, 0.05)


def canon_eval(S, D, own, fam, canon, queries):
    """S, D: n x n over all phrasings. Cache = `canon` indices, queries = `queries` indices."""
    q = np.asarray(queries)
    C = np.asarray(canon)
    top = C[np.argsort(-D[np.ix_(q, C)], 1, kind="stable")[:, :TOP_K]]       # nq x k, phrasing indices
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

    res = {"queries": n, "recall_at_5": recall, "curve": curve, "in_sample": {}, "held_out": {}}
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


def ce_matrix(texts, D, canon, queries, device, name):
    """Cross-encoder score only for the pairs it would be asked about (dense top-5 canonicals of each query)."""
    ce = CrossEncoderScorer(name, device=device)
    q, C = np.asarray(queries), np.asarray(canon)
    top = C[np.argsort(-D[np.ix_(q, C)], 1, kind="stable")[:, :TOP_K]]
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
    ap.add_argument("--ce", default="cross-encoder/quora-distilroberta-base", help="cross-encoder to include, or 'none'")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config(a.config)
    st = load_setup(pick_device(a.device), cfg)
    own, texts, fam_of, F = st["owner"], st["texts"], st["fam_of"], st["F"]
    fam = np.array([fam_of[q] for q in own])
    D = F["dense"]
    first = {}
    for i, q in enumerate(own):
        first.setdefault(q, i)                       # canonical = the row's main question (first phrasing)
    canon = sorted(first.values())
    cset = set(canon)
    queries = [i for i in range(len(own)) if i not in cset]
    print(f"cache = {len(canon)} canonical questions, queries = {len(queries)} paraphrases")
    ok = slot_ok_matrix(texts)
    neg = np.float32(-np.inf)

    def slot(S):
        return np.where(ok, S, neg)

    base = {"cosine": D, "centred cosine": F["centred"], "ColBERT": F["colbert"], "sparse (wJaccard)": F["sparse_wjacc"]}
    S = dict(base)
    S["cosine+slots"] = slot(D)
    S["ColBERT+slots"] = slot(F["colbert"])
    learned = {}
    for name, feats in (("learned LR", LR_NO_COLBERT), ("learned +ColBERT", LR_FEATURES),
                        ("learned no-slot-feat", LR_NO_SLOTS), ("learned dense-only feats", LR_NO_M3)):
        t0 = time.perf_counter()
        learned[name], coef = learned_scores(F, own, fam_of, feats)
        S[name] = learned[name]
        print(f"{name}: trained in {time.perf_counter() - t0:.0f}s")
    S["learned LR+slots"] = slot(learned["learned LR"])
    S["learned +ColBERT+slots"] = slot(learned["learned +ColBERT"])
    if a.ce != "none":
        try:
            t0 = time.perf_counter()
            ce = ce_matrix(texts, D, canon, queries, a.device, a.ce)
            S["cross-encoder"], S["cross-encoder+slots"] = ce, slot(ce)
            print(f"cross-encoder {a.ce}: {time.perf_counter() - t0:.0f}s")
        except Exception as e:                       # offline or model missing: skip it, keep the rest
            print("!! cross-encoder skipped:", repr(e)[:200])
    out = {"config": a.config, "cache": len(canon), "queries": len(queries), "scorers": {}}
    for name, M in S.items():
        out["scorers"][name] = canon_eval(M, D, own, fam, canon, queries)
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
    print(f"recall@5 of the dense top-5 (candidate ceiling): {next(iter(out['scorers'].values()))['recall_at_5']:.3f}")
    print(f"{'scorer':28s} " + " ".join(f"cap{int(c*100)}% held-out (in-sample)" for c in CAPS))
    for name, r in out["scorers"].items():
        print(f"{name:28s} " + "  ".join(f"{100*r['held_out'][str(c)]['correct']:5.1f}/{100*r['held_out'][str(c)]['wrong']:.1f} ({100*r['in_sample'][str(c)]['correct']:5.1f})" for c in CAPS))
    print("wrote", root)


if __name__ == "__main__":
    main()
