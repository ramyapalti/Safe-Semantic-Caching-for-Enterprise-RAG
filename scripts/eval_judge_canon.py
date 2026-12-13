"""Judge on top of the shortlisted scorers, canonical-cache protocol (cache = the canonical question of every question,
queries = the paraphrases; see scripts/eval_scorers_canon.py).

Scorers (the shortlist): "cosine+slots", "learned dense-only" (dense, centred, conflict_time, conflict_ent, len_ratio),
"learned LR+slots" (our 8-feature logistic regression, then the slot rule).
Policy per query: top-5 dense canonicals, ordered by scorer score s (slot-rejected = -inf, never judged):
  s_best >= hi          serve the best candidate (scorer is sure)
  lo <= s_best < hi     ask the judge about the best K candidates with s >= lo; serve the one with the highest P(Yes) if >= tau
  s_best < lo           miss
(lo == hi is the scorer alone.) Every (query, candidate) pair is judged once, then every (lo, hi, tau, K) is replayed for free.
(lo, hi, tau, K) are picked on 4/5 of the look-alike families and applied to the other 1/5 ("held-out", honest); "in-sample" = picked
on the same queries. Rates are shares of ALL queries. judge_calls = judge forward passes per query.
  python -m scripts.eval_judge_canon --config configs/local_149.yaml --device auto --model Qwen/Qwen2.5-1.5B-Instruct
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from safecache.config import load_config
from scripts.eval_judge import add_judge_args, build_judge, judge_scores, measure_latency
from scripts.eval_scorer_compare import slot_ok_matrix
from scripts.eval_scorers import LR_NO_COLBERT, LR_NO_M3, learned_scores, load_setup, pick_device

TOP_K, FOLDS, CAPS, KS, TAUS = 5, 5, (0.01, 0.02, 0.05), (1, 3), (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
SCORERS = ["cosine+slots", "learned dense-only", "learned LR+slots"]


def build_scorers(st):
    own, texts, fam_of, F = st["owner"], st["texts"], st["fam_of"], st["F"]
    ok = slot_ok_matrix(texts)
    neg = np.float32(-np.inf)
    dense_only, _ = learned_scores(F, own, fam_of, LR_NO_M3)
    lr, _ = learned_scores(F, own, fam_of, LR_NO_COLBERT)
    return {"cosine+slots": np.where(ok, F["dense"], neg), "learned dense-only": dense_only,
            "learned LR+slots": np.where(ok, lr, neg)}


def candidates(D, canon, queries):
    q, C = np.asarray(queries), np.asarray(canon)
    return q, C[np.argsort(-D[np.ix_(q, C)], 1, kind="stable")[:, :TOP_K]]


def policies(S, J, own, q, top, Ks=KS, taus=TAUS):
    """All (lo, hi, tau, K) as boolean matrices (policies x queries): correct hit, wrong hit; plus judge calls."""
    nq = len(q)
    sc = S[q[:, None], top]
    order = np.argsort(-sc, 1, kind="stable")
    sc, top = np.take_along_axis(sc, order, 1), np.take_along_axis(top, order, 1)
    jp = J[q[:, None], top]
    right = own[top] == own[q][:, None]
    best = sc[:, 0]
    fin = best[np.isfinite(best)]
    grid = np.unique(np.quantile(fin, np.linspace(0, 1, 21)))
    his = np.append(grid, np.inf)
    meta, C, W, N = [], [], [], []
    for hi in his:
        for lo in grid[grid <= hi]:
            for K in ((1,) if lo == hi else Ks):
                for tau in ((1.0,) if lo == hi else taus):
                    band = (best >= lo) & (best < hi)
                    hit0 = best >= hi
                    valid = (sc[:, :K] >= lo) & np.isfinite(sc[:, :K])
                    pj = np.where(valid, jp[:, :K], -1.0)
                    bj = pj.argmax(1)
                    jhit = band & (pj[np.arange(nq), bj] >= tau)
                    pick = np.where(hit0, 0, bj)
                    hit = hit0 | jhit
                    r = right[np.arange(nq), pick]
                    C.append(hit & r)
                    W.append(hit & ~r)
                    N.append(np.where(band, valid.sum(1), 0))
                    meta.append((float(lo), float(hi), float(tau), int(K)))
    return meta, np.array(C), np.array(W), np.array(N)


def evaluate(S, J, own, fam, q, top, caps=CAPS):
    meta, C, W, N = policies(S, J, own, q, top)
    nq = len(q)
    alone = np.array([m[0] == m[1] for m in meta])
    roots = np.unique(fam[q])
    np.random.default_rng(0).shuffle(roots)
    fold_of = {r: i % FOLDS for i, r in enumerate(roots)}
    fold = np.array([fold_of[x] for x in fam[q]])

    def pick(mask, cap, allowed):
        cw = W[:, mask].mean(1)
        cc, cn = C[:, mask].mean(1), N[:, mask].mean(1)
        ok = np.where(allowed & (cw <= cap))[0]
        return ok[np.lexsort((cn[ok], -cc[ok]))[0]]

    res = {}
    for name, allowed in (("scorer_alone", alone), ("scorer_plus_judge", np.ones(len(meta), bool))):
        res[name] = {"in_sample": {}, "held_out": {}}
        for cap in caps:
            p = pick(np.ones(nq, bool), cap, allowed)
            res[name]["in_sample"][str(cap)] = {"correct": float(C[p].mean()), "wrong": float(W[p].mean()),
                                                "judge_calls": float(N[p].mean()),
                                                "lo": meta[p][0], "hi": meta[p][1], "tau": meta[p][2], "K": meta[p][3]}
            c = w = n = 0
            for f in range(FOLDS):
                pf = pick(fold != f, cap, allowed)
                te = fold == f
                c += C[pf][te].sum()
                w += W[pf][te].sum()
                n += N[pf][te].sum()
            res[name]["held_out"][str(cap)] = {"correct": float(c / nq), "wrong": float(w / nq), "judge_calls": float(n / nq)}
    return res


def main():
    ap = argparse.ArgumentParser()
    add_judge_args(ap)
    a = ap.parse_args()
    out_dir = Path(a.out)
    device = pick_device(a.device)
    cfg = load_config(a.config)
    st = load_setup(device, cfg)
    own, texts, fam_of = st["owner"], st["texts"], st["fam_of"]
    fam = np.array([fam_of[x] for x in own])
    first = {}
    for i, x in enumerate(own):
        first.setdefault(x, i)
    canon = sorted(first.values())
    queries = [i for i in range(len(own)) if i not in set(canon)]
    scorers = build_scorers(st)
    q, top = candidates(st["F"]["dense"], canon, queries)
    need = sorted({(int(i), int(j)) for i, row in zip(q, top) for j in row})
    import torch
    if device == "mps":
        torch.mps.empty_cache()
    elif str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    judge = build_judge(a, cfg, device)
    print("judge:", json.dumps(judge.info()))
    J, speed = judge_scores(judge, texts, need, out_dir, a.batch_size)
    latency = measure_latency(judge, texts, need, device)
    print(f"judge latency batch 1: p50 {latency['batch1_p50_ms']:.1f} ms; batch {TOP_K}: p50 {latency[f'batch{TOP_K}_p50_ms']:.1f} ms")
    ii, jj = np.array([p[0] for p in need]), np.array([p[1] for p in need])
    y = (own[ii] == own[jj]).astype(int)
    look = (fam[ii] == fam[jj]) & (y == 0)
    keep = (y == 1) | look
    quality = {"pairs": len(need), "same_question": int(y.sum()), "lookalike": int(look.sum()),
               "auc_judge_vs_all": float(roc_auc_score(y, J[ii, jj])),
               "auc_judge_vs_lookalike": float(roc_auc_score(y[keep], J[ii, jj][keep])),
               "auc_cosine_vs_lookalike": float(roc_auc_score(y[keep], st["F"]["dense"][ii, jj][keep]))}
    print("judge quality:", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in quality.items()}))
    res = {}
    for name in SCORERS:
        res[name] = evaluate(scorers[name], J, own, fam, q, top)
        for kind in ("scorer_alone", "scorer_plus_judge"):
            h = res[name][kind]["held_out"]
            print(f"{name:20s} {kind:18s} held-out correct/wrong/calls at caps 1,2,5%: " +
                  "  ".join(f"{100*h[str(c)]['correct']:.1f}/{100*h[str(c)]['wrong']:.1f}/{h[str(c)]['judge_calls']:.2f}" for c in CAPS))
    from safecache.device import runtime_info
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{datetime.now():%Y-%m-%d_%H%M%S}_{a.model.replace('/', '_')}_{judge.tag}_canon.json"
    f.write_text(json.dumps({"judge": judge.info(), "device": device, "runtime": runtime_info(device), "config": a.config,
                             "cache": len(canon), "queries": len(queries), "latency": latency, "quality": quality,
                             "scoring_speed": speed, "scorers": res}, indent=1), encoding="utf-8")
    print("wrote", f)


if __name__ == "__main__":
    main()
