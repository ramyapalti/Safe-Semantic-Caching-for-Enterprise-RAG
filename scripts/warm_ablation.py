"""Warm-cache ablation: which checks should sit between the cosine shortlist and a cache hit?

Warm cache, as in starship204's scripts/diagnostic.py (`pipeline` branch): every phrasing is a query
and every OTHER phrasing is cached. The top-k cached phrasings by cosine are the candidates; a policy
walks them best first and serves the first one that every enabled check accepts. Correct and wrong
are shares of ALL queries; wrong_per_served is wrong hits / all hits.

Checks (every combination is run):
  cosine   the shortlist threshold t (always on)
  scorer   learned scorer P(same question) >= s (safecache/scorer.py features, no ColBERT), retrained
           inside the folds so no pair is ever scored by a model that saw either of its families
  slots    starship204's slot rules (safecache/slot_lexicon.py; the lexicon is corpus-specific)
  family   oracle: reject declared look-alikes (labels from the data; a ceiling, not deployable)
           auto:   look-alikes found from the cache itself (safecache/lookalikes.py; deployable)
  judge    a Qwen3 model; prompt q (question vs question, both orders averaged), a (question vs
           cached answer) or min (both must say yes, starship204's judge-min)

For each wrong-hit cap the thresholds (t, s, judge v) are chosen by 5-fold cross-validation grouped by
look-alike family, with the same folds as diagnostic.py (seed 0): cv_* are the honest numbers.
in_* choose thresholds on all the data (optimistic; only for comparison with earlier charts).

  python -m scripts.warm_ablation --config configs/local_149.yaml --no-judge          # gates only, fast
  python -m scripts.warm_ablation --config configs/local_149.yaml \\
      --judges Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B
Judge scores are cached in results/local/warm/judge_cache/, so a rerun only scores new pairs.
Writes results/local/warm/<timestamp>/: summary.csv, summary.md, ceilings.json, run.json.
"""
import argparse
import gc
import hashlib
import itertools
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from safecache.config import load_config
from safecache.lookalikes import LookalikeCheck
from safecache.m3 import M3Encoder
from safecache.providers import read_jsonl
from safecache.scorer import FEATURES, conflict, lower_vocab, slot_set, sparse_features
from safecache.slot_lexicon import SlotChecker
from scripts.analyze_hard_negatives import families, phrasings

OUT = Path("results/local/warm")
CACHE = OUT / "judge_cache"
FOLDS = 5
CAPS = [0.01, 0.02, 0.05]
GRID_T = np.round(np.arange(0.50, 1.0001, 0.005), 3)       # same cosine grid as diagnostic.py
GRID_T_SCORER = np.round(np.arange(0.50, 1.0001, 0.02), 3)  # coarser when the scorer adds a dimension
N_Q = 40                                                     # quantile grid for scorer / judge thresholds
FILTERS = ["none", "slots", "fam_oracle", "fam_auto", "slots+fam_oracle", "slots+fam_auto"]
PROMPTS = ["q", "a", "min"]


# ---------------------------------------------------------------- data and candidates
def setup(cfg, device, k, near, min_w):
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam_of = families(rows)
    txt = [t for r in rows for t in phrasings(r)]
    own = np.array([r["qid"] for r in rows for _ in phrasings(r)])
    fam = np.array([fam_of[q] for q in own])
    answer_of = {r["qid"]: r["answer"] for r in rows}
    n = len(txt)
    t0 = time.perf_counter()
    enc = M3Encoder(cfg["embedding"]["model_path"], device=device).encode(txt, outputs=("dense", "sparse"))
    print(f"{len(rows)} questions, {n} phrasings, {len(set(fam))} families; encoded in "
          f"{time.perf_counter() - t0:.1f}s", flush=True)
    S = enc["dense"] @ enc["dense"].T
    np.fill_diagonal(S, -np.inf)
    top = np.argsort(-S, 1)[:, :k]
    St = np.take_along_axis(S, top, 1)
    sib = own[top] == own[:, None]
    la = (fam[top] == fam[:, None]) & ~sib

    # look-alike filters
    sc = SlotChecker()
    ok_slots = np.array([[sc.check(txt[i], txt[j])[0] for j in top[i]] for i in range(n)])
    groups = {a: g for g, a in enumerate(sorted({answer_of[q] for q in own}))}
    look = LookalikeCheck(S, enc["sparse"], [groups[answer_of[q]] for q in own], near=near, min_w=min_w)
    ok_auto = np.array([[look.check(enc["sparse"][i], j, exclude=i)[0] for j in top[i]] for i in range(n)])
    filt = {"none": np.ones_like(ok_slots), "slots": ok_slots, "fam_oracle": ~la, "fam_auto": ok_auto}
    filt["slots+fam_oracle"] = ok_slots & ~la
    filt["slots+fam_auto"] = ok_slots & ok_auto

    # folds grouped by look-alike family: identical to diagnostic.py
    roots = np.unique(fam)
    np.random.default_rng(0).shuffle(roots)
    fold_of = {r: i % FOLDS for i, r in enumerate(roots)}
    fold = np.array([fold_of[x] for x in fam])
    return dict(rows=rows, txt=txt, own=own, fam=fam, answer_of=answer_of, n=n, enc=enc, S=S, top=top, St=St,
                sib=sib, la=la, filt=filt, fold=fold, has_sib=np.array([(own == q).sum() > 1 for q in own]))


# ---------------------------------------------------------------- learned scorer, retrained per fold pair
def scorer_features(d):
    """n x n x 8 feature tensor in safecache/scorer.py's FEATURES order (no ColBERT)."""
    n, enc, txt = d["n"], d["enc"], d["txt"]
    D = enc["dense"] @ enc["dense"].T
    c = enc["dense"] - enc["dense"].mean(0)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    C = c @ c.T
    vocab = lower_vocab(txt)
    slots = [slot_set(t, vocab) for t in txt]
    lens = [len(s) for s in enc["sparse"]]
    X = np.zeros((n, n, len(FEATURES)), np.float32)
    X[..., 0], X[..., 1] = D, C
    for i, j in itertools.combinations(range(n), 2):
        raw, wj, um = sparse_features(enc["sparse"][i], enc["sparse"][j])
        row = [raw, wj, um, conflict(slots[i], slots[j], ("month", "period")),
               conflict(slots[i], slots[j], ("ent",)), min(lens[i], lens[j]) / max(lens[i], lens[j])]
        X[i, j, 2:] = X[j, i, 2:] = row
    return X, D


def scorer_matrix(d):
    """P(same question) for every pair of phrasings (n x n). A pair (i, j) is scored by a model trained
    without the folds of i and j, so neither family was seen in training (as eval_scorers.py)."""
    X, D = scorer_features(d)
    n, own, fold = d["n"], d["own"], d["fold"]
    iu = np.triu_indices(n, 1)
    y = (own[iu[0]] == own[iu[1]]).astype(int)
    usable = (y == 1) | (D[iu] >= 0.5)            # pairs a real cache would ask about
    Xu = X[iu]
    fi, fj = fold[iu[0]], fold[iu[1]]
    lo, hi = np.minimum(fi, fj), np.maximum(fi, fj)
    Pm = np.ones((n, n), np.float32)              # an exact repeat is the same question
    for a, b in {(min(p), max(p)) for p in itertools.product(range(FOLDS), repeat=2)}:
        tr = usable & ~np.isin(fi, [a, b]) & ~np.isin(fj, [a, b])
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        m.fit(Xu[tr], y[tr])
        sel = (lo == a) & (hi == b)
        p = m.predict_proba(Xu[sel])[:, 1]
        Pm[iu[0][sel], iu[1][sel]] = p
        Pm[iu[1][sel], iu[0][sel]] = p
    return Pm


def scorer_scores(d):
    """The scorer's P for every warm-cache candidate (n x k)."""
    return np.take_along_axis(scorer_matrix(d), d["top"], 1)


# ---------------------------------------------------------------- judge scores (cached on disk)
def judge_cache_path(model, dtype):
    """Judge scores are cached per model, dtype and prompt text, so a prompt change never reuses old scores."""
    from safecache.judge import ANS_SYSTEM, ANS_USER, SYSTEM, USER
    pid = hashlib.sha256((SYSTEM + USER + ANS_SYSTEM + ANS_USER).encode()).hexdigest()[:10]
    return CACHE / f"{model.replace('/', '_')}_{dtype}_{pid}.json"


def judge_scores(d, model, device, dtype, low, batch_size):
    """n x k arrays for prompts q, a, min; -inf where a candidate is below the cosine floor `low`."""
    path = judge_cache_path(model, dtype)
    cache = json.loads(path.read_text()) if path.exists() else {}
    txt, top, St, ans = d["txt"], d["top"], d["St"], d["answer_of"]
    I, R = np.where(St >= low)
    J = top[I, R]
    need_q = {(txt[i], txt[j]) for i, j in zip(I, J)}
    need_q |= {(b, a) for a, b in need_q}
    need_a = {(txt[i], ans[d["own"][j]]) for i, j in zip(I, J)}
    todo_q = sorted(p for p in need_q if "q\t" + "\t".join(p) not in cache)
    todo_a = sorted(p for p in need_a if "a\t" + "\t".join(p) not in cache)
    timing = None
    if todo_q or todo_a:
        import torch
        from safecache.judge import Judge
        print(f"  {model}: scoring {len(todo_q)} question pairs and {len(todo_a)} answer pairs on {device}",
              flush=True)
        j = Judge(model, device=device, dtype=dtype)
        t0 = time.perf_counter()
        for kind, todo in (("q", todo_q), ("a", todo_a)):
            for s in range(0, len(todo), 256):
                chunk = todo[s:s + 256]
                for p, v in zip(chunk, j.score(chunk, batch_size=batch_size, kind=kind)):
                    cache[f"{kind}\t{p[0]}\t{p[1]}"] = v
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(cache))
                print(f"    {kind}: {min(s + 256, len(todo))}/{len(todo)}  "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
        # request-path latency: batch of one, after warm-up
        rng = np.random.default_rng(0)
        sample = rng.choice(len(I), size=min(20, len(I)), replace=False)
        j.score([(txt[I[0]], txt[J[0]])], batch_size=1)
        ms = {}
        for kind in ("q", "a"):
            t0 = time.perf_counter()
            for s in sample:
                b = txt[J[s]] if kind == "q" else ans[d["own"][J[s]]]
                j.score([(txt[I[s]], b)], batch_size=1, kind=kind)
            ms[kind] = 1000 * (time.perf_counter() - t0) / len(sample)
        timing = {"q_ms_per_pass": ms["q"], "a_ms_per_pass": ms["a"],
                  "ms_per_candidate": {"q": 2 * ms["q"], "a": ms["a"], "min": 2 * ms["q"] + ms["a"]}}
        cache["__timing__"] = timing
        path.write_text(json.dumps(cache))
        del j
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    timing = timing or cache.get("__timing__")
    V = {p: np.full(St.shape, -np.inf) for p in PROMPTS}
    for i, r, jj in zip(I, R, J):
        a, b = txt[i], txt[jj]
        q = (cache[f"q\t{a}\t{b}"] + cache[f"q\t{b}\t{a}"]) / 2
        an = cache[f"a\t{a}\t{ans[d['own'][jj]]}"]
        V["q"][i, r], V["a"][i, r], V["min"][i, r] = q, an, min(q, an)
    return V, timing


# ---------------------------------------------------------------- policies and cross-validation
def outcomes(d, pre, V, vs):
    """For each judge threshold v: per-query right / wrong / judge calls, serving the first candidate
    that passes `pre` and V >= v."""
    n, sib = d["n"], d["sib"]
    ar = np.arange(n)
    cum = pre.cumsum(1)
    out = []
    for v in vs:
        acc = pre & (V >= v)
        has = acc.any(1)
        first = acc.argmax(1)
        right = has & sib[ar, first]
        calls = np.where(has, cum[ar, first], pre.sum(1)) if np.isfinite(v) else np.zeros(n)
        out.append((right, has & ~right, calls))
    return out


def evaluate(d, flt, P, V, low):
    """All threshold combinations for one configuration -> (labels, right, wrong, calls) arrays."""
    St, F = d["St"], d["filt"][flt]
    base = (St >= low) & F
    ts = GRID_T if P is None else GRID_T_SCORER
    ts = ts[ts >= low] if V is not None else ts
    ss = [-np.inf] if P is None else np.unique(np.quantile(P[base], np.linspace(0, 0.975, N_Q)))
    vs = [-np.inf] if V is None else np.unique(np.quantile(V[base & np.isfinite(V)], np.linspace(0, 0.95, N_Q)))
    labels, R, W, C = [], [], [], []
    for t in ts:
        for s in ss:
            pre = (St >= t) & F & ((P >= s) if P is not None else True)
            for v, (right, wrong, calls) in zip(vs, outcomes(d, pre, V if V is not None else St, vs)):
                labels.append((float(t), float(s), float(v)))
                R.append(right)
                W.append(wrong)
                C.append(calls)
    return labels, np.array(R), np.array(W), np.array(C, dtype=np.float32)


def pick(R, W, mask, cap):
    """Index of the combination with the most correct hits on `mask` whose wrong rate is <= cap."""
    r, w = R[:, mask].mean(1), W[:, mask].mean(1)
    ok = np.flatnonzero(w <= cap)
    return None if not len(ok) else ok[np.argmax(r[ok])]


def summarize(d, labels, R, W, C, cap):
    fold = d["fold"]
    best = pick(R, W, np.ones(d["n"], bool), cap)
    right_cv, wrong_cv, calls_cv, picked = (np.zeros(d["n"], bool), np.zeros(d["n"], bool),
                                            np.zeros(d["n"]), [])
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        b = pick(R, W, tr, cap)
        if b is None:
            continue
        right_cv[te], wrong_cv[te], calls_cv[te] = R[b, te], W[b, te], C[b, te]
        picked.append(labels[b])
    served = right_cv.sum() + wrong_cv.sum()
    t, s, v = labels[best] if best is not None else (None, None, None)
    return {
        "cap": cap,
        "in_correct": round(float(R[best].mean()), 4) if best is not None else 0.0,
        "in_wrong": round(float(W[best].mean()), 4) if best is not None else 0.0,
        "cv_correct": round(float(right_cv.mean()), 4), "cv_wrong": round(float(wrong_cv.mean()), 4),
        "cv_wrong_per_served": round(float(wrong_cv.sum() / served), 4) if served else 0.0,
        "cv_judge_calls_per_query": round(float(calls_cv.mean()), 3),
        "in_t": t, "in_s": None if s is None or not np.isfinite(s) else round(s, 4),
        "in_v": None if v is None or not np.isfinite(v) else float(f"{v:.3g}"),
        "cv_picked": json.dumps([[round(x, 4) if np.isfinite(x) else None for x in p] for p in picked]),
    }


def md_table(df):
    head = ["", *map(str, df.columns)]
    body = [[str(i), *("" if pd.isna(x) else str(x) for x in r)] for i, r in zip(df.index, df.values)]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *body])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bf16", help="judge dtype (diagnostic.py uses bf16 off CUDA)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--low", type=float, default=0.60, help="lowest cosine a judge may unlock (diagnostic.py: 0.60)")
    ap.add_argument("--judges", nargs="*", default=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"])
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--near", type=float, default=0.75, help="auto family: cosine for two entries to be look-alikes")
    ap.add_argument("--min-w", type=float, default=0.05, help="auto family: lowest sparse weight that counts")
    ap.add_argument("--out", default=str(OUT), help="folder for the <timestamp>/ run folder (judge scores stay in "
                                                    f"{CACHE}, which end_to_end.py reads)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = Path(args.out) / stamp
    out.mkdir(parents=True, exist_ok=True)
    d = setup(cfg, args.device, args.k, args.near, args.min_w)

    ceil = {"queries": d["n"], "upper_bound": round(float(d["has_sib"].mean()), 4)}
    for flt in FILTERS:
        m = d["filt"][flt]
        ceil[flt] = {
            "perfect_judge_at_low": round(float((d["sib"] & (d["St"] >= args.low) & m).any(1).mean()), 4),
            "lookalikes_removed": round(float(1 - (d["la"] & m).sum() / max(d["la"].sum(), 1)), 4),
            "paraphrases_removed": round(float(1 - (d["sib"] & m).sum() / d["sib"].sum()), 4),
        }
    (out / "ceilings.json").write_text(json.dumps(ceil, indent=2))
    print(json.dumps(ceil, indent=1), flush=True)

    t0 = time.perf_counter()
    P = scorer_scores(d)
    print(f"learned scorer scored in-fold in {time.perf_counter() - t0:.0f}s", flush=True)

    judges = {"none": (None, None)}
    if not args.no_judge:
        for model in args.judges:
            V, timing = judge_scores(d, model, args.device, args.dtype, args.low, args.batch_size)
            for p in PROMPTS:
                judges[f"{model.split('/')[-1]}:{p}"] = (V[p], timing["ms_per_candidate"][p] if timing else None)

    rows = []
    for flt, use_scorer, (jname, (V, ms)) in itertools.product(FILTERS, [False, True], judges.items()):
        t0 = time.perf_counter()
        labels, R, W, C = evaluate(d, flt, P if use_scorer else None, V, args.low)
        for cap in CAPS:
            rows.append({"filter": flt, "scorer": use_scorer, "judge": jname, "judge_ms_per_candidate": ms,
                         **summarize(d, labels, R, W, C, cap)})
        r5 = rows[-1]
        print(f"{flt:17} scorer={use_scorer!s:5} {jname:18} cv@5%={r5['cv_correct']:.3f}/{r5['cv_wrong']:.3f} "
              f"in@5%={r5['in_correct']:.3f}  ({len(labels)} combos, {time.perf_counter() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    lines = [f"# Warm-cache ablation ({stamp})", "",
             f"{d['n']} queries, cap = wrong hits / all queries, cosine floor for the judge {args.low}, "
             f"top-{args.k}. Upper bound {ceil['upper_bound']:.1%}. Cells: cross-validated correct "
             f"(wrong), thresholds chosen on 4/5 of the families.", ""]
    for cap in CAPS:
        s = df[df.cap == cap].copy()
        s["cell"] = [f"{c:.1%} ({w:.1%})" for c, w in zip(s.cv_correct, s.cv_wrong)]
        s["row"] = s["filter"] + np.where(s.scorer, " + scorer", "")
        piv = s.pivot(index="row", columns="judge", values="cell")
        piv = piv.reindex([f + x for f in FILTERS for x in ("", " + scorer")])[list(judges)]
        lines += [f"## Cap {cap:.0%}", "", md_table(piv), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({**vars(args), "questions": cfg["paths"]["miss_answers"],
                                              "folds": FOLDS, "caps": CAPS}, indent=2))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
