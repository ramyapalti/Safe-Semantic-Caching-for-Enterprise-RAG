"""One place for every scorer family ("cosine family") that can sit between the cosine shortlist and the judge.

A scorer is an n x n matrix over all phrasings: S[i, j] = how sure we are that phrasing j (cached) answers phrasing i
(query). -inf means "rejected" (for example by the slot rule) and is never served or judged. The candidates are always
the dense (BGE-M3 cosine) top-k cached questions, so a scorer only re-ranks and thresholds them. Because top-3 is the
first 3 of the cosine-sorted top-5, any k <= 5 reuses the judge scores saved for k = 5.

Names (as in results/*/scorers_canon/summary.json):
  cosine, centred cosine, ColBERT, sparse (wJaccard)            embedding similarities
  cosine+slots, ColBERT+slots                                   the same, with the rule-based slot check as a veto
  learned LR, learned +ColBERT, learned no-slot-feat,
  learned dense-only feats                                       logistic regressions on pair features (5-fold, by family)
  learned LR+slots, learned +ColBERT+slots                      the same, with the slot veto
  cross-encoder, cross-encoder+slots                            quora cross-encoder (needs the model; scored on top-k only)

Selectors for --scorers (comma separated, mixed freely; names contain spaces, so quote them):
  all          every name above
  shortlist    the judge sweep's three: cosine+slots, learned dense-only, learned LR+slots
  @file.json   names from a file written by `eval_scorers_canon --select-top N` ({"top": [...]}) or a JSON list
"""
import json
from pathlib import Path

import numpy as np

ALL = ["cosine", "centred cosine", "ColBERT", "sparse (wJaccard)", "cosine+slots", "ColBERT+slots",
       "learned LR", "learned +ColBERT", "learned no-slot-feat", "learned dense-only feats",
       "learned LR+slots", "learned +ColBERT+slots", "cross-encoder", "cross-encoder+slots"]
ALIASES = {"learned dense-only": "learned dense-only feats"}   # the name used by the judge sweep files
SHORTLIST = ["cosine+slots", "learned dense-only", "learned LR+slots"]
DEFAULT_CE = "cross-encoder/quora-distilroberta-base"


def canonical(name):
    return ALIASES.get(name, name)


def resolve(spec, default="all"):
    """Comma-separated items, each a name, 'all', 'shortlist' or '@file.json'  ->  list of names, in order, without
    duplicates (aliases kept as given, so output keys match). Example: "cosine,@results/.../top_scorers.json"."""
    names = []
    for item in [x.strip() for x in (spec or default).split(",") if x.strip()]:
        if item == "all":
            got = list(ALL)
        elif item == "shortlist":
            got = list(SHORTLIST)
        elif item.startswith("@"):
            data = json.loads(Path(item[1:]).read_text(encoding="utf-8"))
            got = data["top"] if isinstance(data, dict) else list(data)
        else:
            got = [item]
        names += [n for n in got if n not in names]
    bad = [n for n in names if canonical(n) not in ALL]
    if bad:
        raise SystemExit(f"unknown scorer(s) {bad}; choose from {ALL} (or 'all', 'shortlist', '@file.json')")
    return names


def split_canonical(owner):
    """Canonical-cache protocol: the first phrasing of every question is cached, the other phrasings are the queries."""
    first = {}
    for i, x in enumerate(owner):
        first.setdefault(x, i)
    canon = sorted(first.values())
    cs = set(canon)
    return canon, [i for i in range(len(owner)) if i not in cs]


def candidates(D, canon, queries, k=5):
    """Query indices and their dense top-k cached (canonical) phrasings, best first."""
    q, C = np.asarray(queries), np.asarray(canon)
    return q, C[np.argsort(-D[np.ix_(q, C)], 1, kind="stable")[:, :k]]


def build(st, names, ce_model=DEFAULT_CE, device="cpu", canon=None, queries=None, k=5, verbose=True):
    """Score matrices for `names` (output keys = names as given). Only what is asked for is computed:
    the learned scorers train a 5-fold logistic regression each, the cross-encoder needs its model."""
    import time
    from scripts.eval_scorer_compare import slot_ok_matrix
    from scripts.eval_scorers import LR_FEATURES, LR_NO_COLBERT, LR_NO_M3, LR_NO_SLOTS, learned_scores

    own, texts, fam_of, F = st["owner"], st["texts"], st["fam_of"], st["F"]
    want = {canonical(n) for n in names}
    cache = {}
    neg = np.float32(-np.inf)

    def ok():
        if "ok" not in cache:
            cache["ok"] = slot_ok_matrix(texts)
        return cache["ok"]

    learned_feats = {"learned LR": LR_NO_COLBERT, "learned +ColBERT": LR_FEATURES,
                     "learned no-slot-feat": LR_NO_SLOTS, "learned dense-only feats": LR_NO_M3}

    def learned(name):
        if name not in cache:
            t0 = time.perf_counter()
            cache[name], _ = learned_scores(F, own, fam_of, learned_feats[name])
            if verbose:
                print(f"{name}: trained in {time.perf_counter() - t0:.0f}s")
        return cache[name]

    def cross_encoder():
        if "ce" not in cache:
            from scripts.eval_scorers_canon import ce_matrix
            c, qs = (canon, queries) if canon is not None else split_canonical(own)
            cache["ce"] = ce_matrix(texts, F["dense"], c, qs, device, ce_model, k=k)
        return cache["ce"]

    base = {"cosine": lambda: F["dense"], "centred cosine": lambda: F["centred"], "ColBERT": lambda: F["colbert"],
            "sparse (wJaccard)": lambda: F["sparse_wjacc"]}
    make = dict(base)
    make["cosine+slots"] = lambda: np.where(ok(), F["dense"], neg)
    make["ColBERT+slots"] = lambda: np.where(ok(), F["colbert"], neg)
    for n in learned_feats:
        make[n] = (lambda n=n: learned(n))
    make["learned LR+slots"] = lambda: np.where(ok(), learned("learned LR"), neg)
    make["learned +ColBERT+slots"] = lambda: np.where(ok(), learned("learned +ColBERT"), neg)
    make["cross-encoder"] = cross_encoder
    make["cross-encoder+slots"] = lambda: np.where(ok(), cross_encoder(), neg)

    out = {}
    for n in names:
        try:
            out[n] = make[canonical(n)]()
        except Exception as e:                 # the cross-encoder can be offline: skip it, keep the rest
            if canonical(n).startswith("cross-encoder"):
                print(f"!! {n} skipped:", repr(e)[:200])
                continue
            raise
    return out
