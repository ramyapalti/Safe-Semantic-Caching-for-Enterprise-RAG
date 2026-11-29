"""Compare cache match scorers against plain cosine, locally (CPU or Apple GPU). No H200 needed.

1. Encode every phrasing in miss_answers.jsonl once with BGE-M3: dense + sparse + ColBERT, one pass.
2. Build pairwise features (dense cosine, centred cosine, ColBERT, sparse variants, slot conflicts).
3. Replay the 5 seeded query streams with each scorer. Same logic as SafeCache: dense top-k
   candidates, score them, serve the best if it clears the threshold, otherwise miss and write.
4. Report the best correct-hit rate each scorer reaches under a fixed cap on wrong hits, and time
   the per-query cost of every scorer.

The learned scorer is cross-validated by look-alike family: a pair is always scored by a model that
never saw either side's family, so it cannot memorise "q005 vs q006".

Usage:
  python -m scripts.eval_scorers                     # auto device (mps > cpu)
  python -m scripts.eval_scorers --device cpu
"""
import argparse
import itertools
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from safecache.config import load_config
from safecache.m3 import M3Encoder, colbert_score
from safecache.providers import normalize, read_jsonl
from safecache.scorer import conflict, lower_vocab, slot_set, sparse_features
MODEL = "models/bge-m3"
SEEDS = [0, 1, 2, 3, 4]                 # default when the config has no bench.seeds
STREAMS = "data/processed/bench_seed{seed}.jsonl"   # default when the config has no paths.streams
TOP_K = 5
CAPS = [0.01, 0.02, 0.05]          # wrong hits as a share of ALL queries
MISS_COST, WRONG_PENALTY = 5.0, 30.0   # same assumptions as the midpoint deck
N_FOLDS = 5

# ---------------------------------------------------------------- dataset
# Any corpus works if its question file has, per row: qid, question, paraphrases, answer, doc_ids,
# and optionally hard_negative_of (the qid of a look-alike question with a different answer).
def phrasings(row):
    return [row["question"], *row.get("paraphrases", [])]


def families(rows):
    """Group questions linked by hard_negative_of into look-alike families. Returns {qid: family root}.
    Uses only links stored in the data, so it works for any corpus."""
    parent = {r["qid"]: r["qid"] for r in rows}

    def find(q):
        while parent[q] != q:
            q = parent[q]
        return q

    for r in rows:
        if r.get("hard_negative_of") in parent:
            parent[find(r["qid"])] = find(r["hard_negative_of"])
    return {q: find(q) for q in parent}


# ---------------------------------------------------------------- features
# Slot rules and sparse features live in safecache/scorer.py, shared with the live cache.
def slot_sets(texts):
    """Per phrasing: months, periods, and capitalised names. A sentence-initial word counts as a
    name only if it never appears in lower case anywhere in the phrasings (so 'What' is dropped,
    'Mosaic' is kept). No hand-made alias list, so 'NFL' vs 'National Fertilizers' still conflicts."""
    vocab = lower_vocab(texts)
    return [slot_set(t, vocab) for t in texts]


def build_features(enc, texts):
    n = len(texts)
    D = enc["dense"] @ enc["dense"].T
    centred = enc["dense"] - enc["dense"].mean(0)
    centred /= np.linalg.norm(centred, axis=1, keepdims=True)
    C = centred @ centred.T
    F = {k: np.zeros((n, n), dtype=np.float32) for k in
         ("colbert", "sparse_raw", "sparse_wjacc", "sparse_unmatched", "conflict_time", "conflict_ent", "len_ratio")}
    slots = slot_sets(texts)
    lens = [len(s) for s in enc["sparse"]]
    for i, j in itertools.combinations(range(n), 2):
        raw, wj, um = sparse_features(enc["sparse"][i], enc["sparse"][j])
        vals = {
            "colbert": colbert_score(enc["colbert"][i], enc["colbert"][j]),
            "sparse_raw": raw, "sparse_wjacc": wj, "sparse_unmatched": um,
            "conflict_time": conflict(slots[i], slots[j], ("month", "period")),
            "conflict_ent": conflict(slots[i], slots[j], ("ent",)),
            "len_ratio": min(lens[i], lens[j]) / max(lens[i], lens[j]),
        }
        for k, v in vals.items():
            F[k][i, j] = F[k][j, i] = v
    F["dense"], F["centred"] = D.astype(np.float32), C.astype(np.float32)
    return F, slots


LR_FEATURES = ["dense", "centred", "colbert", "sparse_raw", "sparse_wjacc", "sparse_unmatched",
               "conflict_time", "conflict_ent", "len_ratio"]


LR_NO_M3 = ["dense", "centred", "conflict_time", "conflict_ent", "len_ratio"]   # works with today's embedder
LR_NO_SLOTS = ["dense", "centred", "colbert", "sparse_raw", "sparse_wjacc", "sparse_unmatched", "len_ratio"]
LR_NO_COLBERT = [f for f in LR_FEATURES if f != "colbert"]   # ColBERT is ~21x the storage of a dense vector


def learned_scores(F, owner, fam_of, features=LR_FEATURES, seed=0):
    """Family-grouped cross-validated logistic regression. Returns the score matrix and the
    coefficients of a model fit on everything (for reporting only, never used for scoring)."""
    n = len(owner)
    roots = sorted(set(fam_of.values()))
    rng = np.random.default_rng(seed)
    fold_of_root = {r: k % N_FOLDS for k, r in enumerate(rng.permutation(roots))}
    fold = np.array([fold_of_root[fam_of[q]] for q in owner])
    X_all = np.stack([F[k] for k in features], axis=-1)             # n x n x f
    y_all = (owner[:, None] == owner[None, :]).astype(int)
    iu = np.triu_indices(n, 1)
    # train only where a real cache would ask the question: positives, and negatives the dense
    # prefilter would plausibly return
    usable = (y_all[iu] == 1) | (F["dense"][iu] >= 0.5)

    def fit(mask):
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        return m.fit(X_all[iu][mask], y_all[iu][mask])

    S = np.full((n, n), -np.inf, dtype=np.float32)
    lo, hi = np.minimum(fold[iu[0]], fold[iu[1]]), np.maximum(fold[iu[0]], fold[iu[1]])
    for a, b in {(a, b) for a in range(N_FOLDS) for b in range(a, N_FOLDS)}:
        excl = [a, b]
        train = usable & ~np.isin(fold[iu[0]], excl) & ~np.isin(fold[iu[1]], excl)
        model = fit(train)
        pairs = (lo == a) & (hi == b)          # every pair is scored by exactly one model
        p = model.predict_proba(X_all[iu][pairs])[:, 1]
        S[iu[0][pairs], iu[1][pairs]] = p
        S[iu[1][pairs], iu[0][pairs]] = p
    full = fit(usable)
    coef = dict(zip(features, full[-1].coef_[0].round(3).tolist()))
    return S, coef


def holdout_thresholds(S, D, owner, fam_of, orders, margin=None, caps=(0.02, 0.05), splits=3):
    """Pick the threshold on half the look-alike families, then measure the other half.
    Families stay whole, so a question and its look-alikes are always on the same side."""
    roots = np.array(sorted(set(fam_of.values())))
    fam = np.array([fam_of[q] for q in owner])
    out = {str(c): [] for c in caps}
    for s in range(splits):
        half = set(np.random.default_rng(100 + s).permutation(roots)[: len(roots) // 2])
        side = np.isin(fam, list(half))
        for pick, test in ((side, ~side), (~side, side)):
            sub = lambda m: [[i for i in o if m[i]] for o in orders]
            cal = sweep("cal", S, D, owner, sub(pick), margin)
            for c in caps:
                t = cal["best_at_cap"][str(c)]["threshold"]
                o_t = sub(test)
                r = np.array([replay(o, S, D, owner, t, margin) for o in o_t])
                r = r / np.array([len(o) for o in o_t])[:, None]
                out[str(c)].append({"correct": float(r[:, 0].mean()), "wrong": float(r[:, 1].mean())})
    return {c: {"correct": float(np.mean([v["correct"] for v in vs])),
                "wrong": float(np.mean([v["wrong"] for v in vs])),
                "wrong_worst": float(np.max([v["wrong"] for v in vs])),
                "over_cap": int(sum(v["wrong"] > float(c) for v in vs)), "runs": len(vs)}
            for c, vs in out.items()}


# ---------------------------------------------------------------- replay
def replay_outcomes(order, S, D, owner, t, margin=None):
    """Like replay, but returns one code per query in stream order: 1 correct hit, -1 wrong hit, 0 miss."""
    stored, out = [], []
    for i in order:
        hit = None
        if stored:
            st = np.asarray(stored)
            top = st[np.argsort(-D[i, st], kind="stable")[:TOP_K]]
            sc = S[i, top]
            b = int(np.argmax(sc))
            if sc[b] >= t:
                hit = top[b]
                if margin is not None:
                    rivals = sc[owner[top] != owner[top[b]]]
                    if rivals.size and sc[b] - rivals.max() < margin:
                        hit = None
        if hit is None:
            stored.append(i)
            out.append(0)
        else:
            out.append(1 if owner[hit] == owner[i] else -1)
    return np.array(out, dtype=np.int8)


def replay(order, S, D, owner, t, margin=None):
    """One seeded stream through a cache that writes on every miss (single user, all writes
    succeed, as in the real runs). Returns (correct, wrong, missed_opportunities)."""
    stored, stored_q = [], set()
    correct = wrong = missed = 0
    for i in order:
        hit = None
        if stored:
            st = np.asarray(stored)
            top = st[np.argsort(-D[i, st], kind="stable")[:TOP_K]]
            sc = S[i, top]
            b = int(np.argmax(sc))
            if sc[b] >= t:
                hit = top[b]
                if margin is not None:
                    rivals = sc[owner[top] != owner[top[b]]]
                    if rivals.size and sc[b] - rivals.max() < margin:
                        hit = None
        if hit is None:
            missed += owner[i] in stored_q
            stored.append(i)
            stored_q.add(owner[i])
        elif owner[hit] == owner[i]:
            correct += 1
        else:
            wrong += 1
    return correct, wrong, missed


def sweep(name, S, D, owner, orders, margin=None, n_thresholds=150):
    # thresholds from the scores real candidates get (each phrasing's dense top-k), so the grid is
    # dense where decisions are made, not spread over thousands of unrelated pairs
    Dn = D.copy()
    np.fill_diagonal(Dn, -np.inf)
    top = np.argsort(-Dn, axis=1)[:, :TOP_K]
    vals = np.take_along_axis(S, top, 1).ravel()
    vals = vals[np.isfinite(vals)]
    ts = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, n_thresholds)))
    ts = np.append(ts, np.inf)
    n = len(orders[0])
    curve = []
    for t in ts:
        r = np.array([replay(o, S, D, owner, t, margin) for o in orders]) / n
        curve.append({"threshold": float(t), "correct": float(r[:, 0].mean()), "wrong": float(r[:, 1].mean()),
                      "missed": float(r[:, 2].mean()),
                      "correct_min": float(r[:, 0].min()), "correct_max": float(r[:, 0].max()),
                      "wrong_min": float(r[:, 1].min()), "wrong_max": float(r[:, 1].max())})
    best = {}
    for cap in CAPS:
        ok = [c for c in curve if c["wrong"] <= cap]
        b = max(ok, key=lambda c: c["correct"])
        best[str(cap)] = {"correct": b["correct"], "wrong": b["wrong"], "threshold": b["threshold"]}
    net = max(curve, key=lambda c: c["correct"] * MISS_COST - c["wrong"] * WRONG_PENALTY)
    return {"name": name, "margin": margin, "curve": curve, "best_at_cap": best,
            "best_net": {"saved_s": net["correct"] * MISS_COST - net["wrong"] * WRONG_PENALTY,
                         "correct": net["correct"], "wrong": net["wrong"], "threshold": net["threshold"]}}


# ---------------------------------------------------------------- timing
def p50_ms(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.percentile(ts, 50) * 1000), float(np.percentile(ts, 95) * 1000)


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def time_encoders(model_path, texts, devices):
    from sentence_transformers import SentenceTransformer
    out = {}
    q = texts[:50]
    for dev in devices:
        st = SentenceTransformer(model_path, device=dev)
        m3 = M3Encoder(model_path, device=dev)
        for _ in range(5):
            st.encode([q[0]]); m3.encode([q[0]])
        it = itertools.cycle(q)

        def run_st():
            st.encode([next(it)], normalize_embeddings=True); sync(dev)

        def run_m3():
            m3.encode([next(it)]); sync(dev)

        out[dev] = {"dense_only_sentence_transformers": p50_ms(run_st, 60),
                    "dense_sparse_colbert_one_pass": p50_ms(run_m3, 60)}
        del st, m3
    return out


def time_scorers(enc, slots, F, owner, model_coef_pipeline):
    """Per-query cost of scoring TOP_K candidates, given the query is already encoded."""
    rng = np.random.default_rng(0)
    qs = rng.integers(0, len(owner), 200)
    cands = [rng.choice(len(owner), TOP_K, replace=False) for _ in qs]
    it = itertools.cycle(zip(qs, cands))
    res = {}

    def dense():
        i, c = next(it); enc["dense"][c] @ enc["dense"][i]

    def sparse():
        i, c = next(it)
        for j in c:
            sparse_features(enc["sparse"][i], enc["sparse"][j])

    def colbert():
        i, c = next(it)
        for j in c:
            colbert_score(enc["colbert"][i], enc["colbert"][j])

    def slots_fn():
        i, c = next(it)
        for j in c:
            conflict(slots[i], slots[j], ("month", "period")); conflict(slots[i], slots[j], ("ent",))

    def lr():
        i, c = next(it)
        x = np.stack([[F[k][i, j] for k in LR_FEATURES] for j in c])
        model_coef_pipeline.predict_proba(x)

    for name, fn in [("dense dot (top-5)", dense), ("sparse features (top-5)", sparse),
                     ("ColBERT MaxSim (top-5)", colbert), ("slot conflicts (top-5)", slots_fn),
                     ("logistic regression (top-5)", lr)]:
        res[name] = p50_ms(fn, 2000)
    return res


# ---------------------------------------------------------------- setup
def load_setup(device, cfg=None):
    """Questions, families, the seeded streams as phrasing indices, and all pairwise features.
    Data paths and seeds come from the config (paths.miss_answers, paths.streams, bench.seeds)."""
    cfg = cfg or load_config()
    seeds = (cfg.get("bench") or {}).get("seeds", SEEDS)
    pattern = cfg["paths"].get("streams", STREAMS)
    model_path = cfg.get("embedding", {}).get("model_path", MODEL)
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam_of = families(rows)
    texts = [t for r in rows for t in phrasings(r)]
    owner = np.array([r["qid"] for r in rows for _ in phrasings(r)])
    index_of = {normalize(t): k for k, t in enumerate(texts)}
    orders = [[index_of[normalize(q["question"])] for q in read_jsonl(pattern.format(seed=s))] for s in seeds]
    print(f"{len(rows)} questions, {len(texts)} phrasings, {len(set(fam_of.values()))} families, "
          f"{len(orders)} streams x {len(orders[0])} queries, device {device}")
    t0 = time.perf_counter()
    enc = M3Encoder(model_path, device=device).encode(texts)
    print(f"encoded in {time.perf_counter() - t0:.1f}s")
    F, slots = build_features(enc, texts)
    return {"rows": rows, "fam_of": fam_of, "texts": texts, "owner": owner, "orders": orders,
            "seeds": list(seeds), "stream_pattern": pattern, "model_path": model_path,
            "enc": enc, "F": F, "slots": slots}


def pick_device(name):
    return ("mps" if torch.backends.mps.is_available() else "cpu") if name == "auto" else name


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/local/scorers")
    ap.add_argument("--skip-timing", action="store_true")
    args = ap.parse_args()
    device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device

    s = load_setup(device, load_config(args.config))
    rows, fam_of, texts, owner, orders = s["rows"], s["fam_of"], s["texts"], s["owner"], s["orders"]
    enc, F, slots, D = s["enc"], s["F"], s["slots"], s["F"]["dense"]

    print("fitting family-grouped logistic regression ...")
    S_lr, coef = learned_scores(F, owner, fam_of)
    S_lr_nom3, coef_nom3 = learned_scores(F, owner, fam_of, LR_NO_M3)
    S_lr_noslot, _ = learned_scores(F, owner, fam_of, LR_NO_SLOTS)
    S_lr_nocol, _ = learned_scores(F, owner, fam_of, LR_NO_COLBERT)

    def veto(S, *cats):
        out = S.copy()
        for c in cats:
            out[F[c] > 0] = -np.inf
        return out

    hybrid = 0.4 * F["dense"] + 0.2 * F["sparse_raw"] + 0.4 * F["colbert"]   # FlagEmbedding default weights
    scorers = [
        ("Plain cosine (baseline)", D, None),
        ("Mean-centred cosine", F["centred"], None),
        ("ColBERT late interaction", F["colbert"], None),
        ("Sparse weighted Jaccard", F["sparse_wjacc"], None),
        ("M3 hybrid, default weights", hybrid, None),
        ("Cosine + date/period veto", veto(D, "conflict_time"), None),
        ("Cosine + date/period/name veto", veto(D, "conflict_time", "conflict_ent"), None),
        ("Cosine + rival margin 0.03", D, 0.03),
        ("Learned combiner (CV)", S_lr, None),
        ("Learned combiner + margin 0.05", S_lr, 0.05),
        ("Learned, dense + slots only", S_lr_nom3, None),
        ("Learned, no slot features", S_lr_noslot, None),
        ("Learned, no ColBERT (dense + sparse + slots)", S_lr_nocol, None),
    ]
    HOLDOUT = {"Plain cosine (baseline)", "Cosine + date/period veto", "Learned combiner (CV)",
               "Learned combiner + margin 0.05", "Learned, dense + slots only",
               "Learned, no ColBERT (dense + sparse + slots)"}
    results = []
    for name, S, margin in scorers:
        t1 = time.perf_counter()
        r = sweep(name, S, D, owner, orders, margin)
        if name in HOLDOUT:
            r["holdout"] = holdout_thresholds(S, D, owner, fam_of, orders, margin)
        results.append(r)
        b = r["best_at_cap"]
        h = r.get("holdout", {}).get("0.05")
        ho = f"  held-out@5%: {h['correct']:.3f} correct / {h['wrong']:.3f} wrong" if h else ""
        print(f"{name:34} correct@wrong<=1%: {b['0.01']['correct']:.3f}  @2%: {b['0.02']['correct']:.3f}  "
              f"@5%: {b['0.05']['correct']:.3f}  best net {r['best_net']['saved_s']:+.2f}s{ho}  "
              f"({time.perf_counter() - t1:.0f}s)")

    # check the replay reproduces the real pipeline: plain cosine at t = 0.85
    check = np.array([replay(o, D, D, owner, 0.85) for o in orders]).mean(0) / len(orders[0])
    print(f"replay check, plain cosine t=0.85: correct {check[0]:.3f} wrong {check[1]:.3f} "
          f"(H200 pipeline: 0.251 / 0.241)")

    # static separability: look-alike pairs where no threshold on this score separates them
    sep = {}
    # every pair inside a look-alike family, as in analyze_hard_negatives (40 pairs)
    members = {}
    for q, root in fam_of.items():
        members.setdefault(root, []).append(q)
    look = [p for g in members.values() for p in itertools.combinations(sorted(g), 2)]
    for name, S, margin in scorers:
        if margin is not None:            # same score matrix as its base scorer
            continue
        bad = 0
        for a, b in look:
            ia, ib = np.where(owner == a)[0], np.where(owner == b)[0]
            intra = [S[i, j] for idx in (ia, ib) for i, j in itertools.combinations(idx, 2)]
            if np.max(S[np.ix_(ia, ib)]) >= np.min(intra):
                bad += 1
        sep[name] = {"inseparable": bad, "pairs": len(look)}

    timing = {}
    if not args.skip_timing:
        print("timing ...")
        timing["encode_batch1_ms_p50_p95"] = time_encoders(MODEL, texts, sorted({"cpu", device}))
        full = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        iu = np.triu_indices(len(owner), 1)
        X = np.stack([F[k][iu] for k in LR_FEATURES], -1)
        full.fit(X, (owner[iu[0]] == owner[iu[1]]).astype(int))
        timing["score_top5_ms_p50_p95"] = time_scorers(enc, slots, F, owner, full)
        tok = [len(c) for c in enc["colbert"]]
        timing["storage_bytes_per_entry"] = {
            "dense_fp32": 1024 * 4,
            "colbert_fp32_mean": float(np.mean(tok) * 1024 * 4),
            "colbert_tokens_mean": float(np.mean(tok)),
            "sparse_mean_tokens": float(np.mean([len(s) for s in enc["sparse"]])),
        }
        for k, v in timing.items():
            print(k, json.dumps(v, indent=1))

    out = Path(args.out) / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({
        "device": device, "questions": len(rows), "phrasings": len(texts), "seeds": s["seeds"], "top_k": TOP_K,
        "miss_cost_s": MISS_COST, "wrong_penalty_s": WRONG_PENALTY, "replay_check_t085": check.tolist(),
        "lr_features": LR_FEATURES, "lr_coef_standardised": coef, "lr_no_m3_coef_standardised": coef_nom3, "separability": sep,
        "timing": timing, "scorers": results}, indent=1), encoding="utf-8")
    print("lr coefficients (standardised):", coef)
    print("separability:", sep)
    print("wrote", out)


if __name__ == "__main__":
    main()
