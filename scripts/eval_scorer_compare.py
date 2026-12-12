"""Compare the cache front-end scorers on the SAME data, thresholds and protocols. No judge, no LLM: runs on CPU.

Scorers:   cosine | cosine+slots (diagnostic style, rule-based SlotChecker) | learned (ours, family-grouped CV)
           | learned+slots (learned score, then reject if the slot rule fires)
Protocols: stream  cold-start seeded streams, cache fills as queries miss      (our eval_judge protocol, ceiling ~68% on 149 q)
           warm    every phrasing checked against every other phrasing         (diagnostic.py protocol, ceiling ~93% on 149 q)
Both use the dense top-5 as candidates and serve the best-scoring one if it clears the threshold.
Rates are shares of ALL queries; caps are on wrong hits. "in-sample" = threshold picked on the same queries (optimistic);
"held-out" = threshold picked on other look-alike families, applied to the rest (honest, use this one).

  python -m scripts.eval_scorer_compare --config configs/local_149.yaml --device cpu
  python -m scripts.eval_scorer_compare --config configs/local.yaml --device cpu        # 53 questions
Output: <results>/scorer_compare/<tag>/{summary.json,summary.md}  (results from the config; --out overrides)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from safecache.config import load_config
from safecache.verify import SlotChecker
from scripts.eval_scorers import (CAPS, LR_NO_COLBERT, TOP_K, holdout_thresholds, learned_scores, load_setup,
                                  pick_device, sweep)

FOLDS = 5


def slot_ok_matrix(texts):
    sc, n = SlotChecker(), len(texts)
    ok = np.ones((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            ok[i, j] = ok[j, i] = sc.check(texts[i], texts[j])[0]
    return ok


def warm_eval(S, D, own, fam, caps=CAPS):
    """Each phrasing against all others. Returns in-sample and family-grouped CV correct/wrong per cap."""
    n = len(own)
    Dn = D.astype(np.float64).copy()
    np.fill_diagonal(Dn, -np.inf)
    top = np.argsort(-Dn, 1, kind="stable")[:, :TOP_K]
    sc = np.take_along_axis(S, top, 1)
    b = sc.argmax(1)
    best = sc[np.arange(n), b]
    right = (own[top[np.arange(n), b]] == own)
    has_sib = np.array([(own == q).sum() > 1 for q in own])
    fin = best[np.isfinite(best)]
    ts = np.append(np.unique(np.quantile(fin, np.linspace(0, 1, 200))), np.inf)
    roots = np.unique(fam)
    np.random.default_rng(0).shuffle(roots)
    fold_of = {r: i % FOLDS for i, r in enumerate(roots)}
    fold = np.array([fold_of[x] for x in fam])
    res = {"ceiling": float(has_sib.mean()), "in_sample": {}, "held_out": {}}
    for cap in caps:
        def pick(mask):
            ok = [(float((((best >= t) & right) & mask).sum() / mask.sum()), t) for t in ts
                  if ((best >= t) & ~right & mask).sum() / mask.sum() <= cap]
            return max(ok)[1]
        t = pick(np.ones(n, bool))
        res["in_sample"][str(cap)] = {"correct": float(((best >= t) & right).mean()),
                                      "wrong": float(((best >= t) & ~right).mean())}
        c = w = 0
        for f in range(FOLDS):
            tf = pick(fold != f)
            te = fold == f
            c += ((best >= tf) & right & te).sum()
            w += ((best >= tf) & ~right & te).sum()
        res["held_out"][str(cap)] = {"correct": float(c / n), "wrong": float(w / n)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--splits", type=int, default=10, help="random half-splits of families for the stream held-out numbers")
    ap.add_argument("--out", help="default: <paths.results parent>/scorer_compare")
    a = ap.parse_args()
    cfg = load_config(a.config)
    st = load_setup(pick_device(a.device), cfg)
    own, texts, orders, fam_of, F = st["owner"], st["texts"], st["orders"], st["fam_of"], st["F"]
    fam = np.array([fam_of[q] for q in own])
    D = F["dense"]
    t0 = time.perf_counter()
    ok = slot_ok_matrix(texts)
    print(f"slot check on {len(texts)}^2/2 pairs: {time.perf_counter() - t0:.1f}s; "
          f"slots reject {1 - ok[np.triu_indices(len(texts), 1)].mean():.1%} of all pairs")
    L, coef = learned_scores(F, own, fam_of, LR_NO_COLBERT)
    neg = np.float32(-np.inf)
    scorers = {"cosine": D, "cosine+slots": np.where(ok, D, neg), "learned": L, "learned+slots": np.where(ok, L, neg)}
    out = {"config": a.config, "queries_per_stream": len(orders[0]), "streams": len(orders), "phrasings": len(texts),
           "learned_coef": coef, "scorers": {}}
    for name, S in scorers.items():
        t0 = time.perf_counter()
        sw = sweep(name, S, D, own, orders)
        ho = holdout_thresholds(S, D, own, fam_of, orders, caps=tuple(CAPS), splits=a.splits)
        out["scorers"][name] = {
            "stream": {"in_sample": sw["best_at_cap"], "held_out": ho},
            "warm": warm_eval(S, D, own, fam)}
        print(f"{name}: {time.perf_counter() - t0:.0f}s")
    # stream ceiling: share of queries that have an earlier phrasing of the same question in the stream
    seen = []
    for o in orders:
        s, c = set(), 0
        for i in o:
            c += own[i] in s
            s.add(own[i])
        seen.append(c / len(o))
    out["stream_ceiling"] = float(np.mean(seen))

    def pc(x):
        return f"{100 * x:.1f}"
    L_ = [f"# Scorer comparison ({a.config})", "",
          f"Stream ceiling {pc(out['stream_ceiling'])}%, warm ceiling {pc(next(iter(out['scorers'].values()))['warm']['ceiling'])}%. "
          "Cells: correct % / wrong %, shares of all queries. Held-out = threshold chosen on other families.", ""]
    for proto in ("stream", "warm"):
        for kind in ("held_out", "in_sample"):
            L_ += [f"## {proto}, {kind.replace('_', '-')}", "", "| scorer | cap 1% | cap 2% | cap 5% |", "|---|---|---|---|"]
            for name, r in out["scorers"].items():
                cells = [r[proto][kind][str(c)] for c in CAPS]
                L_.append(f"| {name} | " + " | ".join(f"{pc(x['correct'])} / {pc(x['wrong'])}" for x in cells) + " |")
            L_.append("")
    root = Path(a.out) if a.out else Path(cfg["paths"]["results"]).parent / "scorer_compare"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (root / "summary.md").write_text("\n".join(L_), encoding="utf-8")
    print("\n".join(L_))
    print("wrote", root)


if __name__ == "__main__":
    main()
