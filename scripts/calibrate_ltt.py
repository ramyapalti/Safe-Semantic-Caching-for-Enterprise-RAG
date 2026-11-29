"""Choose the cache threshold with Learn then Test (LTT), so the wrong-hit cap holds with a stated
probability instead of only on the data it was tuned on.

Goal: pick threshold t so that  P( true wrong-hit rate at t <= alpha ) >= 1 - delta.

How LTT does it (Angelopoulos et al. 2021):
  1. For each candidate threshold, test the claim "the wrong-hit rate here is above alpha".
     The p-value comes from the Hoeffding-Bentkus bound on the calibration wrong-hit rate.
  2. Walk the thresholds from strictest (fewest hits) to loosest. Keep going while the p-value is
     <= delta. Stop at the first threshold that fails. The last one that passed is the answer.
     Testing in a fixed order like this needs no correction for testing many thresholds.

Two choices of what counts as one independent sample:
  query   each query in a calibration stream. Queries in one stream share the cache, so they are
          not truly independent. This is the usual choice in caching papers.
  family  each look-alike family. Families are independent by construction, but we only have 23.

Test: split the families in half many times. Calibrate on one half, measure on the other half,
and count how often the held-out wrong-hit rate goes over the cap. Compare with the naive rule
("lowest threshold whose calibration wrong-hit rate is <= alpha"), which is what eval_scorers did.

Usage:
  python -m scripts.calibrate_ltt
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binom

from safecache.config import load_config
from scripts.eval_scorers import (LR_NO_COLBERT, TOP_K, learned_scores, load_setup, pick_device,
                                  replay_outcomes)

ALPHAS = [0.02, 0.05, 0.10]
DELTA = 0.10
N_SPLITS = 20             # random family splits; each is used in both directions
N_THRESHOLDS = 80


# ---------------------------------------------------------------- LTT
def hb_pvalue(risk, n, alpha):
    """Hoeffding-Bentkus p-value for H0: true risk > alpha, given mean loss `risk` in [0, 1] over n samples."""
    if n <= 0:
        return 1.0
    r = min(risk, alpha)
    if r <= 0:
        h1 = -math.log(1 - alpha)
    else:
        h1 = r * math.log(r / alpha) + (1 - r) * math.log((1 - r) / (1 - alpha))
    p_hoeffding = math.exp(-n * h1)
    p_bentkus = math.e * binom.cdf(math.ceil(n * risk), n, alpha)
    return min(p_hoeffding, p_bentkus)


def ltt_pick(thresholds_desc, risks, n, alpha, delta=DELTA):
    """Fixed-sequence testing from the strictest threshold down. Returns an index, or None if even
    the strictest threshold cannot be certified (then the cache should not serve anything)."""
    chosen = None
    for k, _ in enumerate(thresholds_desc):
        if hb_pvalue(risks[k], n, alpha) <= delta:
            chosen = k
        else:
            break
    return chosen


def naive_pick(risks, correct, alpha):
    ok = [k for k in range(len(risks)) if risks[k] <= alpha]
    return max(ok, key=lambda k: correct[k]) if ok else None


def families_needed(alpha, delta=DELTA):
    """Smallest number of independent samples that can certify alpha even with zero observed errors."""
    return math.ceil(math.log(delta) / math.log(1 - alpha))


# ---------------------------------------------------------------- outcomes
def outcome_table(S, D, owner, orders, thresholds):
    """codes[t, seed, position] for every threshold and stream (1 correct, -1 wrong, 0 miss)."""
    return np.stack([np.stack([replay_outcomes(o, S, D, owner, t) for o in orders]) for t in thresholds])


def summarise(codes, fam_idx, n_fam):
    """Per threshold: mean correct and wrong rate over seeds, and per-family wrong rate (mean over seeds)."""
    correct = (codes == 1).mean(axis=(1, 2))
    wrong = (codes == -1).mean(axis=(1, 2))
    fam_wrong = np.zeros((codes.shape[0], n_fam))
    counts = np.bincount(fam_idx, minlength=n_fam)
    for k in range(codes.shape[0]):
        w = (codes[k] == -1).mean(axis=0)                      # per position, mean over seeds
        fam_wrong[k] = np.bincount(fam_idx, weights=w, minlength=n_fam) / np.maximum(counts, 1)
    return correct, wrong, fam_wrong


def grid(S, D):
    Dn = D.copy()
    np.fill_diagonal(Dn, -np.inf)
    top = np.argsort(-Dn, axis=1)[:, :TOP_K]
    v = np.take_along_axis(S, top, 1).ravel()
    v = v[np.isfinite(v)]
    ts = np.unique(np.quantile(v, np.linspace(0, 1, N_THRESHOLDS)))
    return np.sort(np.append(ts, np.inf))[::-1]              # strictest first


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/local/ltt")
    args = ap.parse_args()

    s = load_setup(pick_device(args.device), load_config(args.config))
    F, owner, fam_of, orders = s["F"], s["owner"], s["fam_of"], s["orders"]
    D = F["dense"]
    roots = sorted(set(fam_of.values()))
    root_index = {r: k for k, r in enumerate(roots)}
    fam_of_phr = np.array([root_index[fam_of[q]] for q in owner])

    print("fitting family-grouped logistic regression ...")
    S_lr, _ = learned_scores(F, owner, fam_of, LR_NO_COLBERT)
    veto = D.copy()
    veto[F["conflict_time"] > 0] = -np.inf
    scorers = {"Plain cosine": D, "Cosine + month and quarter veto": veto,
               "Learned scorer (no ColBERT)": S_lr}

    print("families needed to certify a cap with zero observed wrong hits, delta = "
          f"{DELTA}: " + ", ".join(f"{a:.0%}: {families_needed(a)}" for a in ALPHAS))

    rng = np.random.default_rng(7)
    splits = []
    for _ in range(N_SPLITS):
        half = set(rng.permutation(len(roots))[: len(roots) // 2].tolist())
        side = np.isin(fam_of_phr, list(half))
        splits += [(side, ~side), (~side, side)]

    report = {"delta": DELTA, "alphas": ALPHAS, "splits": len(splits),
              "families_needed": {str(a): families_needed(a) for a in ALPHAS}, "scorers": {}}
    for name, S in scorers.items():
        ts = grid(S, D)
        res = {str(a): {m: [] for m in ("naive", "ltt_query", "ltt_family")} for a in ALPHAS}
        for cal, test in splits:
            sub = lambda m: [[i for i in o if m[i]] for o in orders]
            cal_o, test_o = sub(cal), sub(test)
            cal_codes = outcome_table(S, D, owner, cal_o, ts)
            test_codes = outcome_table(S, D, owner, test_o, ts)
            cal_fam = fam_of_phr[np.array(cal_o[0])]           # same set of phrasings in every seed
            fam_ids, cal_fam_idx = np.unique(cal_fam, return_inverse=True)
            c_cor, c_wr, c_famwr = summarise(cal_codes, cal_fam_idx, len(fam_ids))
            t_cor = (test_codes == 1).mean(axis=(1, 2))
            t_wr = (test_codes == -1).mean(axis=(1, 2))
            n_query, n_fam = len(cal_o[0]), len(fam_ids)
            for a in ALPHAS:
                picks = {
                    "naive": naive_pick(c_wr, c_cor, a),
                    "ltt_query": ltt_pick(ts, c_wr, n_query, a),
                    "ltt_family": ltt_pick(ts, c_famwr.mean(axis=1), n_fam, a),
                }
                for m, k in picks.items():
                    if k is None:                               # nothing certified: serve nothing
                        res[str(a)][m].append({"correct": 0.0, "wrong": 0.0, "threshold": None})
                    else:
                        res[str(a)][m].append({"correct": float(t_cor[k]), "wrong": float(t_wr[k]),
                                               "threshold": float(ts[k]), "cal_wrong": float(c_wr[k])})

        # thresholds for deployment: calibrate on everything we have
        all_codes = outcome_table(S, D, owner, orders, ts)
        a_cor = (all_codes == 1).mean(axis=(1, 2))
        a_wr = (all_codes == -1).mean(axis=(1, 2))
        deploy = {}
        for a in ALPHAS:
            k = ltt_pick(ts, a_wr, len(orders[0]), a)
            deploy[str(a)] = None if k is None else {"threshold": float(ts[k]), "correct": float(a_cor[k]),
                                                     "wrong": float(a_wr[k])}

        summary = {}
        print(f"\n== {name}")
        for a in ALPHAS:
            summary[str(a)] = {}
            for m, runs in res[str(a)].items():
                w = np.array([r["wrong"] for r in runs])
                c = np.array([r["correct"] for r in runs])
                none = sum(r["threshold"] is None for r in runs)
                summary[str(a)][m] = {"test_correct": float(c.mean()), "test_wrong": float(w.mean()),
                                      "test_wrong_p90": float(np.quantile(w, 0.9)),
                                      "over_cap": float((w > a).mean()), "no_threshold": none / len(runs)}
                print(f"  cap {a:4.0%}  {m:10}  held-out correct {c.mean():6.1%}  wrong {w.mean():5.1%} "
                      f"(90th pct {np.quantile(w, 0.9):5.1%})  over cap in {(w > a).mean():4.0%} of splits"
                      f"{f'  (nothing certified in {none}/{len(runs)})' if none else ''}")
            d = deploy[str(a)]
            print(f"  cap {a:4.0%}  deploy threshold (all data, LTT per query): "
                  + ("none" if d is None else f"{d['threshold']:.4f} -> {d['correct']:.1%} correct, "
                                              f"{d['wrong']:.1%} wrong in sample"))
        report["scorers"][name] = {"summary": summary, "deploy": deploy, "runs": res}

    out = Path(args.out) / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
