"""Train the learned match scorer and choose its thresholds with Learn then Test.

1. Encode the training phrasings with BGE-M3 (dense + sparse) and build pair features with the same
   functions SafeCache uses at lookup time (safecache/scorer.py).
2. Fit a logistic regression on pairs from the training families: positives are two phrasings of
   the same question, negatives are pairs the dense prefilter could plausibly return (cosine >= 0.5).
3. For each wrong-hit cap, choose a threshold: score the training streams with family-grouped
   cross-validated models (no pair is scored by a model that saw its families), replay them, and run
   Learn then Test (scripts/calibrate_ltt.py). Plain cosine thresholds are chosen the same way, as a
   baseline for held-out comparisons.
4. Save the weights, the scaler, the mean vector, the slot vocabulary and the thresholds as JSON.

Usage:
  python -m scripts.train_scorer                       # all families -> configs/scorers/learned_all.json
  python -m scripts.train_scorer --split-seed 0 --side 0 --out results/local/learned/half0.json
      # train on one half of the families; the other half's qids go to <out>.heldout_qids.txt
"""
import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from safecache.scorer import FEATURES, LearnedScorer, lower_vocab
from scripts.calibrate_ltt import DELTA, grid, ltt_pick, outcome_table
from safecache.config import load_config
from scripts.eval_scorers import build_features, learned_scores, load_setup, pick_device

CAPS = [0.02, 0.05, 0.10]
DEFAULT_OUT = "configs/scorers/learned_all.json"


def family_halves(fam_of, seed):
    roots = sorted(set(fam_of.values()))
    perm = np.random.default_rng(seed).permutation(len(roots))
    first = {roots[k] for k in perm[: len(roots) // 2]}
    return first, set(roots) - first


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def train(setup, keep_roots=None, caps=CAPS):
    """Returns (model dict for LearnedScorer, indices of the training phrasings)."""
    owner_all, fam_all, enc = setup["owner"], setup["fam_of"], setup["enc"]
    keep = set(fam_all.values()) if keep_roots is None else set(keep_roots)
    idx = np.array([k for k, q in enumerate(owner_all) if fam_all[q] in keep])
    texts = [setup["texts"][k] for k in idx]
    owner = owner_all[idx]
    fam_of = {q: fam_all[q] for q in set(owner)}
    sub = {"dense": enc["dense"][idx], "sparse": [enc["sparse"][k] for k in idx],
           "colbert": [enc["colbert"][k] for k in idx]}
    F, _ = build_features(sub, texts)            # mean vector and slot vocabulary from training phrasings only
    D = F["dense"]

    # final model on all training pairs
    iu = np.triu_indices(len(idx), 1)
    y = (owner[iu[0]] == owner[iu[1]]).astype(int)
    usable = (y == 1) | (D[iu] >= 0.5)
    X = np.stack([F[f][iu] for f in FEATURES], -1)[usable]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    pipe.fit(X, y[usable])
    scaler, lr = pipe[0], pipe[-1]

    # thresholds: cross-validated scores on the training streams + Learn then Test
    remap = {int(old): new for new, old in enumerate(idx)}
    orders = [[remap[i] for i in o if i in remap] for o in setup["orders"]]
    n = len(orders[0])
    S_cv, _ = learned_scores(F, owner, fam_of, FEATURES)
    thresholds, cos_thresholds, at = {}, {}, {}
    for S, store, label in ((S_cv, thresholds, "learned"), (D, cos_thresholds, "cosine")):
        ts = grid(S, D)
        codes = outcome_table(S, D, owner, orders, ts)
        wr = (codes == -1).mean(axis=(1, 2))
        cor = (codes == 1).mean(axis=(1, 2))
        for cap in caps:
            k = ltt_pick(ts, wr, n, cap)
            key = f"{cap:.2f}"
            store[key] = None if k is None or not np.isfinite(ts[k]) else float(ts[k])
            if label == "learned":
                at[key] = None if store[key] is None else {"correct": float(cor[k]), "wrong": float(wr[k])}

    model = {
        "features": FEATURES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]),
        "centre": sub["dense"].mean(0).astype(np.float32).tolist(),
        "vocab": sorted(lower_vocab(texts)),
        "thresholds": thresholds,
        "cosine_thresholds": cos_thresholds,
        "meta": {
            "trained": datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "families": sorted(keep),
            "questions": len(set(owner)),
            "phrasings": len(idx),
            "training_pairs": int(usable.sum()),
            "positive_pairs": int(y[usable].sum()),
            "calibration": f"Learn then Test, Hoeffding-Bentkus, delta={DELTA}, one sample per query, "
                           f"{len(orders)} streams of {n} queries, family-grouped CV scores",
            "cv_rates_at_threshold": at,
            "coef_by_feature": dict(zip(FEATURES, np.round(lr.coef_[0], 3).tolist())),
        },
    }
    LearnedScorer(model)                         # fails loudly if the file would not load
    return model, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--split-seed", type=int, help="train on half of the families (with --side)")
    ap.add_argument("--side", type=int, choices=[0, 1], default=0)
    args = ap.parse_args()

    setup = load_setup(pick_device(args.device), load_config(args.config))
    keep = None
    if args.split_seed is not None:
        halves = family_halves(setup["fam_of"], args.split_seed)
        keep = halves[args.side]
    model, idx = train(setup, keep)
    out = Path(args.out)
    LearnedScorer(model).save(out)
    print(f"saved {out}: {model['meta']['questions']} questions, {model['meta']['training_pairs']} pairs")
    print("thresholds (learned):", model["thresholds"])
    print("thresholds (cosine): ", model["cosine_thresholds"])
    print("coefficients:", model["meta"]["coef_by_feature"])
    if keep is not None:
        held = sorted({q for q in setup["owner"] if setup["fam_of"][q] not in keep})
        path = out.with_suffix(".heldout_qids.txt")
        path.write_text("\n".join(held) + "\n", encoding="utf-8")
        print(f"held-out question ids ({len(held)}) -> {path}")


if __name__ == "__main__":
    main()
