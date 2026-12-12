"""Where does the judge help? Judge quality per cosine band, on a stratified sample of question pairs.

The stream experiments (eval_judge.py) mix everything: easy and hard pairs, a cache that fills as it goes. This one asks a
narrower question that is useful for profiling: for pairs whose plain cosine is LOW and for pairs whose cosine is HIGH,
how well does each judge (model size x precision) tell a real paraphrase from a look-alike?

  paraphrase  two phrasings of the same question               (the judge should say Yes)
  look-alike  different questions in the same look-alike family (the judge should say No; the dangerous case)
  other       questions from unrelated families                 (trivially different; mostly low cosine)

Pairs are sampled per (band, category) with a fixed seed, so every model and precision judges the SAME pairs and the
numbers can be compared. Metrics are per pair, not "% of queries": because the sample is stratified, base rates are
artificial, so we report rates within a class:
  TPR@FPR  share of paraphrases accepted when at most 1% / 5% of look-alikes are accepted (threshold set inside the band,
           so it is in-sample and slightly optimistic; the bootstrap interval shows the noise)
  AUC      paraphrase vs look-alike (and vs all negatives)
  the same two numbers for plain cosine in the same band, to show what the judge adds
  Yes-rate at tau 0.5 per class.
These are NOT the end-to-end correct-hit rates of eval_judge.py and cannot be compared with them.

  python -m scripts.eval_judge_bands --config configs/gcp_l4_149.yaml --device cuda:0 --model Qwen/Qwen3-1.7B \\
      --backend hf --quant none --edges 0.80 --out results/gcp_l4_149/bands
  python -m scripts.eval_judge_bands ... --edges 0.75 0.85        # three bands
Scores are cached per (model, precision, prompt) in --out, so reruns are fast.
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
from scripts.eval_judge import add_judge_args, build_judge, judge_scores
from scripts.eval_scorers import load_setup, pick_device

CATS = ["paraphrase", "look-alike", "other"]


def band_names(edges):
    names = [f"cos < {edges[0]:.2f}"]
    names += [f"{a:.2f} <= cos < {b:.2f}" for a, b in zip(edges, edges[1:])]
    return names + [f"cos >= {edges[-1]:.2f}"]


def tpr_at_fpr(pos, neg, fpr):
    """Share of positives accepted by the loosest threshold that accepts at most `fpr` of the negatives."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.quantile(neg, 1 - fpr)
    return float((pos > thr).mean())


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def boot(fn, pos, neg, rng, n=200):
    vals = []
    for _ in range(n):
        p = rng.choice(pos, len(pos)) if len(pos) else pos
        q = rng.choice(neg, len(neg)) if len(neg) else neg
        vals.append(fn(p, q))
    vals = np.array(vals, float)
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))] if np.isfinite(vals).any() else [None, None]


def band_metrics(df, rng):
    """df: dict of arrays cat, cos, p for one band."""
    out = {"n": {c: int((df["cat"] == k).sum()) for k, c in enumerate(CATS)}}
    P = {c: df["p"][df["cat"] == k] for k, c in enumerate(CATS)}
    C = {c: df["cos"][df["cat"] == k] for k, c in enumerate(CATS)}
    neg_all_p = np.r_[P["look-alike"], P["other"]]
    neg_all_c = np.r_[C["look-alike"], C["other"]]
    for who, pos, neg, negall in (("judge", P["paraphrase"], P["look-alike"], neg_all_p),
                                  ("cosine", C["paraphrase"], C["look-alike"], neg_all_c)):
        m = {"auc_vs_lookalike": auc(pos, neg), "auc_vs_all_negatives": auc(pos, negall),
             "tpr_at_fpr1": tpr_at_fpr(pos, neg, 0.01), "tpr_at_fpr5": tpr_at_fpr(pos, neg, 0.05)}
        m["auc_vs_lookalike_ci"] = boot(auc, pos, neg, rng)
        m["tpr_at_fpr5_ci"] = boot(lambda a, b: tpr_at_fpr(a, b, 0.05), pos, neg, rng)
        out[who] = m
    out["judge"]["yes_rate_at_0.5"] = {c: (float((P[c] >= 0.5).mean()) if len(P[c]) else None) for c in CATS}
    out["judge"]["median_p_yes"] = {c: (float(np.median(P[c])) if len(P[c]) else None) for c in CATS}
    return out


def main():
    ap = argparse.ArgumentParser()
    add_judge_args(ap)
    ap.add_argument("--edges", type=float, nargs="+", default=[0.80],
                    help="cosine cut points. One value = two bands (low, high); two values = three bands")
    ap.add_argument("--per-cell", type=int, default=400, help="pairs per (band, paraphrase / look-alike)")
    ap.add_argument("--per-other", type=int, default=200, help="pairs per band for unrelated-family pairs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    edges = sorted(args.edges)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    cfg = load_config(args.config)
    setup = load_setup(device, cfg)
    D, owner, texts = np.asarray(setup["F"]["dense"]), np.asarray(setup["owner"]), setup["texts"]
    fam = np.array([setup["fam_of"][q] for q in owner])
    n = len(texts)
    if device == "mps":
        torch.mps.empty_cache()
    elif str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    ii, jj = np.where(~np.eye(n, dtype=bool))
    cos = D[ii, jj]
    same = owner[ii] == owner[jj]
    look = (fam[ii] == fam[jj]) & ~same
    cat = np.where(same, 0, np.where(look, 1, 2))
    band = np.searchsorted(edges, cos, side="right")
    names = band_names(edges)
    rng = np.random.default_rng(args.seed)
    chosen = []
    for b in range(len(names)):
        for k in range(3):
            idx = np.where((band == b) & (cat == k))[0]
            cap = args.per_other if k == 2 else args.per_cell
            chosen.append(rng.choice(idx, min(cap, len(idx)), replace=False) if len(idx) else idx)
    sel = np.concatenate(chosen)
    need = [(int(ii[s]), int(jj[s])) for s in sel]
    avail = {names[b]: {CATS[k]: int(((band == b) & (cat == k)).sum()) for k in range(3)} for b in range(len(names))}
    print("pairs available per band and class:", json.dumps(avail))
    print(f"judging {len(need)} sampled pairs")

    judge = build_judge(args, cfg, device)
    print("judge:", json.dumps(judge.info()))
    J, speed = judge_scores(judge, texts, need, out_dir, args.batch_size)
    p = np.array([J[i, j] for i, j in need])

    metrics = {}
    s_band, s_cat, s_cos = band[sel], cat[sel], cos[sel]
    for b, name in enumerate(names):
        m = s_band == b
        metrics[name] = band_metrics({"cat": s_cat[m], "cos": s_cos[m], "p": p[m]}, np.random.default_rng(1))
        j, c = metrics[name]["judge"], metrics[name]["cosine"]
        print(f"{name}: n {metrics[name]['n']}  judge AUC {j['auc_vs_lookalike']:.3f} (cosine {c['auc_vs_lookalike']:.3f})  "
              f"TPR@5%FPR judge {j['tpr_at_fpr5']:.3f} (cosine {c['tpr_at_fpr5']:.3f})")

    stamp = f"{datetime.now():%Y-%m-%d_%H%M%S}_{args.model.replace('/', '_')}_{judge.tag}_bands"
    out = out_dir / f"{stamp}.json"
    out.write_text(json.dumps({
        "judge": judge.info(), "device": device, "edges": edges, "band_names": names, "per_cell": args.per_cell,
        "per_other": args.per_other, "seed": args.seed, "available_pairs": avail, "scoring_speed": speed,
        "metrics": metrics,
        "pairs": [{"band": int(s_band[k]), "cat": int(s_cat[k]), "cos": float(s_cos[k]), "p_yes": float(p[k])}
                  for k in range(len(p))]}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
