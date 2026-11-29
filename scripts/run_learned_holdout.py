"""End-to-end check of the learned scorer inside SafeCache (run_bench.run_stream, mode "learned").

1. Parity. Train on all families and run the real pipeline on the 5 seeded streams. Replay the same
   streams offline with the same model. The two must agree, which shows the cache computes the
   same features and makes the same decisions as the offline experiments. Plain cosine at 0.85 is
   also checked against the H200 numbers.
2. Held out. Split the families in half. Train on one half (thresholds chosen there with Learn then
   Test), then run the pipeline on the other half's questions only. Swap the halves, and repeat for
   several splits. Plain cosine runs on the same held-out streams with its own Learn-then-Test
   threshold from the training half.

Usage:
  python -m scripts.run_learned_holdout                   # 3 splits, caps 5% and 10%
  python -m scripts.run_learned_holdout --split-seeds 0 --caps 0.10
"""
import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from safecache.config import apply_overrides, load_config
from safecache.embed import M3Embedder
from safecache.scorer import LearnedScorer
from scripts.eval_scorers import load_setup, pick_device, replay
from scripts.run_bench import run_stream
from scripts.train_scorer import family_halves, train

def rates(metrics):
    n = metrics["queries"]
    return {"correct": (metrics["hits"] - metrics["wrong_hits"]) / n, "wrong": metrics["wrong_hits"] / n,
            "queries": n, "lookup_ms": 1000 * metrics["latency_breakdown"]["lookup"]["mean_s"],
            "errors": metrics.get("cache_errors", 0)}


def learned_cfg(base, model_path, cap):
    cfg = copy.deepcopy(base)
    cfg["match"] = {"scorer": "learned", "model": str(model_path), "cap": cap, "threshold": None, "margin": None}
    return cfg


def cosine_cfg(base, t):
    cfg = copy.deepcopy(base)
    cfg["match"] = {"scorer": "cosine"}
    cfg["prefilter"]["cosine_threshold"] = t
    return cfg


def offline_matrix(sc, setup):
    """Score every pair of phrasings with the saved model, exactly as SafeCache would."""
    texts, enc, D = setup["texts"], setup["enc"], setup["F"]["dense"]
    sides = [sc.side(t, enc["dense"][k], enc["sparse"][k]) for k, t in enumerate(texts)]
    n = len(texts)
    S = np.full((n, n), -np.inf)
    for i in range(n):
        rows = [sc.feature_row(D[i, j], sides[i], sides[j]) for j in range(n) if j != i]
        S[i, [j for j in range(n) if j != i]] = sc.predict(rows)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local.yaml")
    ap.add_argument("--device", help="override runtime.device")
    ap.add_argument("--split-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--caps", type=float, nargs="+", default=[0.05, 0.10])
    ap.add_argument("--out", default="results/local/learned")
    args = ap.parse_args()

    out = Path(args.out) / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    base = apply_overrides(load_config(args.config), args.device)
    base["paths"]["results"] = str(out / "runs")
    device = pick_device(args.device or ("auto" if base["runtime"]["device"] == "auto" else base["runtime"]["device"]))

    setup = load_setup(device, base)
    SEEDS, STREAM = setup["seeds"], setup["stream_pattern"]
    owner, fam_of, D = setup["owner"], setup["fam_of"], setup["F"]["dense"]
    embedder = M3Embedder(base["embedding"]["model_path"], device=base["runtime"]["device"])
    embedder.warm_up(5)
    report = {"config": args.config, "device": str(embedder.device), "caps": args.caps,
              "split_seeds": args.split_seeds, "parity": {}, "holdout": []}

    # ---------------------------------------------------------- 1. parity
    print("\n== parity: pipeline vs offline replay, all families")
    model, _ = train(setup)
    model_path = out / "scorer_all.json"
    LearnedScorer(model).save(model_path)
    sc = LearnedScorer(model)
    S = offline_matrix(sc, setup)
    for cap in args.caps:
        t = sc.threshold_for(cap)
        if t is None:
            continue
        pipe, off = [], []
        for seed, order in zip(SEEDS, setup["orders"]):
            m, _ = run_stream(f"parity_learned_c{cap:.2f}_s{seed}", STREAM.format(seed=seed),
                              learned_cfg(base, model_path, cap), "learned", embedder, seed)
            pipe.append(rates(m))
            c, w, _ = replay(order, S, D, owner, t)
            off.append({"correct": c / len(order), "wrong": w / len(order)})
        p = {k: float(np.mean([r[k] for r in pipe])) for k in ("correct", "wrong", "lookup_ms")}
        o = {k: float(np.mean([r[k] for r in off])) for k in ("correct", "wrong")}
        report["parity"][f"learned_{cap:.2f}"] = {"threshold": t, "pipeline": p, "offline": o,
                                                  "per_seed_pipeline": pipe, "per_seed_offline": off}
        print(f"  learned, cap {cap:.0%} (t={t:.4f}): pipeline {p['correct']:.3f} correct / {p['wrong']:.3f} wrong, "
              f"offline {o['correct']:.3f} / {o['wrong']:.3f}, lookup {p['lookup_ms']:.2f} ms")
    pipe = [rates(run_stream(f"parity_cosine_085_s{seed}", STREAM.format(seed=seed), cosine_cfg(base, 0.85),
                             "cosine", embedder, seed)[0]) for seed in SEEDS]
    p = {k: float(np.mean([r[k] for r in pipe])) for k in ("correct", "wrong", "lookup_ms")}
    report["parity"]["cosine_0.85"] = {"pipeline": p, "h200": {"correct": 0.251, "wrong": 0.241}}
    print(f"  cosine t=0.85: pipeline {p['correct']:.3f} correct / {p['wrong']:.3f} wrong "
          f"(H200: 0.251 / 0.241), lookup {p['lookup_ms']:.2f} ms")

    # ---------------------------------------------------------- 2. held out
    print("\n== held out: train on half the families, run the pipeline on the other half")
    for split in args.split_seeds:
        halves = family_halves(fam_of, split)
        for side in (0, 1):
            train_roots = halves[side]
            held = {q for q in owner if fam_of[q] not in train_roots}
            model, _ = train(setup, train_roots)
            path = out / f"scorer_split{split}_side{side}.json"
            LearnedScorer(model).save(path)
            for cap in args.caps:
                key = f"{cap:.2f}"
                rec = {"split": split, "side": side, "cap": cap, "held_out_questions": len(held)}
                for method, t, make in (("learned", model["thresholds"][key], lambda: learned_cfg(base, path, cap)),
                                        ("cosine", model["cosine_thresholds"][key], None)):
                    if t is None:            # nothing certified on the training half: the cache serves nothing
                        rec[method] = {"threshold": None, "correct": 0.0, "wrong": 0.0}
                        continue
                    cfg = make() if method == "learned" else cosine_cfg(base, t)
                    runs = [rates(run_stream(f"holdout_{method}_c{key}_sp{split}_side{side}_s{seed}",
                                             STREAM.format(seed=seed), cfg, method, embedder, seed, qids=held)[0])
                            for seed in SEEDS]
                    rec[method] = {"threshold": t, "correct": float(np.mean([r["correct"] for r in runs])),
                                   "wrong": float(np.mean([r["wrong"] for r in runs])),
                                   "wrong_max_seed": float(np.max([r["wrong"] for r in runs])),
                                   "errors": int(sum(r["errors"] for r in runs))}
                report["holdout"].append(rec)
                L, C = rec["learned"], rec["cosine"]
                print(f"  split {split} side {side} cap {cap:4.0%}: learned {L['correct']:.3f} / {L['wrong']:.3f}"
                      f"   cosine {C['correct']:.3f} / {C['wrong']:.3f}   (correct / wrong, held-out questions)")

    summary = {}
    for cap in args.caps:
        recs = [r for r in report["holdout"] if r["cap"] == cap]
        summary[f"{cap:.2f}"] = {
            m: {"correct": float(np.mean([r[m]["correct"] for r in recs])),
                "wrong": float(np.mean([r[m]["wrong"] for r in recs])),
                "folds_over_cap": int(sum(r[m]["wrong"] > cap for r in recs)), "folds": len(recs),
                "folds_serving_nothing": int(sum(r[m]["threshold"] is None for r in recs))}
            for m in ("learned", "cosine")}
    report["holdout_summary"] = summary
    print("\n== held-out summary (mean over folds; each fold = 5 seeded streams)")
    for cap, s in summary.items():
        for m, v in s.items():
            print(f"  cap {float(cap):4.0%} {m:8} correct {v['correct']:6.1%}  wrong {v['wrong']:5.1%}  "
                  f"over cap in {v['folds_over_cap']}/{v['folds']} folds, serves nothing in "
                  f"{v['folds_serving_nothing']}/{v['folds']}")
    (out / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
