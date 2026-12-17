"""Step 10: do second-stage checks fix look-alike wrong hits? Warm-cache test, no stream noise.

Every phrasing is a query and every OTHER phrasing is cached. Candidates = top-k neighbours by
cosine; a verifier walks them best-first and serves the first one it accepts.

Usage:
  python -m scripts.eval_verifiers
  python -m scripts.eval_verifiers --verifiers none,slots,slots_strict,ce@0.5,ce@0.8,slots+ce@0.5 --t 0.80
Writes results/verifiers/: sweep.csv, wrong_hits_t*.csv, false_rejects_t*.csv, v1-v3 *.png
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from safecache.config import load_config
from safecache.embed import Embedder
from safecache.providers import read_jsonl
from safecache.verify import DEFAULT_CE, make_verifier
from scripts.analyze_hard_negatives import families, phrasings

OUT = Path("results/verifiers")
THRESHOLDS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
SUBSETS = ["standalone", "look-alike family", "asked once"]
COLORS = {"correct": "#2e7d32", "wrong": "#c62828", "miss": "#bdbdbd"}


def subset_of(rows, fam_of):
    size = Counter(fam_of.values())
    out = {}
    for r in rows:
        if size[fam_of[r["qid"]]] > 1:
            out[r["qid"]] = "look-alike family"
        elif not r.get("paraphrases"):
            out[r["qid"]] = "asked once"
        else:
            out[r["qid"]] = "standalone"
    return out


def evaluate(dec, sim, cands, owner, t):
    """Per query: (outcome, served index, same-question candidates that were rejected)."""
    res = []
    for i, c in enumerate(cands):
        served, rejected = None, []
        for j in c:
            if sim[i, j] < t:
                break
            ok, score, why = dec[(i, j)]
            if ok:
                served = j
                break
            if owner[j] == owner[i]:
                rejected.append((j, score, why))
        out = "miss" if served is None else ("correct" if owner[served] == owner[i] else "wrong")
        res.append((out, served, rejected if out != "correct" else []))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifiers", default="none,slots,slots_strict,ce@0.5,ce@0.8,slots+ce@0.5")
    ap.add_argument("--ce-model", default=DEFAULT_CE)
    ap.add_argument("--device", default=None)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--t", type=float, default=0.80, help="threshold for detail tables and the bar plot")
    args = ap.parse_args()
    if args.t not in THRESHOLDS:
        THRESHOLDS.append(args.t)
        THRESHOLDS.sort()
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    rows = read_jsonl(cfg["paths"]["miss_answers"])
    fam_of = families(rows)
    sub_of = subset_of(rows, fam_of)
    texts = [t for r in rows for t in phrasings(r)]
    ans_of = {t: r["answer"] for r in rows for t in phrasings(r)}
    owner = np.array([r["qid"] for r in rows for _ in phrasings(r)])
    print(f"{len(rows)} questions, {len(texts)} phrasings; phrasings per subset:",
          dict(Counter(sub_of[q] for q in owner)))

    emb = Embedder(cfg["embedding"]["model_path"]).encode(texts)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    cands = [[int(j) for j in np.argsort(-sim[i])[: args.top_k] if sim[i, j] >= min(THRESHOLDS)]
             for i in range(len(texts))]
    idx_pairs = [(i, j) for i, c in enumerate(cands) for j in c]
    txt_pairs = [(texts[i], texts[j]) for i, j in idx_pairs]

    decisions = {}
    for spec in [s.strip() for s in args.verifiers.split(",") if s.strip()]:
        v = make_verifier(spec, args.ce_model, args.device)
        t0 = time.perf_counter()
        # res = v.accept_many(txt_pairs) if v else [(True, None, "")] * len(txt_pairs)
        res = v.accept_many(txt_pairs, [ans_of[b] for _, b in txt_pairs]) if v else [(True, None, "")] * len(txt_pairs)
        ms = 1000 * (time.perf_counter() - t0) / max(len(txt_pairs), 1)
        decisions[spec] = dict(zip(idx_pairs, res))
        print(f"  {spec:20} {len(txt_pairs)} pairs, {ms:.2f} ms/pair (incl. model load; CE scores cached)")

    sweep, wrong_rows, reject_rows = [], [], []
    for spec, dec in decisions.items():
        for t in THRESHOLDS:
            res = evaluate(dec, sim, cands, owner, t)
            for name in ["all", *SUBSETS]:
                sel = [k for k in range(len(texts)) if name == "all" or sub_of[owner[k]] == name]
                if not sel:
                    continue
                cnt = Counter(res[k][0] for k in sel)
                n, hits = len(sel), cnt["correct"] + cnt["wrong"]
                sweep.append({"verifier": spec, "threshold": t, "subset": name, "n": n,
                              "correct": round(cnt["correct"] / n, 4), "wrong": round(cnt["wrong"] / n, 4),
                              "miss": round(cnt["miss"] / n, 4),
                              "false_reject": round(sum(bool(res[k][2]) for k in sel) / n, 4),
                              "precision": round(cnt["correct"] / hits, 4) if hits else np.nan})
            if t == args.t:
                for k, (out, served, rejected) in enumerate(res):
                    if out == "wrong":
                        wrong_rows.append({"verifier": spec, "qid": owner[k], "served_qid": owner[served],
                                           "subset": sub_of[owner[k]], "cos": round(float(sim[k, served]), 4),
                                           "ce": dec[(k, served)][1], "query": texts[k], "served": texts[served]})
                    for j, score, why in rejected:
                        reject_rows.append({"verifier": spec, "qid": owner[k], "cos": round(float(sim[k, j]), 4),
                                            "ce": score, "why_rejected": why, "query": texts[k],
                                            "rejected_paraphrase": texts[j]})

    df = pd.DataFrame(sweep)
    df.to_csv(OUT / "sweep.csv", index=False)
    pd.DataFrame(wrong_rows).to_csv(OUT / f"wrong_hits_t{args.t:.2f}.csv", index=False)
    pd.DataFrame(reject_rows).to_csv(OUT / f"false_rejects_t{args.t:.2f}.csv", index=False)
    specs = list(decisions)

    # v1: coverage vs precision, all queries and look-alike families
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, name in zip(axes, ["all", "look-alike family"]):
        for spec in specs:
            s = df[(df.subset == name) & (df.verifier == spec)]
            ax.plot(s["correct"], s["precision"], "o-", ms=4, label=spec)
        ax.set(xlabel="correct hits / queries", ylabel="precision (correct / all hits)", title=f"Warm cache: {name}")
        ax.grid(alpha=0.3)
    s = df[(df.subset == "all") & (df.verifier == specs[0])]
    for t, x, y in s[["threshold", "correct", "precision"]].itertuples(index=False):
        axes[0].annotate(f"{t:.2f}", (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "v1_precision_coverage.png", dpi=160)
    plt.close(fig)

    # v2: outcomes at the chosen threshold, per subset
    at = df[df.threshold == args.t]
    fig, axes = plt.subplots(1, len(SUBSETS), figsize=(5 * len(SUBSETS), 4.5), sharey=True)
    for ax, name in zip(axes, SUBSETS):
        s = at[at.subset == name].set_index("verifier").reindex(specs)
        bottom = np.zeros(len(specs))
        for col in ["correct", "wrong", "miss"]:
            ax.bar(range(len(specs)), s[col].fillna(0), bottom=bottom, color=COLORS[col], label=col)
            bottom += s[col].fillna(0).to_numpy()
        ax.set_xticks(range(len(specs)), specs, rotation=40, ha="right", fontsize=8)
        ax.set_title(f"{name} (t={args.t:.2f})")
    axes[0].set_ylabel("share of queries")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "v2_outcomes_by_subset.png", dpi=160)
    plt.close(fig)

    # v3: cross-encoder score distributions (if a CE verifier was run)
    ce_spec = next((s for s in specs if "ce" in s), None)
    if ce_spec:
        groups = {"same question": [], "look-alike (different answer)": [], "other": []}
        for (i, j), (_, score, _) in decisions[ce_spec].items():
            if owner[i] == owner[j]:
                groups["same question"].append(score)
            elif fam_of[owner[i]] == fam_of[owner[j]]:
                groups["look-alike (different answer)"].append(score)
            else:
                groups["other"].append(score)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for (label, vals), color in zip(groups.items(), ["#2e7d32", "#c62828", "#9e9e9e"]):
            ax.hist(vals, bins=np.linspace(0, 1, 41), alpha=0.55, color=color, label=f"{label} (n={len(vals)})")
        ax.set(xlabel="cross-encoder duplicate score", ylabel="candidate pairs",
               title="Does the cross-encoder separate paraphrases from look-alikes?")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "v3_ce_scores.png", dpi=160)
        plt.close(fig)

    pd.set_option("display.width", 200)
    print(f"\n== at t={args.t:.2f} ==")
    print(at[at.subset.isin(["all", "look-alike family", "standalone"])]
          .pivot(index="verifier", columns="subset", values=["correct", "wrong", "precision"]).reindex(specs).to_string())
    best = (df[(df.subset == "all") & (df.precision >= 0.95)].sort_values("correct")
            .groupby("verifier").tail(1)[["verifier", "threshold", "correct", "wrong", "precision"]])
    print("\n== best coverage with precision >= 0.95 (all queries) ==\n", best.to_string(index=False))
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()