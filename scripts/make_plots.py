"""Step 9: figures for the meeting -> <results>/figures/*.png

Needs <results>/*_baseline_summary.csv (run_baselines.py), the run JSONs it lists,
and optionally <results>/hard_negatives/ (analyze_hard_negatives.py).
Usage: python -m scripts.make_plots --penalty 30
       python -m scripts.make_plots --results results/h200/cuda_fp32_torch --hn results/h200/hard_negatives
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from safecache.config import load_config

RESULTS = Path(load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")["paths"]["results"])
HN = Path("results/hard_negatives")
FIG = RESULTS / "figures"
GREEN, RED, GRAY, LIGHT = "#2e7d32", "#c62828", "#757575", "#bdbdbd"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=160)
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def load_summary():
    path = sorted(RESULTS.glob("*_baseline_summary.csv"))[-1]
    df = pd.read_csv(path)
    df["correct_rate"] = (df["hits"] - df["wrong_hits"]) / df["queries"]
    df["wrong_rate"] = df["wrong_hits"] / df["queries"]
    df["missed_rate"] = df["missed_opportunities"] / df["queries"]
    df["first_time_rate"] = 1 - df["hit_rate"] - df["missed_rate"]
    df["overhead_s"] = df["hit_rate"] * 5 - df["saved_5s"]      # saved_X = hit_rate*X - mean overhead
    print("using", path)
    return df


def cosine(df):
    return df[df["mode"] == "cosine"]


def fig_sweep(df):
    g = cosine(df).groupby("threshold")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for col, label, color in [("correct_rate", "correct hits", GREEN), ("wrong_rate", "wrong hits", RED),
                              ("missed_rate", "missed (answer was cached)", GRAY)]:
        m = g[col].mean()
        ax.plot(m.index, m, "o-", color=color, label=label)
        ax.fill_between(m.index, g[col].min(), g[col].max(), color=color, alpha=0.15)
    ax.axhline(df["max_possible_hit_rate"].mean(), ls="--", color="k", lw=1, label="max possible hit rate")
    ax.set(xlabel="cosine threshold", ylabel="share of all queries",
           title="Threshold sweep (mean over seeds, band = min-max)")
    ax.legend(fontsize=8)
    save(fig, "1_threshold_sweep")


def fig_precision_coverage(df):
    c = cosine(df).groupby("threshold")[["hits", "wrong_hits", "correct_rate"]].mean()
    precision = 1 - c["wrong_hits"] / c["hits"].replace(0, np.nan)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(c["correct_rate"], precision, "o-", color="k")
    for t, x, y in zip(c.index, c["correct_rate"], precision):
        ax.annotate(f"t={t:.2f}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.axvline(df["max_possible_hit_rate"].mean(), ls="--", color=LIGHT)
    ax.set(xlabel="correct hits / all queries", ylabel="correct hits / all hits",
           title="Coverage vs. how trustworthy a hit is")
    save(fig, "2_precision_vs_coverage")


def fig_outcomes(df):
    parts = [("correct_rate", "correct hit", GREEN), ("wrong_rate", "wrong hit", RED),
             ("missed_rate", "miss, answer was cached", GRAY), ("first_time_rate", "miss, first time asked", LIGHT)]
    c = cosine(df).groupby("threshold")[[p[0] for p in parts]].mean()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x, bottom = np.arange(len(c)), np.zeros(len(c))
    for col, label, color in parts:
        ax.bar(x, c[col], bottom=bottom, color=color, label=label)
        bottom += c[col].to_numpy()
    ax.set_xticks(x, [f"{t:.2f}" for t in c.index])
    ax.set(xlabel="cosine threshold", ylabel="share of all queries", title="What happens to each query")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "3_query_outcomes")


def fig_savings(df, penalty):
    c = cosine(df).groupby("threshold")[["hit_rate", "correct_rate", "wrong_rate", "overhead_s"]].mean()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for cost, color in [(1, "#90caf9"), (5, "#1e88e5"), (10, "#0d47a1")]:
        ax.plot(c.index, c["hit_rate"] * cost - c["overhead_s"], ":", color=color)
        ax.plot(c.index, c["correct_rate"] * cost - c["wrong_rate"] * penalty - c["overhead_s"],
                "o-", color=color, label=f"miss costs {cost}s")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="cosine threshold", ylabel="seconds saved per query",
           title=f"Net time saved (dotted: as reported; solid: a wrong hit costs {penalty:.0f}s)")
    ax.legend(fontsize=8)
    save(fig, "4_time_saved")


def fig_latency(df, threshold):
    c = cosine(df)
    ts = sorted(c["threshold"].unique())
    t = threshold if threshold in ts else ts[len(ts) // 2]
    m = (c[c["threshold"] == t][["embed_mean_s", "lookup_mean_s", "recheck_mean_s", "write_mean_s"]]
         .mean().fillna(0) * 1000)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.barh(["embed", "lookup", "recheck", "write (on miss)"], m.to_numpy(), color="#1e88e5")
    for i, v in enumerate(m):
        ax.text(v, i, f" {v:.2f} ms", va="center", fontsize=8)
    ax.set(xlabel="mean ms per call", title=f"Where the cache's own time goes (t={t:.2f})")
    save(fig, "5_latency_breakdown")


def fig_hit_scores(df):
    c = cosine(df)
    t = c["threshold"].min()
    correct, wrong, near = [], [], []
    for path in c[c["threshold"] == t]["result_file"]:
        for r in json.loads(Path(path).read_text(encoding="utf-8"))["rows"]:
            if r["hit"]:
                (wrong if r["wrong_hit"] else correct).append(r["candidate_score"])
            elif r["reachable"] and r["best_score"] is not None:
                near.append(r["best_score"])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bins = np.linspace(0.4, 1.0, 50)
    for vals, label, color in [(correct, "correct hits", GREEN), (wrong, "wrong hits", RED),
                               (near, "misses where the answer was cached (best score)", GRAY)]:
        ax.hist(vals, bins=bins, alpha=0.55, color=color, label=f"{label} (n={len(vals)})")
    ax.axvline(t, ls="--", color="k", lw=0.8)
    ax.set(xlabel="cosine score of the served / best candidate", ylabel="count (all seeds)",
           title=f"Where wrong hits live in score space (run at t={t:.2f})")
    ax.legend(fontsize=8)
    save(fig, "8_hit_score_distribution")


def load_hn():
    sim = np.load(HN / "sim.npy")
    meta = json.loads((HN / "phrasings.json").read_text(encoding="utf-8"))
    fam = json.loads((HN / "families.json").read_text(encoding="utf-8"))
    owner = np.array([m["qid"] for m in meta])
    return sim, owner, [m["text"] for m in meta], np.array([fam[q] for q in owner])


def fig_similarity(sim, owner, family):
    i, j = np.triu_indices(len(owner), 1)
    s, same_q, same_f = sim[i, j], owner[i] == owner[j], family[i] == family[j]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(s.min(), 1, 60)
    for label, vals, color in [("paraphrases (same answer)", s[same_q], GREEN),
                               ("look-alikes (different answer)", s[~same_q & same_f], RED),
                               ("unrelated", s[~same_f], LIGHT)]:
        ax.hist(vals, bins=bins, density=True, alpha=0.55, color=color, label=f"{label} (n={len(vals)})")
    for t in (0.80, 0.85, 0.90):
        ax.axvline(t, ls="--", color="k", lw=0.7)
    ax.set(xlabel="cosine similarity", ylabel="density",
           title="Can one threshold separate paraphrases from look-alikes?")
    ax.legend(fontsize=8)
    save(fig, "6_similarity_distributions")


def fig_pair_heatmap(sim, owner, texts, a, b, name):
    idx = np.concatenate([np.where(owner == a)[0], np.where(owner == b)[0]])
    if len(idx) == 0:
        return
    m = sim[np.ix_(idx, idx)]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    im = ax.imshow(m, vmin=max(0.5, float(m.min())), vmax=1, cmap="viridis")
    ax.set_xticks(range(len(idx)), [owner[k] for k in idx], fontsize=7)
    ax.set_yticks(range(len(idx)), [f"{owner[k]}: {texts[k][:60]}" for k in idx], fontsize=7)
    for r in range(len(idx)):
        for c in range(len(idx)):
            ax.text(c, r, f"{m[r, c]:.2f}", ha="center", va="center", fontsize=6,
                    color="w" if m[r, c] < 0.85 else "k")
    n_a = int((owner[idx] == a).sum())
    ax.axhline(n_a - 0.5, color="r")
    ax.axvline(n_a - 0.5, color="r")
    ax.set_title(f"{a} vs {b}: off-diagonal blocks = look-alike similarity (should be low)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    save(fig, name)


def fig_warm_cache():
    w = pd.read_csv(HN / "warm_cache.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for subset, ls in [("look-alike families", "-"), ("no look-alike", "--")]:
        s = w[w["subset"] == subset]
        ax.plot(s["threshold"], s["correct"], ls, marker="o", color=GREEN, label=f"correct, {subset}")
        ax.plot(s["threshold"], s["wrong"], ls, marker="o", color=RED, label=f"wrong, {subset}")
    ax.set(xlabel="cosine threshold", ylabel="share of phrasings",
           title="Warm cache (all other phrasings cached): errors concentrate in look-alikes?")
    ax.legend(fontsize=8)
    save(fig, "9_warm_cache_static")


def main():
    global RESULTS, HN, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--penalty", type=float, default=30, help="seconds a wrong answer costs (an assumption)")
    ap.add_argument("--threshold", type=float, default=0.85, help="threshold for the latency plot")
    ap.add_argument("--results", help="folder with *_baseline_summary.csv, e.g. results/h200/cuda_fp32_torch")
    ap.add_argument("--hn", help="hard-negative folder (default results/hard_negatives)")
    args = ap.parse_args()
    if args.results:
        RESULTS = Path(args.results)
        FIG = RESULTS / "figures"
    if args.hn:
        HN = Path(args.hn)

    df = load_summary()
    fig_sweep(df)
    fig_precision_coverage(df)
    fig_outcomes(df)
    fig_savings(df, args.penalty)
    fig_latency(df, args.threshold)
    fig_hit_scores(df)
    if (HN / "sim.npy").exists():
        sim, owner, texts, family = load_hn()
        fig_similarity(sim, owner, family)
        worst = pd.read_csv(HN / "pair_stats.csv").iloc[0]
        fig_pair_heatmap(sim, owner, texts, worst["qid_a"], worst["qid_b"], "7a_heatmap_worst_pair")
        fig_pair_heatmap(sim, owner, texts, "q016", "q017", "7b_heatmap_quarter_vs_ytd")
        fig_warm_cache()
    else:
        print(f"no {HN / 'sim.npy'}: run scripts.analyze_hard_negatives first for figures 6, 7, 9")


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--penalty", type=float, default=30, help="seconds a wrong answer costs (an assumption)")
#     ap.add_argument("--threshold", type=float, default=0.85, help="threshold for the latency plot")
#     args = ap.parse_args()

#     df = load_summary()
#     fig_sweep(df)
#     fig_precision_coverage(df)
#     fig_outcomes(df)
#     fig_savings(df, args.penalty)
#     fig_latency(df, args.threshold)
#     fig_hit_scores(df)
#     if (HN / "sim.npy").exists():
#         sim, owner, texts, family = load_hn()
#         fig_similarity(sim, owner, family)
#         worst = pd.read_csv(HN / "pair_stats.csv").iloc[0]
#         fig_pair_heatmap(sim, owner, texts, worst["qid_a"], worst["qid_b"], "7a_heatmap_worst_pair")
#         fig_pair_heatmap(sim, owner, texts, "q016", "q017", "7b_heatmap_quarter_vs_ytd")
#         fig_warm_cache()
#     else:
#         print("run scripts.analyze_hard_negatives first for figures 6, 7, 9")


if __name__ == "__main__":
    main()