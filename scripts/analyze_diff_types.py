"""Step 8b: what kind of difference lets a look-alike question fool the embedder?

Labels every look-alike pair by what differs (date, period, product, company, ...), then asks:
  1. which difference types cause wrong hits (stream runs + warm cache)
  2. were those ranking failures (right answer already cached)?
  3. does cosine just follow word overlap, for paraphrases and look-alikes alike?

Reads the outputs of scripts.analyze_hard_negatives (run it with --runs first). No embedder needed.
Usage:
  python -m scripts.analyze_diff_types              # latest batch of runs in stream_wrong_hits.csv
  python -m scripts.analyze_diff_types --batch all  # every batch
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HN = Path("results/hard_negatives")
OUT = HN / "diff_types"
GREEN, RED, LIGHT = "#2e7d32", "#c62828", "#bdbdbd"

# What differs between the two questions of each look-alike pair. First label = primary.
#   date:      a specific month/day (March vs April, Mar 26 vs Apr 2)
#   period:    quarter / full year / year-to-date / fiscal quarter
#   product:   fertilizer, grade or crop (DAP vs MOP, 0-30-10 vs 0-20-20, corn vs soybeans)
#   company:   company or business unit (Yara vs Mitsubishi, DSM Agro vs DSM Melamine)
#   region:    buyer region (Europe vs South America)
#   basis:     price basis (CFR South Brazil vs FOB Black Sea)
#   metric:    what is measured (22-crop acreage vs principal crops, tax credit vs tariff)
#   qualifier: size/category word (large vs small shippers)
#   intent:    asks for a number vs asks why
DIFF = {
    ("q001", "q002"): ["basis"],
    ("q003", "q004"): ["product"],
    ("q005", "q006"): ["date"],
    ("q005", "q012"): ["intent"],
    ("q005", "q021"): ["period"],
    ("q006", "q012"): ["intent", "date"],
    ("q006", "q021"): ["period"],
    ("q012", "q021"): ["intent", "period"],
    ("q007", "q008"): ["period"],
    ("q009", "q010"): ["product"],
    ("q009", "q047"): ["date", "product"],
    ("q010", "q047"): ["date", "product"],
    ("q013", "q014"): ["company"],
    ("q013", "q028"): ["company", "product"],
    ("q013", "q029"): ["product"],
    ("q014", "q028"): ["product"],
    ("q014", "q029"): ["company", "product"],
    ("q028", "q029"): ["company", "product"],
    ("q015", "q026"): ["company"],
    ("q015", "q027"): ["company"],
    ("q026", "q027"): ["company"],
    ("q016", "q017"): ["period"],
    ("q018", "q019"): ["period"],
    ("q018", "q020"): ["period", "product"],
    ("q019", "q020"): ["product"],
    ("q022", "q023"): ["company"],
    ("q024", "q025"): ["company"],
    ("q030", "q031"): ["company"],
    ("q030", "q032"): ["company"],
    ("q031", "q032"): ["company"],
    ("q033", "q034"): ["date"],
    ("q035", "q036"): ["region"],
    ("q037", "q038"): ["period"],
    ("q039", "q040"): ["region", "basis"],
    ("q041", "q042"): ["metric"],
    ("q043", "q044"): ["qualifier"],
    ("q045", "q046"): ["product"],
    ("q048", "q049"): ["metric"],
    ("q050", "q051"): ["date"],
    ("q052", "q053"): ["company"],
}
COLORS = {"date": "#1f77b4", "period": "#ff7f0e", "product": "#2ca02c", "company": "#d62728",
          "region": "#9467bd", "basis": "#8c564b", "metric": "#e377c2", "qualifier": "#bcbd22",
          "intent": "#17becf", "cross-family": "#7f7f7f", "unlabeled": "#c7c7c7"}
TYPE_ORDER = list(COLORS)
STOP = set("what was the of for in did how much is a an to at by its it per were be will does do "
           "that from with on as which has had have this".split())


# ---------- helpers ----------
def key(a, b):
    return tuple(sorted((a, b)))


def tokens(text):
    return set(re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", text.lower())) - STOP


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def diff_words(a, b):
    return f"{' '.join(sorted(a - b))}  <->  {' '.join(sorted(b - a))}"


def primary(a, b, fam):
    if a not in fam or b not in fam:
        return "unlabeled"
    if fam[a] != fam[b]:
        return "cross-family"
    return DIFF.get(key(a, b), ["unlabeled"])[0]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ---------- analyses ----------
def pair_table(pairs):
    missing = [key(a, b) for a, b in zip(pairs.qid_a, pairs.qid_b) if key(a, b) not in DIFF]
    if missing:
        print("WARNING: no difference label for", missing, "-> add them to DIFF")
    pairs = pairs.copy()
    pairs["types"] = ["+".join(DIFF.get(key(a, b), ["unlabeled"])) for a, b in zip(pairs.qid_a, pairs.qid_b)]
    pairs["primary"] = [t.split("+")[0] for t in pairs["types"]]
    ta, tb = [tokens(x) for x in pairs.closest_a], [tokens(x) for x in pairs.closest_b]
    pairs["closest_jaccard"] = [round(jaccard(a, b), 3) for a, b in zip(ta, tb)]
    pairs["closest_diff_words"] = [diff_words(a, b) for a, b in zip(ta, tb)]
    return pairs


def warm_cache_errors(sim, owner, texts, toks, fam):
    """Every other phrasing cached: where does the nearest neighbour come from a different question?"""
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    top, best = s.argmax(1), s.max(1)
    rows = []
    for i, j in enumerate(top):
        if owner[i] == owner[j]:
            continue
        same = [sim[i, k] for k in np.where(owner == owner[i])[0] if k != i]
        rows.append({"qid": owner[i], "neighbor_qid": owner[j], "type": primary(owner[i], owner[j], fam),
                     "cos": round(float(best[i]), 4),
                     "best_same_question_cos": round(float(max(same)), 4) if same else np.nan,
                     "jaccard": round(jaccard(toks[i], toks[j]), 3),
                     "diff_words": diff_words(toks[i], toks[j]),
                     "query": texts[i], "neighbor": texts[j]})
    return pd.DataFrame(rows)


def load_hits(batch, fam):
    path = HN / "stream_wrong_hits.csv"
    if not path.exists():
        print("no stream_wrong_hits.csv -> run scripts.analyze_hard_negatives --runs ... first")
        return None, 0
    h = pd.read_csv(path)
    h["batch"] = h["run"].str[:10]                       # run files start with the date
    if batch == "latest":
        h = h[h["batch"] == h["batch"].max()].copy()
    h["type"] = [primary(q, s, fam) for q, s in zip(h.qid, h.served_qid)]
    h["right_entry_was_cached"] = h["right_entry_was_cached"].astype(str).str.lower() == "true"
    n_runs = len(h[["batch", "seed"]].drop_duplicates())  # (batch, seed) combos = runs per threshold
    print(f"stream: {len(h)} wrong hits, batches {sorted(h.batch.unique())}, {n_runs} runs per threshold")
    return h, n_runs


# ---------- plots ----------
def plot_stream(h, n_runs):
    ts = [t for t in (0.75, 0.85, 0.92) if t in set(h.threshold)]
    fig, axes = plt.subplots(1, len(ts), figsize=(5 * len(ts), 4.5), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], ts):
        c = (h[h.threshold == t].groupby(["type", "right_entry_was_cached"]).size().unstack(fill_value=0)
             .reindex(index=TYPE_ORDER, columns=[False, True], fill_value=0) / n_runs)
        c = c[c.sum(1) > 0]
        x, colors = np.arange(len(c)), [COLORS[k] for k in c.index]
        ax.bar(x, c[False], color=colors)
        ax.bar(x, c[True], bottom=c[False], color=colors, hatch="//", edgecolor="k", linewidth=0.5)
        ax.set_xticks(x, c.index, rotation=45, ha="right")
        ax.set_title(f"t={t:.2f}")
    axes[0][0].set_ylabel("wrong hits per run")
    axes[0][0].legend(handles=[Patch(facecolor=LIGHT, label="right answer not cached yet"),
                               Patch(facecolor=LIGHT, hatch="//", edgecolor="k",
                                     label="right answer WAS cached (ranking failure)")], fontsize=7)
    fig.suptitle("Stream: which kind of difference produced the wrong hits?")
    save(fig, "d1_stream_wrong_hits_by_type")


def plot_margins(pairs):
    p = pairs.sort_values("margin")
    fig, ax = plt.subplots(figsize=(8, 0.25 * len(p) + 1.5))
    ax.barh([f"{a}/{b} ({t})" for a, b, t in zip(p.qid_a, p.qid_b, p.types)], p.margin,
            color=[COLORS[t] for t in p.primary])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="margin = lowest paraphrase cos - highest look-alike cos  (<0: no threshold works)",
           title="Per-pair separability, coloured by what differs")
    ax.tick_params(axis="y", labelsize=7)
    save(fig, "d2_margin_by_type")


def plot_overlap(sim, owner, toks, fam):
    fam_arr = np.array([fam[q] for q in owner])
    i, j = np.triu_indices(len(owner), 1)
    cos = sim[i, j]
    jac = np.array([jaccard(toks[a], toks[b]) for a, b in zip(i, j)])
    same_q, same_f = owner[i] == owner[j], fam_arr[i] == fam_arr[j]
    groups = [("unrelated", ~same_f, LIGHT, 4),
              ("look-alike (different answer)", same_f & ~same_q, RED, 14),
              ("paraphrase (same answer)", same_q, GREEN, 14)]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    stats = []
    for label, m, color, size in groups:
        r = np.corrcoef(jac[m], cos[m])[0, 1]
        stats.append({"group": label, "n": int(m.sum()), "mean_word_overlap": round(float(jac[m].mean()), 3),
                      "mean_cos": round(float(cos[m].mean()), 3), "pearson_r_cos_vs_overlap": round(float(r), 3)})
        ax.scatter(jac[m], cos[m], s=size, alpha=0.5 if label != "unrelated" else 0.15, color=color,
                   label=f"{label}: overlap {jac[m].mean():.2f}, r={r:.2f}")
    for t in (0.80, 0.85, 0.90):
        ax.axhline(t, ls="--", color="k", lw=0.6)
    ax.set(xlabel="word overlap (Jaccard of content words)", ylabel="cosine",
           title="Does cosine just follow word overlap?")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "d3_cosine_vs_word_overlap")
    return pd.DataFrame(stats)


def plot_warm(warm):
    counts = warm["type"].value_counts().reindex(TYPE_ORDER).dropna()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    a1.bar(counts.index, counts.values, color=[COLORS[k] for k in counts.index])
    a1.set(ylabel="phrasings whose nearest neighbour is WRONG", title="Warm cache: error count by type")
    a1.tick_params(axis="x", rotation=45)
    data = [warm.loc[warm.type == k, "cos"].values for k in counts.index]
    a2.boxplot(data, positions=range(len(data)))
    a2.set_xticks(range(len(data)), counts.index, rotation=45, ha="right")
    for t in (0.85, 0.90):
        a2.axhline(t, ls="--", color="k", lw=0.6)
    a2.set(ylabel="cosine of the wrong neighbour", title="How confident is the wrong match?")
    save(fig, "d4_warm_cache_errors_by_type")


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="latest", help='"latest" (default) or "all"')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    sim = np.load(HN / "sim.npy")
    meta = json.loads((HN / "phrasings.json").read_text(encoding="utf-8"))
    fam = json.loads((HN / "families.json").read_text(encoding="utf-8"))
    owner = np.array([m["qid"] for m in meta])
    texts = [m["text"] for m in meta]
    toks = [tokens(t) for t in texts]

    pairs = pair_table(pd.read_csv(HN / "pair_stats.csv"))
    warm = warm_cache_errors(sim, owner, texts, toks, fam)
    hits, n_runs = load_hits(args.batch, fam)

    plot_margins(pairs)
    overlap = plot_overlap(sim, owner, toks, fam)
    plot_warm(warm)
    if hits is not None and len(hits):
        plot_stream(hits, n_runs)

    # summary by difference type
    summ = pairs.groupby("primary").agg(n_pairs=("margin", "size"), median_margin=("margin", "median"),
                                        median_max_cross=("max_cross", "median"))
    summ = summ.join(warm["type"].value_counts().rename("warm_cache_wrong"), how="outer")
    if hits is not None:
        for t in (0.85, 0.92):
            sub = hits[hits.threshold == t]
            summ = summ.join((sub["type"].value_counts() / n_runs).rename(f"stream_wrong_per_run_t{t}"), how="outer")
            summ = summ.join(sub.groupby("type")["right_entry_was_cached"].mean()
                             .rename(f"ranking_failure_share_t{t}"), how="outer")
    summ = summ.reindex([t for t in TYPE_ORDER if t in summ.index]).round(3)

    pairs.to_csv(OUT / "pair_types.csv", index=False)
    warm.sort_values("cos", ascending=False).to_csv(OUT / "warm_cache_errors.csv", index=False)
    overlap.to_csv(OUT / "overlap_stats.csv", index=False)
    summ.to_csv(OUT / "summary_by_type.csv")

    pd.set_option("display.width", 200)
    print("\n== cosine vs word overlap ==\n", overlap.to_string(index=False))
    print("\n== by difference type ==\n", summ.to_string())
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()