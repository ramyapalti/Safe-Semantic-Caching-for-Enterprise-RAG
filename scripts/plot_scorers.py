"""Plots for scripts/eval_scorers_canon.py (no GPU, no model).
  python -m scripts.plot_scorers --dir results/local149/scorers_canon
Writes to <dir>/plots: scorers_bars.png (held-out correct % at 1/2/5% wrong-hit caps, in-sample as black ticks),
scorers_frontier.png (correct vs wrong rate as the threshold moves), scorers_cosine.png (cosine of a paraphrase to its own
canonical question vs look-alike canonicals vs the hardest other one: why cosine alone is hard)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CAPS = ["0.01", "0.02", "0.05"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    j = json.loads((d / "summary.json").read_text())
    S = j["scorers"]
    out = d / "plots"
    out.mkdir(exist_ok=True)
    names = sorted(S, key=lambda n: -S[n]["held_out"]["0.05"]["correct"])
    first = next(iter(S.values()))
    k = first.get("top_k", j.get("top_k", 5))
    recall = first.get("recall", first.get("recall_at_5"))     # older summaries only have recall_at_5

    fig, ax = plt.subplots(figsize=(13, 5.5))
    w = 0.26
    cols = ["#9ecae1", "#4292c6", "#08519c"]
    for k, c in enumerate(CAPS):
        x = np.arange(len(names)) + (k - 1) * w
        ax.bar(x, [100 * S[n]["held_out"][c]["correct"] for n in names], w, color=cols[k], label=f"cap {int(float(c)*100)}% wrong hits")
        ax.scatter(x, [100 * S[n]["in_sample"][c]["correct"] for n in names], marker="_", s=120, color="black", zorder=3,
                   label="in-sample (optimistic)" if k == 0 else None)
    ax.axhline(100 * recall, color="gray", ls="--", lw=1)
    ax.text(len(names) - 0.5, 100 * recall + 1, f"top-{k} candidates contain the right question: {100*recall:.0f}%", ha="right", fontsize=8, color="gray")
    ax.set_xticks(np.arange(len(names)), names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("correct hits, % of all queries")
    ax.set_title(f"Scorers before the judge: cache = {j['cache']} canonical questions, {j['queries']} paraphrase queries (held-out thresholds)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.93))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "scorers_bars.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    top = names[:6]
    for n in names:
        cv = np.array(S[n]["curve"])
        cv = cv[cv[:, 0] <= 0.10]
        ax.plot(100 * cv[:, 0], 100 * cv[:, 1], lw=2.2 if n in top else 0.8, alpha=1 if n in top else 0.45, label=n if n in top else None)
    for c in (0.01, 0.02, 0.05):
        ax.axvline(100 * c, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("wrong hits, % of all queries")
    ax.set_ylabel("correct hits, % of all queries")
    ax.set_title("Correct vs wrong rate as the threshold moves (in-sample; 6 best scorers highlighted)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "scorers_frontier.png", dpi=150)
    plt.close(fig)

    cs = j["cosine"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0.3, 1.0, 36)
    for key, col, lab in (("own_canonical", "tab:green", "own canonical question (should hit)"),
                          ("lookalike_canonicals", "tab:red", "look-alike canonical questions (must not hit)"),
                          ("hardest_other_canonical", "tab:gray", "hardest unrelated canonical per query")):
        ax.hist(cs[key], bins, alpha=0.5, color=col, density=True, label=lab)
    ax.set_xlabel("cosine similarity (BGE-M3)")
    ax.set_ylabel("density")
    ax.set_title("Where a paraphrase sits relative to the cache's questions")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "scorers_cosine.png", dpi=150)
    plt.close(fig)
    print("wrote", sorted(p.name for p in out.glob("*.png")), "to", out)


if __name__ == "__main__":
    main()
