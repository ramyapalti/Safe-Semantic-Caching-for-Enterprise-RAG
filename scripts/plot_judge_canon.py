"""Plots for scripts/eval_judge_canon.py results (no GPU).  python -m scripts.plot_judge_canon --dir results/local149/judge_canon
Writes <dir>/plots/judge_canon.png: for each cap (1/2/5% wrong hits) and each shortlisted scorer, held-out correct % of the scorer
alone (grey) and with each judge run (one bar per model / precision). Newest run per (model, precision)."""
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
    runs = {}
    for f in sorted(d.glob("*_canon.json")):
        j = json.loads(f.read_text())
        runs[(j["judge"]["model"].split("/")[-1], j["judge"]["tag"])] = j
    if not runs:
        raise SystemExit(f"no *_canon.json in {d}")
    keys = sorted(runs)
    scorers = list(next(iter(runs.values()))["scorers"])
    out = d / "plots"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(6 * 3, 5.2), sharey=True)
    cm = plt.cm.tab20(np.linspace(0, 1, max(len(keys), 2)))
    for c, cap in enumerate(CAPS):
        w = 0.8 / (len(keys) + 1)
        x0 = np.arange(len(scorers))
        alone = [100 * next(iter(runs.values()))["scorers"][s]["scorer_alone"]["held_out"][cap]["correct"] for s in scorers]
        ax[c].bar(x0, alone, w, color="0.6", label="scorer alone")
        for k, key in enumerate(keys):
            v = [100 * runs[key]["scorers"][s]["scorer_plus_judge"]["held_out"][cap]["correct"] for s in scorers]
            wr = [100 * runs[key]["scorers"][s]["scorer_plus_judge"]["held_out"][cap]["wrong"] for s in scorers]
            ax[c].bar(x0 + (k + 1) * w, v, w, color=cm[k], label=f"+ judge {key[0]} {key[1]}")
            for xx, vv, ww in zip(x0 + (k + 1) * w, v, wr):
                ax[c].text(xx, vv + 0.5, f"{ww:.1f}", ha="center", fontsize=6)
        ax[c].set_xticks(x0 + 0.4 - w / 2, scorers, rotation=15, fontsize=8)
        ax[c].set_title(f"wrong-hit cap {int(float(cap) * 100)}%")
        ax[c].grid(axis="y", alpha=0.25)
    ax[0].set_ylabel("held-out correct hits, % of all queries")
    ax[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Judge on top of the shortlisted scorers (canonical cache, 311 paraphrase queries). Small numbers = held-out wrong-hit %, which can exceed the cap", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "judge_canon.png", dpi=150)
    print("wrote", out / "judge_canon.png")


if __name__ == "__main__":
    main()
