"""Scorer families with and without the judge (warm cache, canonical protocol, held-out).

One panel per wrong-hit cap. For every scorer family: correct hits of the scorer alone and of scorer + judge (the best
blend or band setting, picked on the training families). The dashed line is the judge alone (best of the top-k by P(Yes)).
Reads one or more heldout.csv files written by `canon_heldout --out` (they carry scorer and top_k columns).

  python -m scripts.plot_families_judge --csv results/h200_149/warm/w2_families_judge/heldout.csv \\
      --model Qwen3-4B --tag vllm-none-fp16 --out results/h200_149/warm/w2_families_judge/families_judge.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# reference palette (dataviz skill): categorical slots 1 and 2, text and grid inks; light surface
SERIES = {"scorer": ("scorer alone", "#257de0"), "scorer+judge": ("scorer + judge", "#f47230")}
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--model", default="Qwen3-4B")
    ap.add_argument("--tag", default="vllm-none-fp16")
    ap.add_argument("--caps", nargs="+", type=float, default=[1.0, 2.0, 5.0], help="wrong-hit caps in %%")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(f) for f in a.csv], ignore_index=True)
    df = df[(df.model == a.model) & (df.tag == a.tag) & df.cap.isin(a.caps)]
    if df.empty:
        raise SystemExit(f"no rows for model {a.model}, tag {a.tag}, caps {a.caps}")
    many_k = df.top_k.nunique() > 1
    df["label"] = df.scorer + (" (top-" + df.top_k.astype(str) + ")" if many_k else "")
    # order families by scorer + judge at the middle cap, best first
    mid = a.caps[len(a.caps) // 2]
    order = (df[(df.method == "scorer+judge") & (df.cap == mid)].sort_values("correct", ascending=False).label.tolist())

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
    fig, axes = plt.subplots(1, len(a.caps), figsize=(4.2 * len(a.caps) + 1, 4.8), sharey=True, facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    w = 0.38
    for ax, cap in zip(axes, a.caps):
        d = df[df.cap == cap]
        x = np.arange(len(order))
        for k, (method, (name, color)) in enumerate(SERIES.items()):
            vals = [d[(d.label == lab) & (d.method == method)].correct.iloc[0] for lab in order]
            bars = ax.bar(x + (k - 0.5) * w, vals, w, color=color, edgecolor=SURFACE, linewidth=2, label=name, zorder=2)
            for b, v in zip(bars, vals):               # relief rule: every bar carries its value
                ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=TEXT)
        judge = d[d.method == "judge"].correct
        title = f"at most {cap:g}% wrong hits"
        if len(judge):
            ax.axhline(judge.iloc[0], color=TEXT2, ls="--", lw=1.2, zorder=1, label="judge alone (best of top-k by P(Yes))")
            title += f"\njudge alone: {judge.iloc[0]:.0f}%"
        ax.set_title(title, color=TEXT, fontsize=12)
        ax.set_xticks(x, order, rotation=30, ha="right")
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("correct hits, % of all queries (held-out)")
    k_note = "" if many_k else f", dense top-{int(df.top_k.iloc[0])} candidates"
    fig.suptitle(f"Scorer families with and without the judge ({a.model}, {a.tag}{k_note})", color=TEXT, fontsize=13)
    axes[0].legend(loc="upper left", frameon=False)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor=SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
