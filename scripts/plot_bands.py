"""Plots for scripts/eval_judge_bands.py results. No GPU or model needed.

  python -m scripts.plot_bands --dir results/gcp_h200/bands --out results/gcp_h200/bands/plots
Reads the newest *_bands.json of every (model, precision) in --dir. Figures:
  bands_size.png       judge vs cosine in each cosine band, by model size (one line per precision): AUC and TPR@5% FPR
  bands_precision.png  change in AUC and TPR@5% FPR against the reference precision (hf-none-fp16), per band and model:
                       does quantization hurt more in the hard (high-cosine) band?
  bands_scores.png     P(Yes) of paraphrases / look-alikes / other per band, for the reference precision of each model
  bands_cosine.png     where paraphrases and look-alikes sit on the cosine axis, with the band edges (why that threshold)
TPR@5% FPR = share of paraphrases accepted when at most 5% of look-alikes are accepted (per class, not % of queries).
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REF = "hf-none-fp16"
CATS = ["paraphrase", "look-alike", "other"]
COLS = ["tab:green", "tab:red", "tab:gray"]


def size_b(model):
    m = re.search(r"(\d+(?:\.\d+)?)\s*B", model)
    return float(m.group(1)) if m else 0.0


def load(folder):
    runs = {}
    for f in sorted(Path(folder).glob("*_bands.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        runs[(j["judge"]["model"], j["judge"]["tag"])] = j
    return runs


def err(m, key, ci):
    v, c = m[key], m[ci]
    return [[max(v - c[0], 0)], [max(c[1] - v, 0)]] if c[0] is not None and v == v else None


def size_plot(runs, out):
    models = sorted({m for m, _ in runs}, key=size_b)
    tags = sorted({t for _, t in runs}, key=lambda t: (t != REF, t))
    names = next(iter(runs.values()))["band_names"]
    fig, ax = plt.subplots(2, len(names), figsize=(5.2 * len(names), 8.4), squeeze=False)
    cmap = {t: plt.cm.tab10(i % 10) for i, t in enumerate(tags)}
    for r, (key, ci, title) in enumerate((("auc_vs_lookalike", "auc_vs_lookalike_ci", "AUC: paraphrase vs look-alike"),
                                           ("tpr_at_fpr5", "tpr_at_fpr5_ci", "TPR at 5% false accept"))):
        for c, band in enumerate(names):
            a = ax[r, c]
            x0 = np.arange(len(models))
            for k, t in enumerate(tags):
                xs, ys, es = [], [], []
                for xi, m in enumerate(models):
                    if (m, t) in runs:
                        mt = runs[(m, t)]["metrics"][band]["judge"]
                        xs.append(xi + (k - len(tags) / 2) * 0.06)
                        ys.append(mt[key])
                        es.append(err(mt, key, ci))
                if xs:
                    lo = [e[0][0] if e else 0 for e in es]
                    hi = [e[1][0] if e else 0 for e in es]
                    a.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=4, lw=1.2, capsize=2, color=cmap[t], label=t)
            cos = [runs[(m, t)]["metrics"][band]["cosine"][key] for m in models for t in tags if (m, t) in runs][:1]
            if cos:
                a.axhline(cos[0], color="black", ls="--", lw=1.2, label="plain cosine")
            a.set_xticks(x0, [m.split("/")[-1] for m in models], rotation=20, fontsize=8)
            a.set_title(f"{band}\\n{title}" if False else f"{band}   |   {title}", fontsize=9)
            a.set_ylim(0, 1.02)
            a.grid(alpha=0.25)
    ax[0, 0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Judge quality by cosine band and model size (dashed = plain cosine in the same band; whiskers = 95% bootstrap)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "bands_size.png", dpi=150)
    plt.close(fig)


def precision_plot(runs, out):
    models = sorted({m for m, _ in runs}, key=size_b)
    tags = [t for t in sorted({t for _, t in runs}) if t != REF]
    names = next(iter(runs.values()))["band_names"]
    if not tags:
        return
    fig, ax = plt.subplots(2, len(names), figsize=(5.2 * len(names), 7.2), squeeze=False, sharey="row")
    for r, (key, title) in enumerate((("auc_vs_lookalike", "change in AUC vs fp16"), ("tpr_at_fpr5", "change in TPR@5%FPR vs fp16"))):
        for c, band in enumerate(names):
            a = ax[r, c]
            w = 0.8 / len(tags)
            for k, t in enumerate(tags):
                d = []
                for m in models:
                    if (m, t) in runs and (m, REF) in runs:
                        d.append(runs[(m, t)]["metrics"][band]["judge"][key] - runs[(m, REF)]["metrics"][band]["judge"][key])
                    else:
                        d.append(np.nan)
                a.bar(np.arange(len(models)) + k * w, d, w, label=t)
            a.axhline(0, color="black", lw=1)
            a.set_xticks(np.arange(len(models)) + 0.4 - w / 2, [m.split("/")[-1] for m in models], rotation=20, fontsize=8)
            a.set_title(f"{band}   |   {title}", fontsize=9)
            a.grid(axis="y", alpha=0.25)
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Does quantization hurt more in the hard (high-cosine) band? (below 0 = worse than fp16; single sample, noise about +-0.03)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "bands_precision.png", dpi=150)
    plt.close(fig)


def scores_plot(runs, out):
    models = sorted({m for m, t in runs if t == REF}, key=size_b)
    if not models:
        return
    names = next(iter(runs.values()))["band_names"]
    fig, ax = plt.subplots(len(names), len(models), figsize=(3.6 * len(models), 3.4 * len(names)), squeeze=False, sharey=True)
    for c, m in enumerate(models):
        pairs = runs[(m, REF)]["pairs"]
        for r, band in enumerate(names):
            a = ax[r, c]
            data = [[p["p_yes"] for p in pairs if p["band"] == r and p["cat"] == k] for k in range(3)]
            bp = a.boxplot([d if d else [np.nan] for d in data], patch_artist=True, widths=0.6, showfliers=False)
            for patch, col in zip(bp["boxes"], COLS):
                patch.set_facecolor(col)
                patch.set_alpha(0.6)
            a.set_xticks([1, 2, 3], ["paraphrase", "look-alike", "other"], fontsize=7)
            a.set_title(f"{m.split('/')[-1]}\\n{band}", fontsize=8)
            a.set_ylim(-0.02, 1.02)
            a.axhline(0.5, color="0.7", lw=0.8, ls=":")
    ax[0, 0].set_ylabel("judge P(Yes)")
    fig.suptitle(f"Judge P(Yes) by class and band ({REF})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "bands_scores.png", dpi=150)
    plt.close(fig)


def cosine_plot(runs, out):
    j = next(iter(runs.values()))
    cos = np.array([p["cos"] for p in j["pairs"]])
    cat = np.array([p["cat"] for p in j["pairs"]])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.linspace(0.3, 1.0, 36)
    for k, (c, col) in enumerate(zip(CATS[:2], COLS[:2])):
        ax.hist(cos[cat == k], bins, alpha=0.55, color=col, label=f"{c} (sampled pairs)")
    for e in j["edges"]:
        ax.axvline(e, color="black", ls="--")
        ax.text(e, ax.get_ylim()[1] * 0.95, f" edge {e:.2f}", fontsize=8, va="top")
    ax.set_xlabel("plain cosine similarity (BGE-M3)")
    ax.set_ylabel("sampled pairs (equal cap per band and class)")
    ax.set_title("Where paraphrases and look-alikes sit on the cosine axis; dashed = band edge")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "bands_cosine.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with *_bands.json")
    ap.add_argument("--out", help="default: <dir>/plots")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.dir) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    runs = load(a.dir)
    if not runs:
        raise SystemExit(f"no *_bands.json in {a.dir}")
    for f in (size_plot, precision_plot, scores_plot, cosine_plot):
        f(runs, out)
    print("wrote", sorted(p.name for p in out.glob("bands_*.png")), "to", out)


if __name__ == "__main__":
    main()
