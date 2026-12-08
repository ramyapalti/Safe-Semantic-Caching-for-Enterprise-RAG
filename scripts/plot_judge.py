"""Plots for the judge experiments. Needs only the result files, no GPU and no model.

  python -m scripts.plot_judge --dir results/local/judge --spike results/local/spike/*.json --out results/local/plots
  python -m scripts.plot_judge --dir results/gcp_l4/judge --spike results/gcp_l4/spike/*.json --summary results/gcp_l4/judge/summary_Qwen_Qwen2.5-1.5B-Instruct.csv --out results/gcp_l4/plots

Figures (each is written only if its input exists):
  frontier.png      correct hits vs wrong hits: scorer alone vs scorer + judge, one line per judge run
  correct_at_cap.png  bars of correct hits at the 1/2/5% wrong-hit caps
  pyes_hist.png     P(Yes) for paraphrases vs look-alikes (spike files), with a Yes-rate-vs-tau panel
  precision.png     per precision: agreement with fp16, correct@cap, batch-1 latency, weights (summary csv)
Per directory only the newest result JSON of each (model, tag) is used.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CAPS = ("0.01", "0.02", "0.05")


def newest_runs(d):
    runs = {}
    for f in sorted(Path(d).glob("2*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        if "grid" in j:
            runs[(j["judge"]["model"], j["judge"]["tag"])] = j
    return runs


def label(key):
    return f"{key[0].split('/')[-1]} {key[1]}"


def envelope(rows):
    """Best correct for each wrong-hit level (never decreasing in wrong)."""
    pts = sorted({(r["wrong"], r["correct"]) for r in rows})
    xs, ys, best = [], [], 0.0
    for w, c in pts:
        if c > best:
            best = c
            xs.append(w)
            ys.append(c)
    return np.array(xs), np.array(ys)


def frontier(runs, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    first = True
    for key, j in runs.items():
        g = j["grid"]
        if first:
            x, y = envelope([r for r in g if r["lo"] == r["hi"]])
            ax.step(100 * x, 100 * y, where="post", color="0.4", ls="--", label="scorer alone")
            first = False
        x, y = envelope(g)
        ax.step(100 * x, 100 * y, where="post", label=f"scorer + judge: {label(key)}")
    for c in (1, 2, 5):
        ax.axvline(c, color="0.85", lw=0.8)
    ax.set_xlim(0, 8)
    ax.set_xlabel("wrong hits, % of all queries")
    ax.set_ylabel("correct hits, % of all queries")
    ax.set_title("Correct hits at each wrong-hit level (in-sample best policy)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "frontier.png", dpi=150)
    plt.close(fig)


def correct_at_cap(runs, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = ["scorer alone"] + [label(k) for k in runs]
    first = next(iter(runs.values()))["best"]
    vals = [[100 * first[c]["scorer_alone"]["correct"] if first[c]["scorer_alone"] else 0 for c in CAPS]]
    vals += [[100 * (j["best"][c]["scorer_plus_judge"] or {"correct": 0})["correct"] for c in CAPS] for j in runs.values()]
    w = 0.8 / len(names)
    for i, (n, v) in enumerate(zip(names, vals)):
        ax.bar(np.arange(3) + i * w, v, w, label=n)
    ax.set_xticks(np.arange(3) + 0.4 - w / 2, ["wrong <= 1%", "wrong <= 2%", "wrong <= 5%"])
    ax.set_ylabel("correct hits, % of all queries")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "correct_at_cap.png", dpi=150)
    plt.close(fig)


def pyes(files, out):
    data = {}
    for f in files:
        j = json.loads(Path(f).read_text(encoding="utf-8"))
        data[f"{j['info']['model'].split('/')[-1]} {j['info']['tag']}"] = j["pairs"]
    fig, axes = plt.subplots(2, len(data), figsize=(4.2 * len(data), 6), squeeze=False)
    taus = np.linspace(0.01, 0.99, 99)
    for k, (name, pairs) in enumerate(data.items()):
        same = np.array([p["p_yes"] for p in pairs if p["same"]])
        look = np.array([p["p_yes"] for p in pairs if not p["same"]])
        bins = np.linspace(0, 1, 26)
        axes[0, k].hist(same, bins, alpha=0.6, label="paraphrase")
        axes[0, k].hist(look, bins, alpha=0.6, label="look-alike")
        axes[0, k].set_title(name, fontsize=9)
        axes[0, k].set_xlabel("P(Yes)")
        axes[0, k].legend(fontsize=8)
        axes[1, k].plot(taus, [(same >= t).mean() * 100 for t in taus], label="paraphrase kept (want high)")
        axes[1, k].plot(taus, [(look >= t).mean() * 100 for t in taus], label="look-alike accepted (want ~0)")
        axes[1, k].set_xlabel("threshold tau")
        axes[1, k].set_ylabel("% saying Yes")
        axes[1, k].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "pyes_hist.png", dpi=150)
    plt.close(fig)


def precision(csv, out):
    import pandas as pd
    df = pd.read_csv(csv)
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    x = np.arange(len(df))
    def bar(a, col, title, scale=1.0):
        a.bar(x, df[col].astype(float) * scale)
        a.set_xticks(x, df["tag"], rotation=30, ha="right", fontsize=8)
        a.set_title(title, fontsize=10)
    bar(ax[0, 0], "b1_p50_ms", "batch-1 latency p50 (ms)")
    bar(ax[0, 1], "weights_mb", "weights (MB)")
    bar(ax[0, 2], "auc", "judge AUC")
    bar(ax[1, 0], "flips@0.5", "decisions that flip vs fp16 at tau 0.5 (%)", 100)
    bar(ax[1, 1], "lookalike_yes_change", "look-alike Yes change vs fp16 (pts, + is unsafe)", 100)
    bar(ax[1, 2], "correct@2%", "correct hits at 2% cap (%)", 100)
    fig.tight_layout()
    fig.savefig(out / "precision.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="folder with eval_judge result JSONs")
    ap.add_argument("--spike", nargs="*", default=[], help="judge_parity_spike run JSONs")
    ap.add_argument("--summary", help="summary_<model>.csv from eval_judge_quant")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.dir:
        runs = newest_runs(a.dir)
        if runs:
            frontier(runs, out)
            correct_at_cap(runs, out)
    if a.spike:
        pyes(a.spike, out)
    if a.summary:
        precision(a.summary, out)
    print("wrote", sorted(p.name for p in out.glob("*.png")), "to", out)


if __name__ == "__main__":
    main()
