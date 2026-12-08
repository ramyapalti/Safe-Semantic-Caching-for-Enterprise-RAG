"""Plots for the judge experiments. Needs only the result files, no GPU and no model.

  python -m scripts.plot_judge --dir results/local/judge --spike results/local/spike/*.json --out results/local/plots
  python -m scripts.plot_judge --dir results/gcp_l4/judge --spike results/gcp_l4/spike/*.json --summary results/gcp_l4/judge/summary_Qwen_Qwen2.5-1.5B-Instruct.csv --out results/gcp_l4/plots

Figures (each is written only if its input exists):
  frontier.png      correct hits vs wrong hits: scorer alone vs scorer + judge, one line per judge run
  correct_at_cap.png  bars of correct hits at the 1/2/5% wrong-hit caps
  pyes_hist.png     P(Yes) for paraphrases vs look-alikes (spike files), with a Yes-rate-vs-tau panel
  precision.png     overview, one bar per run (summary csv; several csv files = several models)
  tradeoff.png      cost (latency, weights) vs quality (correct@2%, flips vs fp16), one point per run: the main comparison
  speed_memory.png  speed-up and memory saving vs hf fp16, plus p50/p95/p99
  agreement.png     decision flips, mean change in P(Yes), look-alikes newly accepted (unsafe direction)
  correct_by_precision.png  correct hits at the 1/2/5% caps per precision
  parity.png        --parity hf.json vllm.json: P(Yes) scatter and difference histogram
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
    """One line per run: colour = backend-quant, line style = model. Legend sits outside so it never hides a line."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    models = list(dict.fromkeys(k[0] for k in runs))
    kinds = list(dict.fromkeys(k[1].rsplit("-", 1)[0] for k in runs))
    styles = ["-", "--", ":", "-."]
    colour = {k: plt.cm.tab10(i % 10) for i, k in enumerate(kinds)}
    first = True
    for key, j in runs.items():
        g = j["grid"]
        if first:
            x, y = envelope([r for r in g if r["lo"] == r["hi"]])
            ax.step(100 * x, 100 * y, where="post", color="black", lw=2.5, label="scorer alone (no judge)", zorder=5)
            first = False
        x, y = envelope(g)
        ls = styles[models.index(key[0]) % len(styles)]
        ax.step(100 * x, 100 * y, where="post", color=colour[key[1].rsplit("-", 1)[0]], ls=ls, lw=1.6,
                label=f"{key[0].split('/')[-1]}  {key[1]}")
    for c in (1, 2, 5):
        ax.axvline(c, color="0.85", lw=0.8, zorder=0)
    ax.set_xlim(0, 8)
    ax.set_xlabel("wrong hits, % of all queries")
    ax.set_ylabel("correct hits, % of all queries")
    ax.set_title("Correct hits at each wrong-hit level (scorer + judge; in-sample best policy)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), title="black = scorer alone;\ncolour = precision, style = model",
              title_fontsize=7)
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


def load_summaries(paths):
    """Concatenate summary_<model>.csv files. Adds `model` (from the file name) and `label` (what the plots print)."""
    import pandas as pd
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df["model"] = Path(p).stem.replace("summary_", "").split("_", 1)[-1]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for c in df.columns:
        if c not in ("tag", "model", "gpu", "file"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    multi = df["model"].nunique() > 1
    df["label"] = [f"{m} {t}" if multi else t for m, t in zip(df["model"], df["tag"])]
    return df


def _bar(a, df, col, title, scale=1.0):
    x = np.arange(len(df))
    a.bar(x, df[col] * scale)
    a.set_xticks(x, df["label"], rotation=35, ha="right", fontsize=7)
    a.set_title(title, fontsize=10)


def precision(df, out):
    """Overview: one bar per run."""
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    _bar(ax[0, 0], df, "b1_p50_ms", "batch-1 latency p50 (ms)")
    _bar(ax[0, 1], df, "weights_mb", "weights (MB)")
    _bar(ax[0, 2], df, "auc", "judge AUC")
    _bar(ax[1, 0], df, "flips@0.5", "decisions flipped vs fp16 at tau 0.5 (%)", 100)
    _bar(ax[1, 1], df, "lookalike_yes_change", "look-alike Yes change vs fp16 (pts; + is unsafe)", 100)
    _bar(ax[1, 2], df, "correct@2%", "correct hits at 2% cap (%)", 100)
    fig.tight_layout()
    fig.savefig(out / "precision.png", dpi=150)
    plt.close(fig)


def _pareto(xs, ys):
    """Indices of points not beaten by another that is cheaper (smaller x) and at least as good (larger y)."""
    keep = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        if np.isnan(x) or np.isnan(y):
            continue
        if not any((xs[j] <= x and ys[j] >= y and (xs[j] < x or ys[j] > y)) for j in range(len(xs))
                   if not (np.isnan(xs[j]) or np.isnan(ys[j]))):
            keep.append(i)
    return sorted(keep, key=lambda i: xs[i])


def tradeoff(df, out):
    """The main comparison: cost (latency, weights memory) against quality (correct hits at 2% cap, agreement)."""
    panels = [("b1_p50_ms", "batch-1 latency p50 (ms)", "correct@2%", "correct hits at 2% cap (%)", 100),
              ("weights_mb", "weights (MB)", "correct@2%", "correct hits at 2% cap (%)", 100),
              ("b1_p50_ms", "batch-1 latency p50 (ms)", "flips@0.5", "decisions flipped vs fp16 at tau 0.5 (%; lower is better)", 100),
              ("weights_mb", "weights (MB)", "flips@0.5", "decisions flipped vs fp16 at tau 0.5 (%; lower is better)", 100)]
    models = list(dict.fromkeys(df["model"]))
    marks = dict(zip(models, "osD^vP*X"))
    kinds = list(dict.fromkeys(str(t).rsplit("-", 1)[0] for t in df["tag"]))     # backend-quant, e.g. hf-int8
    colour = {k: plt.cm.tab10(i % 10) for i, k in enumerate(kinds)}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for a, (xc, xl, yc, yl, sc) in zip(axes.ravel(), panels):
        xs, ys = df[xc].to_numpy(float), df[yc].to_numpy(float) * sc
        for i, row in df.reset_index(drop=True).iterrows():
            a.scatter(xs[i], ys[i], marker=marks[row["model"]], s=70,
                      color=colour[str(row["tag"]).rsplit("-", 1)[0]])
            a.annotate(str(row["tag"]).replace("-fp16", ""), (xs[i], ys[i]), fontsize=7, xytext=(4, 4),
                       textcoords="offset points")
        if "flips" not in yc:
            for m in models:                      # one trade-off line per model
                idx = np.where((df["model"] == m).to_numpy())[0]
                k = _pareto(xs[idx], ys[idx])
                a.plot(xs[idx][k], ys[idx][k], color="0.6", lw=1, ls="--", zorder=0)
        a.set_xlabel(xl)
        a.set_ylabel(yl)
        a.grid(alpha=0.25)
    handles = [plt.Line2D([], [], marker=marks[m], ls="", color="0.4", label=m) for m in models]
    handles += [plt.Line2D([], [], marker="o", ls="", color=colour[k], label=k) for k in kinds]
    axes[0, 0].legend(handles=handles, fontsize=7, loc="lower right")
    fig.suptitle("Cost vs quality per precision (dashed = best trade-off line per model; marker = model, colour = precision)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "tradeoff.png", dpi=150)
    plt.close(fig)


def speed_memory(df, out):
    """Speed-up and memory saving against the fp16 reference (first row per model with tag hf-none-fp16)."""
    rows = []
    for m, g in df.groupby("model", sort=False):
        ref = g[g["tag"] == "hf-none-fp16"]
        if ref.empty:
            continue
        r = ref.iloc[0]
        for _, x in g.iterrows():
            rows.append((x["label"], r["b1_p50_ms"] / x["b1_p50_ms"], r["weights_mb"] / x["weights_mb"],
                         x["b1_p50_ms"], x["b1_p95_ms"], x["b1_p99_ms"]))
    if not rows:
        return
    lab = [r[0] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].bar(x - 0.2, [r[1] for r in rows], 0.4, label="speed-up (batch-1 p50)")
    ax[0].bar(x + 0.2, [r[2] for r in rows], 0.4, label="memory saving (weights)")
    ax[0].axhline(1, color="0.3", lw=1)
    ax[0].set_xticks(x, lab, rotation=35, ha="right", fontsize=7)
    ax[0].set_ylabel("factor vs hf fp16 (1 = same, above 1 = better)")
    ax[0].set_title("Does quantization buy speed, memory, or both?")
    ax[0].legend(fontsize=8)
    w = 0.27
    for k, (name, i) in enumerate((("p50", 3), ("p95", 4), ("p99", 5))):
        ax[1].bar(x + (k - 1) * w, [r[i] for r in rows], w, label=name)
    ax[1].set_xticks(x, lab, rotation=35, ha="right", fontsize=7)
    ax[1].set_ylabel("batch-1 latency (ms)")
    ax[1].set_title("Latency tail: p50 / p95 / p99")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "speed_memory.png", dpi=150)
    plt.close(fig)


def agreement(df, out):
    """How far the quantized judge's decisions drift from fp16, and whether the drift is in the unsafe direction."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    x = np.arange(len(df))
    w = 0.27
    for k, t in enumerate(("0.5", "0.8", "0.9")):
        ax[0].bar(x + (k - 1) * w, df[f"flips@{t}"] * 100, w, label=f"tau {t}")
    ax[0].set_ylabel("% of pairs whose Yes/No decision changes vs fp16")
    ax[0].set_title("Decision flips")
    ax[0].legend(fontsize=8)
    _bar(ax[1], df, "mean_abs_dP", "mean |change in P(Yes)| vs fp16")
    ax[2].bar(x, df["lookalike_yes_change"] * 100, color=["tab:red" if v > 0 else "tab:green" for v in df["lookalike_yes_change"].fillna(0)])
    ax[2].axhline(0, color="0.3", lw=1)
    ax[2].set_title("Look-alikes newly accepted (pts at tau 0.5; red = unsafe)")
    for a in (ax[0], ax[2]):
        a.set_xticks(x, df["label"], rotation=35, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "agreement.png", dpi=150)
    plt.close(fig)


def correct_by_precision(df, out):
    """Does quantization cost any correct hits at the caps that matter?"""
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(df))
    w = 0.27
    for k, c in enumerate(("1%", "2%", "5%")):
        ax.bar(x + (k - 1) * w, df[f"correct@{c}"] * 100, w, label=f"wrong <= {c}")
    ax.set_xticks(x, df["label"], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("correct hits, % of all queries (scorer + judge)")
    ax.set_title("Correct hits at each cap, per precision (in-sample best policy)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "correct_by_precision.png", dpi=150)
    plt.close(fig)


def parity(a_file, b_file, out):
    """vLLM vs Hugging Face P(Yes) on the same pairs: points should sit on the diagonal."""
    a, b = (json.loads(Path(f).read_text(encoding="utf-8")) for f in (a_file, b_file))
    pa, pb = np.array([x["p_yes"] for x in a["pairs"]]), np.array([x["p_yes"] for x in b["pairs"]])
    same = np.array([x["same"] for x in a["pairs"]], bool)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    ax[0].scatter(pa[same], pb[same], s=12, label="paraphrase")
    ax[0].scatter(pa[~same], pb[~same], s=12, label="look-alike")
    ax[0].plot([0, 1], [0, 1], color="0.4", lw=1)
    ax[0].set_xlabel(a["info"]["tag"] + " P(Yes)")
    ax[0].set_ylabel(b["info"]["tag"] + " P(Yes)")
    ax[0].set_title("Same pairs, two backends")
    ax[0].legend(fontsize=8)
    ax[1].hist(pb - pa, bins=40)
    ax[1].axvline(0.02, color="r", ls="--")
    ax[1].axvline(-0.02, color="r", ls="--")
    ax[1].set_xlabel("P(Yes) difference (red = pass limit 0.02)")
    ax[1].set_title(f"max |diff| {np.abs(pb - pa).max():.4f}")
    fig.tight_layout()
    fig.savefig(out / "parity.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="folder with eval_judge result JSONs")
    ap.add_argument("--spike", nargs="*", default=[], help="judge_parity_spike run JSONs")
    ap.add_argument("--summary", nargs="*", default=[], help="one or more summary_<model>.csv from eval_judge_quant")
    ap.add_argument("--parity", nargs=2, metavar=("HF_JSON", "VLLM_JSON"), help="two spike run files, for parity.png")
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
        df = load_summaries(a.summary)
        for f in (precision, tradeoff, speed_memory, agreement, correct_by_precision):
            f(df, out)
    if a.parity:
        parity(*a.parity, out)
    print("wrote", sorted(p.name for p in out.glob("*.png")), "to", out)


if __name__ == "__main__":
    main()
