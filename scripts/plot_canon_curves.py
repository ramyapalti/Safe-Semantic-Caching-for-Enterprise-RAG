"""Correct hit rate vs wrong hit rate for the scorer alone, the judge alone and scorer + judge (as blend and as band), one panel per model. Reads summary/heldout.csv (run canon_heldout first).
Held-out numbers; for every wrong-hit cap the setting is the best one picked on other look-alike families. Settings are not shown on the plot.
  python -m scripts.plot_canon_curves --dir results/gcp_l4_149/judge_canon --tags vllm-none-fp16 vllm-fp8-fp16
Writes plots/ (or plots_quant/ with --group quant) curves_<tag>.png (one panel per model) and curves_all_<tag>.png (all models on one axes)."""
import argparse, csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from scripts.eval_canon_variants import size_b
from scripts.gate3_common import plots_dir, summary_dir

STYLE = {"scorer": ("black", "x", "--", "scorer alone (cosine+slots)"), "judge": ("#7f7f7f", "o", ":", "judge alone"),
         "blend": ("#d62728", "s", "-", "scorer + judge, blend"), "band": ("#1f77b4", "^", "-.", "scorer + judge, band")}
MCOL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf", "#e377c2", "#7f7f7f"]


def load(d, group="main"):
    f = summary_dir(d, group, create=False) / "heldout.csv"
    if not f.exists(): return []
    return [dict(r, cap=float(r["cap"]), correct=float(r["correct"]), wrong=float(r["wrong"]), calls=float(r["calls"])) for r in csv.DictReader(open(f))]


def axes_fmt(a, ylo=0, yhi=95):
    a.set_ylim(ylo, yhi); a.yaxis.set_major_locator(MultipleLocator(5)); a.yaxis.set_minor_locator(MultipleLocator(1))
    a.grid(which="major", alpha=0.4); a.grid(which="minor", axis="y", alpha=0.12)
    a.tick_params(axis="y", labelleft=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--tags", nargs="+", default=None); ap.add_argument("--group", default="main", choices=["main", "quant"])
    a = ap.parse_args(); rows = load(a.dir, a.group); out = plots_dir(a.dir, a.group)
    if not rows: print(f"no {a.group} runs, nothing to plot"); return
    for tag in (a.tags or sorted({r["tag"] for r in rows})):
        R = [r for r in rows if r["tag"] == tag]
        models = sorted({r["model"] for r in R}, key=lambda m: (size_b(m), m))
        caps = sorted({r["cap"] for r in R})
        def y(m, meth): return [next(r["correct"] for r in R if r["model"] == m and r["method"] == meth and r["cap"] == c) for c in caps]
        fig, ax = plt.subplots(1, len(models), figsize=(5.2 * len(models), 8), sharey=True)
        for a_, m in zip(np.atleast_1d(ax), models):
            for meth, (col, mk, ls, lab) in STYLE.items():
                a_.plot(caps, y(m, meth), color=col, marker=mk, ms=4, ls=ls, lw=1.8, label=lab)
            a_.set_title(m); a_.set_xticks(caps); a_.set_xticklabels([f"{c:g}" for c in caps], fontsize=8)
            a_.set_xlabel("allowed wrong hits (cap), % of all queries"); axes_fmt(a_)
        np.atleast_1d(ax)[0].set_ylabel("correct hits, % of all queries (held-out)")
        h, l = np.atleast_1d(ax)[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, fontsize=10, bbox_to_anchor=(0.5, 0.0))
        fig.suptitle(f"Correct hits at each wrong-hit cap: scorer, judge, scorer + judge as blend and as band (judge setting {tag}; best setting per model and cap, held-out)", fontsize=11)
        fig.tight_layout(rect=(0, 0.05, 1, 0.96)); fig.savefig(out / f"curves_{tag}.png", dpi=150); plt.close(fig)
        fig, a_ = plt.subplots(figsize=(11, 9))
        for k, m in enumerate(models):
            for meth, (col, mk, ls, lab) in STYLE.items():
                if meth == "scorer": continue
                a_.plot(caps, y(m, meth), color=MCOL[k], marker=mk, ms=4, ls=ls, lw=1.7)
        a_.plot(caps, y(models[0], "scorer"), color="black", ls="--", marker="x", lw=2)
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], color=MCOL[k], lw=2, label=m) for k, m in enumerate(models)]
        hs += [Line2D([], [], color="gray", ls=STYLE[k][2], marker=STYLE[k][1], label=STYLE[k][3]) for k in ("judge", "blend", "band")]
        hs += [Line2D([], [], color="black", ls="--", marker="x", label=STYLE["scorer"][3])]
        a_.legend(handles=hs, loc="lower right", fontsize=8, ncol=2); a_.set_xticks(caps); a_.set_xticklabels([f"{c:g}" for c in caps])
        a_.set_xlabel("allowed wrong hits (cap), % of all queries"); a_.set_ylabel("correct hits, % of all queries (held-out)"); axes_fmt(a_)
        a_.set_title(f"All models: scorer, judge, scorer + judge as blend and as band\n(judge setting {tag}; colour = model, line style = method)", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"curves_all_{tag}.png", dpi=150); plt.close(fig)
    print("wrote curves_* to", out)


if __name__ == "__main__":
    main()
