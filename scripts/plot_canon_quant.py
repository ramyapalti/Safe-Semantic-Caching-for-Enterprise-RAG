"""Performance against quantization / precision: held-out correct hits of scorer + judge at three caps, and the judge's AUC (same question vs look-alike).
One line per model; x = judge setting (backend, quantization). Reads summary/heldout.csv and the *_canon.json run files.
  python -m scripts.plot_canon_quant --dir results/gcp_l4_149/judge_canon
Writes plots/quant.png and summary/quant.csv. Y axes are zoomed to the data with fine ticks."""
import argparse, csv, json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from scripts.eval_canon_variants import size_b
from scripts.gate3_common import group_of, plots_dir, summary_dir
from scripts.plot_canon_curves import MCOL, load

TAGS = ["hf-none-fp16", "hf-int8-fp16", "hf-nf4-fp16", "vllm-none-fp16", "vllm-fp8-fp16", "vllm-awq-fp16", "vllm-gptq-fp16"]
LAB = {"hf-none-fp16": "HF fp16", "hf-int8-fp16": "HF int8", "hf-nf4-fp16": "HF nf4", "vllm-none-fp16": "vLLM fp16", "vllm-fp8-fp16": "vLLM fp8", "vllm-awq-fp16": "vLLM AWQ", "vllm-gptq-fp16": "vLLM GPTQ"}


def fine_ticks(ax, vals):
    lo, hi = np.nanmin(vals), np.nanmax(vals); span = max(hi - lo, 1e-6)
    step = next(s for s in (0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1, 2, 5, 10) if span / s <= 12)
    ax.set_ylim(np.floor((lo - 0.5 * step) / step) * step, np.ceil((hi + 0.5 * step) / step) * step)
    ax.yaxis.set_major_locator(MultipleLocator(step)); ax.yaxis.set_minor_locator(MultipleLocator(step / 5))
    ax.grid(which="major", alpha=0.4); ax.grid(which="minor", axis="y", alpha=0.12)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--caps", type=float, nargs="+", default=[1, 2, 5]); ap.add_argument("--group", default="main", choices=["main", "quant"])
    a = ap.parse_args(); d = Path(a.dir); out = summary_dir(d, a.group); rows = load(a.dir, a.group)
    if not rows: print(f"no {a.group} runs, nothing to plot"); return
    auc = {}
    for f in sorted(d.glob("*_canon.json")):  # latest run per model/tag wins
        j = json.load(open(f))
        if group_of(j["judge"]["tag"]) != a.group: continue
        auc[(j["judge"]["model"].split("/")[-1], j["judge"]["tag"])] = j["quality"]["auc_judge_vs_lookalike"]
    R = [r for r in rows if r["method"] == "scorer+judge"]
    models = sorted({r["model"] for r in R}, key=lambda m: (size_b(m), m)); tags = [t for t in TAGS if any(r["tag"] == t for r in R)]
    fig, ax = plt.subplots(2, 2, figsize=(14, 11)); ax = ax.ravel(); table = []
    for p, cap in enumerate(a.caps + [None]):
        allv = []
        for k, m in enumerate(models):
            ys = [next((r["correct"] for r in R if r["model"] == m and r["tag"] == t and r["cap"] == cap), np.nan) if cap else auc.get((m, t), np.nan) for t in tags]
            allv += ys; ax[p].plot(range(len(tags)), ys, color=MCOL[k], lw=1.8, label=m)
            for i, t in enumerate(tags):  # marker = the policy the best-of-both pick chose (blend / band / mixed over the 5 folds)
                fam = next((r["family"] for r in R if r["model"] == m and r["tag"] == t and r["cap"] == cap), "") if cap else ""
                mk = "o" if not cap else "s" if fam == "blend" else "^" if fam == "band" else "D"
                ax[p].plot([i], [ys[i]], marker=mk, ms=8, color=MCOL[k], ls="")
            for t, v in zip(tags, ys): table.append(dict(model=m, tag=t, metric=f"correct@{cap:g}%" if cap else "auc_vs_lookalike", value=v))
        ax[p].set_xticks(range(len(tags))); ax[p].set_xticklabels([LAB.get(t, t) for t in tags], fontsize=9)
        ax[p].set_title(f"scorer + judge (best of blend and band), correct hits at {cap:g}% wrong cap (held-out)" if cap else "judge AUC, same question vs look-alike", fontsize=10)
        ax[p].set_ylabel("correct hits, % of all queries" if cap else "AUC"); fine_ticks(ax[p], allv)
    from matplotlib.lines import Line2D
    h, l = ax[0].get_legend_handles_labels()
    h += [Line2D([], [], color="gray", marker=mk, ls="", label=lb) for mk, lb in (("s", "policy picked: blend"), ("^", "policy picked: band"), ("D", "policy picked: mixed over folds"))]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=9)
    fig.suptitle("Effect of quantization / precision on judge performance (one line per model; marker = blend or band, the policy picked for that point)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96)); fig.savefig(plots_dir(d, a.group) / "quant.png", dpi=150)
    with open(out / "quant.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "tag", "metric", "value"]); w.writeheader(); w.writerows(table)
    print("wrote", plots_dir(d, a.group) / "quant.png")


if __name__ == "__main__":
    main()
