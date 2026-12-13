"""Judge latency and time to first token (TTFT) per model and precision, from the *_canon.json run files (GPU runs; L4 numbers, not comparable with H200).
The judge reads the next-token logits after one forward pass over the prompt and generates nothing else, so TTFT = the batch-1 call latency.
  python -m scripts.plot_canon_latency --dir results/gcp_l4_149/judge_canon
Writes plots/latency.png (batch-1 and batch-5 call latency p50 with p95/p99, per model and precision) and plots/ttft.png (TTFT against model size), summary/latency.csv."""
import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter
from scripts.eval_canon_variants import size_b
from scripts.gate3_common import group_of, plots_dir, summary_dir
from scripts.plot_canon_quant import LAB, TAGS

COL = {"hf-none-fp16": "#1f77b4", "hf-int8-fp16": "#ff7f0e", "hf-nf4-fp16": "#2ca02c", "vllm-none-fp16": "#9467bd", "vllm-fp8-fp16": "#d62728", "vllm-awq-fp16": "#8c564b", "vllm-gptq-fp16": "#e377c2"}
TICKS = [1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 2000]


def logaxis(a, lo, hi):
    a.set_yscale("log"); a.set_ylim(lo, hi); a.yaxis.set_major_locator(FixedLocator([t for t in TICKS if lo <= t <= hi]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a.yaxis.set_minor_locator(FixedLocator([])); a.grid(which="major", alpha=0.4)


def span(runs, key, hi):
    v = [r[f'{key}_p50'] for r in runs.values()] + [r[hi] for r in runs.values()]
    return min(v) * 0.6, max(v) * 1.8


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--group", default="main", choices=["main", "quant"])
    a = ap.parse_args(); d = Path(a.dir); out = summary_dir(d, a.group); runs = {}
    for f in sorted(d.glob("*_canon.json")):
        j = json.load(open(f)); L = j["latency"]
        if group_of(j["judge"]["tag"]) != a.group: continue
        runs[(j["judge"]["model"].split("/")[-1], j["judge"]["tag"])] = dict(
            b1_p50=L["batch1_p50_ms"], b1_p95=L["batch1_p95_ms"], b1_p99=L.get("batch1_p99_ms", L["batch1_p95_ms"]), b5_p50=L["batch5_p50_ms"], b5_p95=L["batch5_p95_ms"], gpu=j["runtime"]["gpu_name"])
    if not runs: print(f"no {a.group} runs, nothing to plot"); return
    models = sorted({m for m, _ in runs}, key=lambda m: (size_b(m), m)); tags = [t for t in TAGS if any(k[1] == t for k in runs)]
    with open(out / "latency.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["model", "tag", "gpu", "ttft_batch1_p50_ms", "batch1_p95_ms", "batch1_p99_ms", "batch5_p50_ms", "batch5_p95_ms"])
        for (m, t), v in sorted(runs.items()): w.writerow([m, t, v["gpu"], v["b1_p50"], v["b1_p95"], v["b1_p99"], v["b5_p50"], v["b5_p95"]])
    gpu = next(iter(runs.values()))["gpu"]; width = 0.8 / len(tags); x = np.arange(len(models))
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    for p, (key, hi, ttl) in enumerate((("b1", "b1_p99", "batch-1 call latency (one query-candidate pair)"), ("b5", "b5_p95", "batch-5 call latency (five candidates in one call)"))):
        for k, t in enumerate(tags):
            xs = x + (k - (len(tags) - 1) / 2) * width
            v = np.array([runs.get((m, t), {}).get(f"{key}_p50", np.nan) for m in models]); h = np.array([runs.get((m, t), {}).get(hi, np.nan) for m in models])
            ax[p].bar(xs, v, width, color=COL.get(t, "gray"), label=LAB.get(t, t) if p == 0 else None)
            ax[p].errorbar(xs, v, yerr=[np.zeros(len(v)), np.maximum(h - v, 0)], fmt="none", ecolor="k", lw=1, capsize=2)
            for xx, vv in zip(xs, v):
                if np.isfinite(vv): ax[p].text(xx, vv * 1.04, (f"{vv:.0f}" if vv >= 10 else f"{vv:.1f}"), ha="center", fontsize=6.5, rotation=90, va="bottom")
        ax[p].set_xticks(x); ax[p].set_xticklabels(models); ax[p].set_ylabel("ms (bar = p50, whisker up to " + ("p99" if p == 0 else "p95") + ")")
        logaxis(ax[p], *span(runs, key, hi)); ax[p].set_title(ttl, fontsize=10)
    fig.legend(loc="lower center", ncol=len(tags), fontsize=9); fig.suptitle(f"Judge call latency on {gpu} (log scale; vLLM = prefix-cached engine, HF = transformers)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95)); fig.savefig(plots_dir(d, a.group) / "latency.png", dpi=150); plt.close(fig)
    fig, a_ = plt.subplots(figsize=(10, 7.5))
    sz = [size_b(m) for m in models]
    for t in tags:
        ys = [runs.get((m, t), {}).get("b1_p50", np.nan) for m in models]; a_.plot(sz, ys, marker="o", color=COL.get(t, "gray"), lw=1.8, label=LAB.get(t, t))
        for s_, yv in zip(sz, ys):
            if np.isfinite(yv): a_.annotate(f"{yv:.0f}", (s_, yv), textcoords="offset points", xytext=(0, 5), fontsize=7, ha="center")
    a_.set_xscale("log"); a_.set_xticks(sz); a_.set_xticklabels([f"{m}\n{s_:g}B" for m, s_ in zip(models, sz)], fontsize=8); a_.xaxis.set_minor_locator(FixedLocator([]))
    a_.set_ylabel("time to first token, ms (batch 1, p50)"); logaxis(a_, *span(runs, 'b1', 'b1_p50'))
    a_.set_title(f"Time to first token against model size on {gpu}\n(the judge emits one token, so TTFT = the batch-1 call latency)", fontsize=10); a_.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(plots_dir(d, a.group) / "ttft.png", dpi=150); plt.close(fig)
    print("wrote latency.png, ttft.png to", plots_dir(d, a.group))


if __name__ == "__main__":
    main()
