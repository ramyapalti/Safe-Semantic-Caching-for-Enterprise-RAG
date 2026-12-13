"""Top-N judge settings of the best --models models (model x backend x precision) at the 2% and 5% wrong-hit caps: held-out correct hits of scorer + judge, with the judge call latency
(= TTFT, batch 1, p50), batch-5 latency and the estimated added time per query (judge calls per query x TTFT). Reads summary/heldout.csv and the *_canon.json files.
  python -m scripts.plot_canon_top --dir results/gcp_l4_149/judge_canon --top 3
Writes plots/top_settings_model1.png, top_settings_model2.png and summary/top_settings.csv, top_settings.md (table + generated analysis)"""
import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from scripts.gate3_common import group_of, plots_dir, summary_dir
from scripts.plot_canon_curves import load
from scripts.plot_canon_quant import LAB


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--top", type=int, default=3); ap.add_argument("--group", default="main", choices=["main", "quant"]); ap.add_argument("--models", type=int, default=2); ap.add_argument("--caps", type=float, nargs="+", default=[2, 5])
    a = ap.parse_args(); d = Path(a.dir); out = summary_dir(d, a.group); lat = {}
    for f in sorted(d.glob("*_canon.json")):
        j = json.load(open(f)); L = j["latency"]
        if group_of(j["judge"]["tag"]) != a.group: continue
        lat[(j["judge"]["model"].split("/")[-1], j["judge"]["tag"])] = (L["batch1_p50_ms"], L["batch5_p50_ms"], j["runtime"]["gpu_name"])
    R = [r for r in load(a.dir, a.group) if r["method"] == "scorer+judge"]; rows = []
    if not R: print(f"no {a.group} runs, nothing to plot"); return
    for cap in a.caps:
        bym = {}
        for r in R:
            if r["cap"] == cap: bym.setdefault(r["model"], []).append(r)
        models = sorted(bym, key=lambda m: -max(r["correct"] for r in bym[m]))[:a.models]
        for mrank, m in enumerate(models, 1):
            for rank, r in enumerate(sorted(bym[m], key=lambda r: -r["correct"])[:a.top], 1):
                b1, b5, gpu = lat[(r["model"], r["tag"])]
                rows.append(dict(cap=cap, model_rank=mrank, rank=rank, policy=r.get("family", ""), model=r["model"], setting=LAB.get(r["tag"], r["tag"]), correct=r["correct"], wrong=r["wrong"], calls=r["calls"], ttft_ms=b1, batch5_ms=b5, added_ms=r["calls"] * b1, gpu=gpu))
    with open(out / "top_settings.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    gpu = rows[0]["gpu"]; nq = 311
    md = [f"Held-out, cosine+slots scorer + judge (best setting picked per cap on training families, from blend and band). GPU: {gpu}. TTFT = batch-1 judge call p50; added/query = judge calls per query x TTFT (sequential calls).", "",
          "| cap | model rank | rank | model | judge setting | policy picked | correct % | wrong % | judge calls/query | TTFT ms | batch-5 ms | added ms/query |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['cap']:g}% | {r['model_rank']} | {r['rank']} | {r['model']} | {r['setting']} | {r['policy']} | {r['correct']:.1f} | {r['wrong']:.1f} | {r['calls']:.2f} | {r['ttft_ms']:.0f} | {r['batch5_ms']:.0f} | {r['added_ms']:.0f} |" for r in rows]
    md += ["", "## Analysis (generated)", ""]
    for cap in a.caps:
        for mr in range(1, a.models + 1):
            S = [r for r in rows if r["cap"] == cap and r["model_rank"] == mr]
            if not S: continue
            best, fast = S[0], min(S, key=lambda r: r["ttft_ms"]); gap = best["correct"] - S[-1]["correct"]
            over = [r for r in S if r["wrong"] > cap + 1e-9]
            md.append(f"- **{cap:g}% cap, model #{mr} ({S[0]['model']}):** best is {best['setting']} at {best['correct']:.1f}% correct; the top {len(S)} settings span {gap:.1f} points = {gap * nq / 100:.1f} of {nq} queries"
                      + (" (within noise)" if gap * nq / 100 <= 3 else "") + f". Fastest of them: {fast['setting']} at TTFT {fast['ttft_ms']:.0f} ms ({fast['correct']:.1f}% correct), {best['ttft_ms'] / fast['ttft_ms']:.1f}x faster than the most accurate."
                      + (" Held-out wrong rate is above the cap for: " + ", ".join("%s (%.1f%%)" % (r["setting"], r["wrong"]) for r in over) + "." if over else ""))
    md.append(""); md.append(f"Differences below about 3 points (about 9 queries of {nq}) are within noise; read the rankings as groups. Latency is from the run files on {gpu} and is not comparable across GPUs.")
    (out / "top_settings.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    for mr in range(1, min(a.models, len({r["model"] for r in rows})) + 1):
        draw(rows, a, plots_dir(d, a.group), mr, gpu)


def draw(rows, a, out, mr, gpu):
    caps = [c for c in a.caps if any(r["cap"] == c and r["model_rank"] == mr for r in rows)]
    fig, ax = plt.subplots(len(caps), 3, figsize=(17, 5.2 * len(caps)), squeeze=False)
    for i, cap in enumerate(caps):
        S = [r for r in rows if r["cap"] == cap and r["model_rank"] == mr]; lab = [f"#{r['rank']} {r['model']}\n{r['setting']}, {r['policy']}\n(wrong {r['wrong']:.1f}%)" for r in S]; x = np.arange(len(S))
        for j, (key, name, col) in enumerate((("correct", "correct hits, % of all queries (held-out)", "#d62728"), ("ttft_ms", "TTFT = batch-1 call latency, ms (p50)", "#1f77b4"), ("added_ms", "estimated added time per query, ms", "#2ca02c"))):
            v = [r[key] for r in S]; ax[i, j].bar(x, v, color=col, width=0.6)
            for xx, vv in zip(x, v): ax[i, j].text(xx, vv, f"{vv:.1f}" if key == "correct" or vv < 10 else f"{vv:.0f}", ha="center", va="bottom", fontsize=9)
            ax[i, j].set_xticks(x); ax[i, j].set_xticklabels(lab, fontsize=8); ax[i, j].set_ylabel(name, fontsize=9)
            if key == "correct": ax[i, j].set_ylim(0, 100); ax[i, j].yaxis.set_major_locator(MultipleLocator(5)); ax[i, j].yaxis.set_minor_locator(MultipleLocator(1))
            else:
                top = max(v) * 1.15; step = next(s for s in (1, 2, 5, 10, 25, 50, 100) if top / s <= 14)
                ax[i, j].set_ylim(0, top); ax[i, j].yaxis.set_major_locator(MultipleLocator(step)); ax[i, j].yaxis.set_minor_locator(MultipleLocator(step / 5))
            ax[i, j].grid(which="major", axis="y", alpha=0.4); ax[i, j].grid(which="minor", axis="y", alpha=0.12)
        ax[i, 0].set_title(f"{a.top} best settings of the #{mr} model at {cap:g}% wrong-hit cap", fontsize=10, loc="left")
    fig.suptitle(f"Best judge settings of the #{mr} model by correct hit rate, with their latency (scorer + judge, cosine+slots; latency on {gpu})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(out / f"top_settings_model{mr}.png", dpi=150); plt.close(fig)
    print("wrote", out / f"top_settings_model{mr}.png")


if __name__ == "__main__":
    main()
