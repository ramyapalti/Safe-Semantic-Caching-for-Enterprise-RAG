"""Figures for the cold-cache experiments (scripts/cold_cache.py runs).

Reads, from each run folder: replay_runs.csv (accuracy), and when present timing.json (request-path latency per stage,
measured on the GPU) and live_queries.csv (real time per query with every judge call on the GPU). Writes PNGs to --out:
  cold_bench.png        460-query streams, empty cache, no size limit: correct and wrong hits per setup (one panel per run)
  cold_capacity.png     Zipf workload: correct and wrong hits against cache hold (share of the questions) per setup
  cold_spotchecks.png   correct, wrong and time saved per query for each spot-check option (bench workload)
  cold_latency.png      p50 / p95 per request-path stage, and per query for hits and misses (live replay)
  cold_policies_*.png   with --policies: eviction policies (scripts.cache_capacity) per cache size, one per gate
Shares are of all queries (bench) or of the queries after warm-up (Zipf, "steady"). Several runs (for example top-5
and top-3) are compared side by side; their labels are the folder names.

  python -m scripts.plot_cold --runs results/h200_149/cold/c1_families_judge/top5 results/h200_149/cold/c1_families_judge/top3 \\
      --out results/h200_149/cold/c1_families_judge/plots
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# reference palette (dataviz skill): categorical slots in fixed order, text and grid inks, light surface
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"


def style():
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False})


def finish(ax, ylabel=None, xgrid=False):
    ax.grid(axis="x" if xgrid else "y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)


def bar_values(ax, bars, vals, fmt="{:.1f}", horizontal=False):
    """Value at the end of each bar, offset in points so it sits right on any axis scale."""
    for b, v in zip(bars, vals):
        if horizontal:
            ax.annotate(fmt.format(v), (b.get_width(), b.get_y() + b.get_height() / 2), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT)
        else:
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9, color=TEXT)


def load(runs):
    frames = []
    for r in runs:
        f = Path(r) / "replay_runs.csv"
        if not f.exists():
            print("!! no replay_runs.csv in", r)
            continue
        d = pd.read_csv(f, dtype={"capacity": str})
        d["run"] = Path(r).name
        frames.append(d)
    if not frames:
        raise SystemExit("no replay_runs.csv found")
    df = pd.concat(frames, ignore_index=True)
    return df, list(dict.fromkeys(df.setup))          # setups in first-appearance order = fixed color order


def colors_for(setups):
    if len(setups) > len(SLOTS):
        raise SystemExit(f"{len(setups)} setups: at most {len(SLOTS)} per figure (split the run)")
    return {s: SLOTS[i] for i, s in enumerate(setups)}


def fig_bench(df, setups, out):
    b = df[(df.workload == "bench") & (df.spot == "none")]
    if b.empty:
        return
    runs = list(dict.fromkeys(b.run))
    fig, axes = plt.subplots(1, len(runs), figsize=(6.5 * len(runs), 0.55 * len(setups) + 2.2), sharex=True, squeeze=False)
    for ax, run in zip(axes[0], runs):
        m = b[b.run == run].groupby("setup").mean(numeric_only=True).reindex([s for s in setups if s in set(b.setup)])
        y = np.arange(len(m))
        h = 0.38
        c = ax.barh(y - h / 2, 100 * m.all_correct, h, color=SLOTS[0], edgecolor=SURFACE, lw=2, label="correct hits", zorder=2)
        w = ax.barh(y + h / 2, 100 * m.all_wrong, h, color=SLOTS[1], edgecolor=SURFACE, lw=2, label="wrong hits", zorder=2)
        bar_values(ax, c, 100 * m.all_correct, horizontal=True)
        bar_values(ax, w, 100 * m.all_wrong, horizontal=True)
        ax.set_yticks(y, m.index)
        ax.invert_yaxis()
        ax.set_title(run, color=TEXT)
        ax.set_xlabel("% of all queries")
        finish(ax, xgrid=True)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"Cold cache, 460-query streams (empty cache, no size limit, {b.seed.nunique()} seeds): hits per setup", color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "cold_bench.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_capacity(df, setups, out):
    z = df[(df.workload == "zipf") & (df.spot == "none")].copy()
    if z.empty:
        return
    n_q = 149
    z["hold"] = 100 * z.capacity.astype(float) / n_q
    col = colors_for(setups)
    runs = list(dict.fromkeys(z.run))
    fig, axes = plt.subplots(len(runs), 2, figsize=(12, 4.2 * len(runs)), squeeze=False)
    for row, run in zip(axes, runs):
        m = z[z.run == run].groupby(["setup", "hold"]).mean(numeric_only=True).reset_index()
        for ax, key, label in ((row[0], "steady_correct", "correct hits"), (row[1], "steady_wrong", "wrong hits")):
            for s in setups:
                d = m[m.setup == s].sort_values("hold")
                if d.empty:
                    continue
                ax.plot(d.hold, 100 * d[key], "-o", color=col[s], lw=2, ms=8, mec=SURFACE, mew=2, label=s, zorder=3)
            ax.set_xticks(sorted(m.hold.unique()), [f"{h:.0f}%" for h in sorted(m.hold.unique())])
            ax.set_xlabel("cache hold (share of the 149 questions)")
            ax.set_title(f"{label} ({run})", color=TEXT)
            finish(ax, "% of queries after warm-up")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(4, len(l)), frameon=False)
    fig.suptitle(f"Cold cache with limited space: 5,000 Zipf queries ({z.seed.nunique()} seeds), popularity shifts, "
                 "group-aware GDSF eviction", color=TEXT)
    fig.tight_layout(rect=(0, 0.14 / len(runs), 1, 1))
    fig.savefig(out / "cold_capacity.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_spotchecks(df, setups, out):
    b = df[df.workload == "bench"]
    spots = list(dict.fromkeys(b.spot))
    if len(spots) < 2:
        return
    use = [s for s in setups if s in set(b.setup)]
    col = colors_for(setups)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (key, label, fmt) in zip(axes, (("all_correct", "correct hits, % of queries", "{:.1f}"),
                                            ("all_wrong", "wrong hits, % of queries", "{:.1f}"),
                                            ("all_saved_s_per_query", "time saved per query (s, 3 s RAG)", "{:.2f}"))):
        m = b.groupby(["setup", "spot"]).mean(numeric_only=True)
        w = 0.8 / len(use)
        x = np.arange(len(spots))
        for k, s in enumerate(use):
            vals = [m.loc[(s, sp), key] * (1 if "saved" in key else 100) for sp in spots]
            bars = ax.bar(x + (k - (len(use) - 1) / 2) * w, vals, w, color=col[s], edgecolor=SURFACE, lw=2, label=s, zorder=2)
            bar_values(ax, bars, vals, fmt)
        ax.set_xticks(x, spots)
        ax.set_title(label, color=TEXT)
        finish(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(4, len(l)), frameon=False)
    fig.suptitle("Spot checks on the cold-cache streams: re-run RAG on some hits and save the question if the answers differ",
                 color=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "cold_spotchecks.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_latency(runs, out):
    found = [(Path(r), json.loads((Path(r) / "timing.json").read_text())) for r in runs if (Path(r) / "timing.json").exists()]
    if not found:
        return
    stages = [("embed_dense_batch1", "embed query (BGE-M3)"), ("search_top5_460", "cosine top-5, 460 entries"),
              ("search_top5_100000", "cosine top-5, 100k entries"), ("judge_q_both_orders_batch2", "judge, question prompt"),
              ("judge_a_one_pass", "judge, answer prompt"), ("judge_min_per_candidate", "judge, min prompt (both)")]
    has_live = [(p, t) for p, t in found if (p / "live_queries.csv").exists()]
    ncols = 2 if has_live else 1
    fig, axes = plt.subplots(len(found), ncols, figsize=(7 * ncols, 4.2 * len(found)), squeeze=False)
    for row, (p, t) in zip(axes, found):
        ax = row[0]
        names = [n for k, n in stages if k in t]
        p50 = [t[k]["p50_ms"] for k, _ in stages if k in t]
        p95 = [t[k]["p95_ms"] for k, _ in stages if k in t]
        y = np.arange(len(names))
        a = ax.barh(y - 0.2, p50, 0.4, color=SLOTS[0], edgecolor=SURFACE, lw=2, label="p50", zorder=2)
        b = ax.barh(y + 0.2, p95, 0.4, color=SLOTS[1], edgecolor=SURFACE, lw=2, label="p95", zorder=2)
        bar_values(ax, a, p50, "{:.1f}", horizontal=True)
        bar_values(ax, b, p95, "{:.1f}", horizontal=True)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        mem = t.get("torch_max_allocated_mb")
        ax.set_title(f"{p.name}\nrequest-path stages, batch 1" + (f" (peak GPU memory {mem / 1000:.1f} GB)" if mem else ""),
                     color=TEXT)
        ax.set_xlabel("ms")
        finish(ax, xgrid=True)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
        if ncols == 2:
            ax = row[1]
            if (p / "live_queries.csv").exists():
                q = pd.read_csv(p / "live_queries.csv", dtype={"capacity": str})
                q = q[(q.workload == "bench") & (q.spot == "none")]
                q["total_ms"] = q[["embed_ms", "search_ms", "checks_ms", "audit_ms", "judge_ms"]].sum(axis=1)
                setups = list(dict.fromkeys(q.setup))
                groups = [(kind, pc) for kind in ("hit", "miss") for pc in (50, 95)]
                x = np.arange(len(groups))
                w = 0.8 / len(setups)
                for i, s in enumerate(setups):
                    vals = [np.percentile(q[(q.setup == s) & (q.outcome == kind)].total_ms, pc) for kind, pc in groups]
                    bars = ax.bar(x + (i - (len(setups) - 1) / 2) * w, vals, w, color=SLOTS[i], edgecolor=SURFACE, lw=2,
                                  label=s, zorder=2)
                    bar_values(ax, bars, vals, "{:.0f}")
                ax.set_xticks(x, [f"{'semantic hit' if k == 'hit' else 'miss'}\np{pc}" for k, pc in groups])
                ax.set_title(f"{p.name}\nlive ms per query, bench streams (RAG not included)", color=TEXT)
                finish(ax, "ms per query")
                ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(setups))
            else:
                ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "cold_latency.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_policies(folder, out, chosen="group_gdsf"):
    """Eviction policies from scripts.cache_capacity: one row per policy, one panel per cache size, no spot checks."""
    f = sorted(Path(folder).glob("**/runs.csv"))
    if not f:
        print("!! no runs.csv under", folder)
        return
    d = pd.read_csv(f[-1], dtype={"capacity": str})
    d = d[(d.audit_mode == "none") & (d.policy != "unlimited")]
    for gate in dict.fromkeys(d.gate):
        g = d[d.gate == gate].groupby(["capacity_share", "policy"]).mean(numeric_only=True).reset_index()
        shares = sorted(g.capacity_share.unique())
        order = g[g.capacity_share == shares[len(shares) // 2]].sort_values("steady_correct").policy.tolist()
        fig, axes = plt.subplots(1, len(shares), figsize=(4.6 * len(shares), 0.42 * len(order) + 1.8), sharey=True)
        for ax, sh in zip(np.atleast_1d(axes), shares):
            m = g[g.capacity_share == sh].set_index("policy").reindex(order)
            y = np.arange(len(order))
            col = [SLOTS[1] if p == chosen else SLOTS[0] for p in order]
            ax.hlines(y, 0, 100 * m.steady_correct, color=GRID, lw=2, zorder=1)
            ax.scatter(100 * m.steady_correct, y, s=80, c=col, edgecolors=SURFACE, linewidths=2, zorder=3)
            for yi, (c, w) in enumerate(zip(m.steady_correct, m.steady_wrong)):
                ax.annotate(f"{100 * c:.1f} ({100 * w:.1f})", (100 * c, yi), xytext=(7, 0), textcoords="offset points",
                            va="center", fontsize=9, color=TEXT)
            ax.set_yticks(y, order)
            ax.set_xlim(0, 100)
            ax.set_title(f"cache holds {100 * sh:.0f}% of the questions", color=TEXT)
            ax.set_xlabel("correct hits, % of queries after warm-up")
            finish(ax, xgrid=True)
        fig.suptitle(f"Eviction policies, {gate}, no judge: correct hits (wrong hits in brackets); {chosen} in orange",
                     color=TEXT)
        fig.tight_layout()
        name = f"cold_policies_{gate.replace('+', '_')}.png"
        fig.savefig(out / name, dpi=150, facecolor=SURFACE)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="cold_cache.py output folders")
    ap.add_argument("--policies", help="scripts.cache_capacity output folder (eviction policies figure)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    if a.runs:
        df, setups = load(a.runs)
        colors_for(setups)
        fig_bench(df, setups, out)
        fig_capacity(df, setups, out)
        fig_spotchecks(df, setups, out)
        fig_latency(a.runs, out)
    if a.policies:
        fig_policies(a.policies, out)
    print("wrote", sorted(p.name for p in out.glob("*.png")), "to", out)


if __name__ == "__main__":
    main()
