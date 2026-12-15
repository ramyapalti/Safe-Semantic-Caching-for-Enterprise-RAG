"""Standard measurement suite for semantic-cache stream results (CPU only, reads saved run JSONs).

Works on any run_bench / run_baselines / bench_regimes stream JSON, from either the judge or the pipeline
branch (same row schema), so every method is scored the same way on the same per-query data.

For each method label (a glob of run files) and each setting (run name without the _s<seed> suffix):
  1. Decision quality, pooled over seeds: correct-hit share, wrong-hit share (= unsafe-served rate, USR),
     hit rate, precision, recall vs the reachable maximum; 95% CIs from a bootstrap that resamples whole
     question FAMILIES (look-alike groups), since phrasings of one question are not independent;
     plus a Wilson upper bound on the wrong-hit share.
  2. Held-out operating point at a wrong-hit budget (1/2/5%): over many random 50/50 splits of the families,
     pick the setting with the most correct hits whose wrong share on the DEV half is within budget, score it
     on the TEST half. Reports test correct / wrong (mean, 95% interval) and how often test wrong > budget.
  3. Paired comparison vs a reference method at each budget (same queries in the same order):
     McNemar exact test on per-query correct hits and on per-query wrong hits.
  4. Latency: hit p50/p95/p99, added overhead on misses p50/p95/p99, lookup p99, mean end to end.
  5. Net time saved per query = hit_rate * miss_cost - mean_overhead - wrong_rate * penalty,
     for miss costs 1/3/5/10 s and penalties 0/10/30/60 s per wrong answer.
  6. Warm-up curves (cumulative correct / wrong share vs query index) and the causes of wrong hits
     (served entry from the same look-alike family vs unrelated; by question type).

Usage:
  python -m scripts.cache_metrics --config configs/h200_shared_149.yaml --out results/h200_149/cache_metrics \
      --runs "cosine=results/h200_149/cuda_fp32_torch/*_cosine_t*_s*.json" \
             "learned=results/h200_149/*_learned_c*_s*.json" \
             "pipeline=results/h200_149/pipeline/*_cosine_t*_s*.json"
Writes metrics.csv, operating_points.csv, paired_tests.csv, savings.csv, wrong_hit_causes.csv,
frontier_ci.png, warmup.png and summary.json into --out.
"""
import argparse
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from safecache.config import load_config
from safecache.providers import normalize, read_jsonl
from scripts.analyze_hard_negatives import families, phrasings

MISS_COSTS = (1, 3, 5, 10)
PENALTIES = (0, 10, 30, 60)


# ------------------------------------------------------------------ loading
def load_runs(specs):
    """specs: ["label=glob", ...] -> {label: {setting: {seed: run}}} keeping the newest file per seed."""
    out = {}
    for spec in specs:
        label, pattern = spec.split("=", 1)
        by = defaultdict(dict)
        for f in sorted(glob.glob(pattern)):           # timestamped names: later files win
            j = json.loads(Path(f).read_text(encoding="utf-8"))
            if not j.get("rows"):
                continue
            m = re.search(r"_s(\d+)$", j["name"])
            seed = int(m.group(1)) if m else int(j.get("meta", {}).get("seed") or 0)
            setting = re.sub(r"_s\d+$", "", j["name"])
            by[setting][seed] = {"file": f, "rows": j["rows"]}
        if by:
            out[label] = dict(by)
        print(f"{label}: {sum(len(v) for v in by.values())} runs, {len(by)} settings  ({pattern})")
    return out


def arrays(run, fam_index):
    rows = run["rows"]
    hit = np.array([bool(r["hit"]) for r in rows])
    wrong = np.array([bool(r["wrong_hit"]) for r in rows])
    unsafe = wrong | np.array([bool(r.get("stale_served") or r.get("unauthorized_served")) for r in rows])
    return {
        "hit": hit, "wrong": unsafe, "correct": hit & ~unsafe,
        "fam": np.array([fam_index[r["qid"]] for r in rows]),
        "key": [(r["qid"], r["question"]) for r in rows],
        "latency": np.array([r["latency_s"] for r in rows], float),
        "overhead": np.array([r["overhead_s"] for r in rows], float),
        "lookup": np.array([r["lookup_s"] for r in rows], float),
        "reachable_max": (len(rows) - len({r["qid"] for r in rows})) / len(rows),
        "rows": rows,
    }


# ------------------------------------------------------------------ statistics
def wilson_hi(k, n, z=1.96):
    if n == 0:
        return float("nan")
    p = k / n
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def family_sums(seeds, n_fam):
    """Pool seeds: per-family counts of correct, wrong, queries."""
    c, w, n = np.zeros(n_fam), np.zeros(n_fam), np.zeros(n_fam)
    for a in seeds:
        c += np.bincount(a["fam"], weights=a["correct"], minlength=n_fam)
        w += np.bincount(a["fam"], weights=a["wrong"], minlength=n_fam)
        n += np.bincount(a["fam"], minlength=n_fam)
    return c, w, n


def bootstrap_ci(c, w, n, weights):
    present = n > 0
    W = weights[:, present]
    cs, ws, ns = W @ c[present], W @ w[present], W @ n[present]
    ns = np.where(ns == 0, np.nan, ns)
    return np.nanpercentile(cs / ns, [2.5, 97.5]), np.nanpercentile(ws / ns, [2.5, 97.5])


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans. Returns (a_only, b_only, p)."""
    x, y = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = x + y
    if n == 0:
        return x, y, 1.0
    try:
        from scipy.stats import binomtest
        return x, y, float(binomtest(min(x, y), n, 0.5).pvalue)
    except Exception:  # noqa: BLE001  (normal approximation with continuity correction)
        z = (abs(x - y) - 1) / math.sqrt(n)
        return x, y, float(math.erfc(max(z, 0) / math.sqrt(2)))


def pct(a, q):
    return float(np.percentile(a, q)) * 1000 if len(a) else float("nan")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help='"label=glob" per method')
    ap.add_argument("--config", default="configs/h200_shared_149.yaml", help="for the question file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--caps", type=float, nargs="+", default=[0.01, 0.02, 0.05])
    ap.add_argument("--splits", type=int, default=200, help="random dev/test family splits")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--reference", help="label the others are paired against (default: the first)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    qrows = read_jsonl(load_config(args.config)["paths"]["miss_answers"])
    fam_of = families(qrows)
    fam_ids = sorted(set(fam_of.values()))
    fam_index = {q: fam_ids.index(f) for q, f in fam_of.items()}
    F = len(fam_ids)
    qid_of_text = {normalize(t): r["qid"] for r in qrows for t in phrasings(r)}
    qtype = {r["qid"]: r.get("type") or r.get("time_class") or "untyped" for r in qrows}
    rng = np.random.default_rng(args.seed)
    boot_w = rng.multinomial(F, np.full(F, 1 / F), size=args.boot).astype(float)
    dev_masks = [rng.permutation(F) < F // 2 for _ in range(args.splits)]

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit("no runs matched")
    ref_label = args.reference or next(iter(runs))

    data = {lab: {s: {seed: arrays(r, fam_index) for seed, r in by.items()} for s, by in sets.items()}
            for lab, sets in runs.items()}

    # 1 + 4 + 5: per-setting metrics, latency, savings ------------------------------------------------
    metrics, savings, fam_tab = [], [], {}
    for lab, sets in data.items():
        for s, by in sets.items():
            seeds = list(by.values())
            c, w, n = family_sums(seeds, F)
            fam_tab[(lab, s)] = (c, w, n)
            N, C, W = n.sum(), c.sum(), w.sum()
            hit = np.concatenate([a["hit"] for a in seeds])
            lat = np.concatenate([a["latency"] for a in seeds])
            ovh = np.concatenate([a["overhead"] for a in seeds])
            look = np.concatenate([a["lookup"] for a in seeds])
            (clo, chi), (wlo, whi) = bootstrap_ci(c, w, n, boot_w)
            reach = float(np.mean([a["reachable_max"] for a in seeds]))
            rec = {"method": lab, "setting": s, "seeds": len(seeds), "queries": int(N),
                   "hit_rate": hit.mean(), "correct": C / N, "correct_lo": clo, "correct_hi": chi,
                   "wrong": W / N, "wrong_lo": wlo, "wrong_hi": whi, "wrong_wilson_hi": wilson_hi(W, N),
                   "precision": C / hit.sum() if hit.sum() else np.nan, "reachable": reach,
                   "recall": (C / N) / reach if reach else np.nan,
                   "hit_p50_ms": pct(lat[hit], 50), "hit_p95_ms": pct(lat[hit], 95), "hit_p99_ms": pct(lat[hit], 99),
                   "miss_overhead_p50_ms": pct(ovh[~hit], 50), "miss_overhead_p95_ms": pct(ovh[~hit], 95),
                   "miss_overhead_p99_ms": pct(ovh[~hit], 99), "lookup_p99_ms": pct(look, 99),
                   "mean_latency_s": lat.mean(), "mean_overhead_ms": ovh.mean() * 1000}
            metrics.append(rec)
            for cost in MISS_COSTS:
                for pen in PENALTIES:
                    savings.append({"method": lab, "setting": s, "miss_cost_s": cost, "penalty_s": pen,
                                    "saved_per_query_s": hit.mean() * cost - ovh.mean() - (W / N) * pen})
    M = pd.DataFrame(metrics)
    M.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(savings).to_csv(out / "savings.csv", index=False)

    # 2: held-out operating points -----------------------------------------------------------------------
    ops, chosen_full = [], {}
    for lab, sets in data.items():
        names = list(sets)
        Cm = np.array([fam_tab[(lab, s)][0] for s in names])
        Wm = np.array([fam_tab[(lab, s)][1] for s in names])
        Nm = fam_tab[(lab, names[0])][2]
        for cap in args.caps:
            tc, tw, picks = [], [], []
            for dev in dev_masks:
                test = ~dev
                dn, tn = Nm[dev].sum(), Nm[test].sum()
                dc, dw = Cm[:, dev].sum(1) / dn, Wm[:, dev].sum(1) / dn
                ok = np.where(dw <= cap)[0]
                if len(ok) == 0:
                    tc.append(0.0); tw.append(0.0); picks.append("serve nothing")
                    continue
                k = ok[np.lexsort((dw[ok], -dc[ok]))[0]]
                tc.append(Cm[k, test].sum() / tn); tw.append(Wm[k, test].sum() / tn); picks.append(names[k])
            tc, tw = np.array(tc), np.array(tw)
            top = pd.Series(picks).value_counts()
            ops.append({"method": lab, "wrong_budget": cap, "test_correct": tc.mean(),
                        "test_correct_lo": np.percentile(tc, 2.5), "test_correct_hi": np.percentile(tc, 97.5),
                        "test_wrong": tw.mean(), "test_wrong_hi": np.percentile(tw, 97.5),
                        "budget_violated": float(np.mean(tw > cap)), "most_picked": top.index[0],
                        "picked_share": top.iloc[0] / len(picks), "splits": len(picks)})
            full = M[(M["method"] == lab) & (M["wrong"] <= cap)].sort_values(["correct", "wrong"],
                                                                             ascending=[False, True])
            chosen_full[(lab, cap)] = full.iloc[0]["setting"] if len(full) else None
    O = pd.DataFrame(ops)
    O.to_csv(out / "operating_points.csv", index=False)

    # 3: paired tests vs the reference ---------------------------------------------------------------------
    paired = []
    for cap in args.caps:
        rs = chosen_full.get((ref_label, cap))
        for lab in data:
            if lab == ref_label:
                continue
            s = chosen_full.get((lab, cap))
            rec = {"wrong_budget": cap, "method": lab, "setting": s, "reference": ref_label, "reference_setting": rs}
            if s is None or rs is None:
                paired.append({**rec, "note": "no setting within budget"})
                continue
            A, B, skipped = [], [], 0
            for seed, a in data[lab][s].items():
                b = data[ref_label][rs].get(seed)
                if b is None or a["key"] != b["key"]:
                    skipped += 1
                    continue
                A.append(a); B.append(b)
            if not A:
                paired.append({**rec, "note": "streams differ: not paired"})
                continue
            ca, cb = np.concatenate([x["correct"] for x in A]), np.concatenate([x["correct"] for x in B])
            wa, wb = np.concatenate([x["wrong"] for x in A]), np.concatenate([x["wrong"] for x in B])
            x1, y1, p1 = mcnemar(ca, cb)
            x2, y2, p2 = mcnemar(wa, wb)
            paired.append({**rec, "paired_seeds": len(A), "queries": len(ca),
                           "correct_diff": ca.mean() - cb.mean(), "correct_only_method": x1, "correct_only_ref": y1,
                           "p_correct": p1, "wrong_diff": wa.mean() - wb.mean(), "wrong_only_method": x2,
                           "wrong_only_ref": y2, "p_wrong": p2, "unpaired_seeds": skipped})
    P = pd.DataFrame(paired)
    P.to_csv(out / "paired_tests.csv", index=False)

    # 6: wrong-hit causes and warm-up curves at the 5% (or largest) budget --------------------------------
    cap = 0.05 if 0.05 in args.caps else max(args.caps)
    causes, fig, axw = [], plt.figure(figsize=(9, 5)), None
    axw = fig.add_subplot(111)
    for i, lab in enumerate(data):
        s = chosen_full.get((lab, cap))
        if s is None:
            continue
        seeds = list(data[lab][s].values())
        cnt = defaultdict(int)
        for a in seeds:
            for r, wr in zip(a["rows"], a["wrong"]):
                if not wr:
                    continue
                cnt["wrong_hits"] += 1
                src = qid_of_text.get(normalize(r.get("matched_question") or ""))
                if src is None:
                    cnt["source_unknown"] += 1
                elif fam_of.get(src) == fam_of.get(r["qid"]):
                    cnt["same_lookalike_family"] += 1
                else:
                    cnt["unrelated_question"] += 1
                cnt[f"type:{qtype.get(r['qid'], 'untyped')}"] += 1
        causes.append({"method": lab, "setting": s, **cnt})
        L = min(len(a["correct"]) for a in seeds)
        idx = np.arange(1, L + 1)
        cc = np.mean([np.cumsum(a["correct"][:L]) / idx for a in seeds], 0)
        ww = np.mean([np.cumsum(a["wrong"][:L]) / idx for a in seeds], 0)
        axw.plot(idx, cc * 100, color=f"C{i}", label=f"{lab} {s}: correct")
        axw.plot(idx, ww * 100, color=f"C{i}", ls="--", label=f"{lab}: wrong")
    axw.set_xlabel("query index in the stream")
    axw.set_ylabel("cumulative share of queries (%)")
    axw.set_title(f"Warm-up: best setting per method within a {cap:.0%} wrong budget (mean over seeds)")
    axw.legend(fontsize=7)
    axw.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "warmup.png", dpi=140)
    plt.close(fig)
    pd.DataFrame(causes).fillna(0).to_csv(out / "wrong_hit_causes.csv", index=False)

    # frontier with CIs -------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for i, (lab, g) in enumerate(M.groupby("method", sort=False)):
        g = g[g["hit_rate"] > 0].sort_values("wrong")
        ax.errorbar(g["wrong"] * 100, g["correct"] * 100,
                    xerr=[(g["wrong"] - g["wrong_lo"]) * 100, (g["wrong_hi"] - g["wrong"]) * 100],
                    yerr=[(g["correct"] - g["correct_lo"]) * 100, (g["correct_hi"] - g["correct"]) * 100],
                    fmt="o-", ms=3, lw=1, capsize=2, color=f"C{i}", label=lab)
    for c in args.caps:
        ax.axvline(c * 100, ls=":", color="grey", lw=0.8)
    ax.set_xlabel("wrong answers served (% of queries), 95% family-bootstrap CI")
    ax.set_ylabel("correct answers served (% of queries)")
    ax.set_title("Correct vs unsafe answers per setting")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "frontier_ci.png", dpi=150)
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps({
        "families": F, "splits": args.splits, "bootstrap": args.boot, "reference": ref_label,
        "labels": {lab: {s: sorted(by) for s, by in sets.items()} for lab, sets in runs.items()},
    }, indent=1), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(O.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
