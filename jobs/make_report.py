"""Collect every H200 result of jobs/run_all.sh into one report: tables (markdown + CSV) and figures.

Usage (repo root, server or laptop after copying results back):
  python jobs/make_report.py --res results/h200_149 --logs logs/h200_149
  python jobs/make_report.py --res results/h200_149 --logs logs/h200_149 --l4 results/gcp_l4_149
Writes <res>/report/REPORT.md, <res>/report/tables/*.csv, <res>/report/figures/*.png.
Every section is optional: a missing input becomes a "not run" line, never a crash.

All stream numbers are shares of all queries (460 per stream on the 149-question set), mean over seeds:
  correct = (hits - wrong hits) / queries      wrong = wrong hits / queries   (= unsafe-served rate)
  precision = correct hits / hits              reachable = max possible hit rate (repeats of a question)
"""
import argparse
import csv
import glob
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

CAPS = (0.02, 0.05)
OUT = TABLES = FIGS = None
LINES = []


# ------------------------------------------------------------------ small helpers
def say(text=""):
    LINES.append(text)


def newest(pattern):
    files = sorted(glob.glob(str(pattern)))
    return Path(files[-1]) if files else None


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        print(f"  could not read {path}: {e}", file=sys.stderr)
        return None


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def table(df, name=None, nd=3, index=False):
    """Markdown table into the report (no tabulate dependency) and, with a name, a CSV next to it."""
    if df is None or len(df) == 0:
        say("_(empty)_")
        return
    if name:
        df.to_csv(TABLES / f"{name}.csv", index=index)
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    say("| " + " | ".join(cols) + " |")
    say("|" + "|".join("---" for _ in cols) + "|")
    for row in d.itertuples(index=False):
        say("| " + " | ".join(fmt(v, nd) for v in row) + " |")
    say("")


def figure(path, caption):
    # say(f"![{caption}](figures/{Path(path).name})")
    path = Path(path)
    if path.exists() and path.parent.resolve() != FIGS.resolve():
        # a plot written by another script: copy it next to the report so report/ is self-contained
        name = f"{path.parent.parent.name}_{path.parent.name}_{path.name}" if path.parent.name == "plots" \
            else f"{path.parent.name}_{path.name}"
        shutil.copy(path, FIGS / name)
        path = FIGS / name
    say(f"![{caption}](figures/{path.name})")
    say("")


def rel(path):
    """Link from report/ to a file elsewhere under results/."""
    try:
        return (Path("..") / Path(path).resolve().relative_to(OUT.parent.resolve())).as_posix()
    except ValueError:
        return Path(path).as_posix()


def flat_scalars(obj, prefix="", depth=3, out=None):
    out = {} if out is None else out
    if isinstance(obj, dict) and depth > 0:
        for k, v in obj.items():
            flat_scalars(v, f"{prefix}.{k}" if prefix else str(k), depth - 1, out)
    elif isinstance(obj, (int, float, str, bool)) or obj is None:
        out[prefix] = obj
    return out


def resolve(path_str, search_root):
    """result_file paths are relative to the repo root on the machine that ran them."""
    p = Path(path_str)
    if p.exists():
        return p
    hits = list(Path(search_root).rglob(p.name))
    return hits[0] if hits else None


def stream_rates(df, keys):
    """Mean over seeds of correct / wrong / hit share per group of a run_baselines summary."""
    df = df.copy()
    df["correct"] = (df["hits"] - df["wrong_hits"]) / df["queries"]
    df["wrong"] = df["wrong_hits"] / df["queries"]
    df["precision"] = (df["hits"] - df["wrong_hits"]) / df["hits"].where(df["hits"] > 0)
    agg = {"seeds": ("seed", "nunique"), "queries": ("queries", "mean"), "hit_rate": ("hit_rate", "mean"),
           "correct": ("correct", "mean"), "correct_sd": ("correct", "std"), "wrong": ("wrong", "mean"),
           "wrong_max": ("wrong", "max"), "precision": ("precision", "mean"),
           "reachable": ("max_possible_hit_rate", "mean")}
    for col, new in (("saved_5s", "saved_at_5s_s"), ("hit_p50_s", "hit_p50_ms"), ("lookup_mean_s", "lookup_mean_ms"),
                     ("judge_rejects", "judge_rejects"), ("cache_errors", "cache_errors")):
        if col in df:
            agg[new] = (col, "mean")
    g = df.groupby(keys, dropna=False).agg(**agg).reset_index()
    for c in ("hit_p50_ms", "lookup_mean_ms"):
        if c in g:
            g[c] = g[c] * 1000
    return g


def best_at_caps(points, method):
    """points: DataFrame with setting, correct, wrong. Best correct with mean wrong <= cap."""
    rows = []
    for cap in CAPS:
        ok = points[points["wrong"] <= cap]
        if len(ok):
            b = ok.sort_values("correct", ascending=False).iloc[0]
            rows.append({"method": method, "wrong_cap": f"{cap:.0%}", "best_setting": b["setting"],
                         "correct": b["correct"], "wrong": b["wrong"]})
        else:
            rows.append({"method": method, "wrong_cap": f"{cap:.0%}", "best_setting": "none under cap",
                         "correct": 0.0, "wrong": np.nan})
    return rows


# ------------------------------------------------------------------ sections
def section_run(logs):
    say("## 1. Run status and environment")
    st = Path(logs) / "stages.csv"
    if st.exists():
        s = pd.read_csv(st)
        s = s.drop_duplicates("stage", keep="last")
        s["minutes"] = s["seconds"] / 60
        table(s[["stage", "status", "minutes", "gpu_used_before_mb", "gpu_util_before_pct", "start"]], "stages", nd=1)
    else:
        say("_stages.csv not found_")
    steps = Path(logs) / "steps.csv"
    if steps.exists():
        sp = pd.read_csv(steps).drop_duplicates(["stage", "step"], keep="last")
        bad = sp[sp["rc"] != 0]
        if len(bad):
            say(f"**{len(bad)} failed step(s)** (see `{logs}/<stage>.log`):")
            say("")
            table(bad[["stage", "step", "rc", "seconds"]], "failed_steps", nd=0)
        else:
            say(f"All {len(sp)} steps finished with exit code 0.")
            say("")
    env = read_json(Path(ARGS.res) / "env_report.json") if (Path(ARGS.res) / "env_report.json").exists() else None
    if env:
        gpu = env.get("gpu") or {}
        say(f"- Python {env.get('python')} on {env.get('platform')}")
        say(f"- GPU: {json.dumps(gpu)[:300]}")
        others = env.get("other_gpu_processes") or []
        if others:
            say(f"- Other GPU processes at check time: " +
                ", ".join(f"{o.get('name')} ({o.get('used_mib')} MiB)" for o in others))
        checks = pd.DataFrame(env.get("checks", []))
        if len(checks):
            say("")
            table(checks[["name", "status", "detail"]], "env_checks")
    say("")


def section_gpu_timeline(logs):
    mon, st = Path(logs) / "gpu_monitor.csv", Path(logs) / "stages.csv"
    if not mon.exists():
        return
    say("## 2. GPU use over the run")
    m = pd.read_csv(mon, skipinitialspace=True, on_bad_lines="skip")
    m["t"] = pd.to_datetime(m["timestamp"], format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
    for c in ("memory_used_mb", "util_pct", "power_w"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m = m.dropna(subset=["t", "memory_used_mb"])
    if m.empty:
        say("_no samples_")
        return
    stages = pd.read_csv(st) if st.exists() else pd.DataFrame()
    rows = []
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(m["t"], m["memory_used_mb"] / 1024, lw=0.8)
    ax[0].set_ylabel("GPU memory used (GB)\nincl. other users")
    ax[1].plot(m["t"], m["util_pct"], lw=0.6)
    ax[1].set_ylabel("GPU util (%)")
    for i, r in stages.iterrows():
        try:
            a = pd.Timestamp(datetime.fromisoformat(r["start"]).replace(tzinfo=None))
            b = pd.Timestamp(datetime.fromisoformat(r["end"]).replace(tzinfo=None))
        except Exception:  # noqa: BLE001
            continue
        w = m[(m["t"] >= a) & (m["t"] <= b)]
        base = r.get("gpu_used_before_mb")
        if len(w):
            rows.append({"stage": r["stage"], "minutes": (b - a).total_seconds() / 60,
                         "baseline_gb": base / 1024 if pd.notna(base) else np.nan,
                         "peak_gb": w["memory_used_mb"].max() / 1024,
                         "peak_above_baseline_gb": (w["memory_used_mb"].max() - base) / 1024 if pd.notna(base) else np.nan,
                         "mean_util_pct": w["util_pct"].mean(), "mean_power_w": w["power_w"].mean()})
        for k in (0, 1):
            ax[k].axvspan(a, b, alpha=0.08, color=f"C{i % 10}")
        ax[0].text(a, ax[0].get_ylim()[1] * 0.98, r["stage"], fontsize=7, va="top", rotation=90)
    fig.suptitle("GPU memory and utilisation during jobs/run_all.sh (shaded: stages)")
    fig.tight_layout()
    fig.savefig(FIGS / "gpu_timeline.png", dpi=140)
    plt.close(fig)
    say("Memory includes other users' processes on the shared card; `peak_above_baseline` subtracts what was "
        "in use when the stage started, which is this run's own footprint if the other job stayed constant.")
    say("")
    figure(FIGS / "gpu_timeline.png", "GPU timeline")
    table(pd.DataFrame(rows), "gpu_by_stage", nd=2)


def section_baseline(res, h200_53):
    say("## 3. Baseline: plain cosine threshold (149 questions, 460-query streams)")
    cands = sorted((f for f in Path(res).glob("*/*_baseline_summary.csv") if f.parent.name != "pipeline"),
                   key=lambda f: f.stat().st_mtime)   # <device>_<dtype>_<store>/, cuda_fp32_torch on the H200
    summ = cands[-1] if cands else None
    if not summ:
        say("_baseline stage not run_")
        return None
    df = pd.read_csv(summ)
    say(f"Source: `{rel(summ)}` ({df['seed'].nunique()} seeds).")
    say("")
    g = stream_rates(df, ["mode", "threshold"])
    g["threshold"] = g["threshold"].astype(object).where(g["threshold"].notna(), "")
    table(g, "baseline_cosine_149")
    if h200_53:
        s53 = newest(Path(h200_53) / "*_baseline_summary.csv")
        if s53:
            say("For reference, the earlier 53-question H200 baseline (212-query streams):")
            say("")
            g53 = stream_rates(pd.read_csv(s53), ["mode", "threshold"])
            table(g53[["mode", "threshold", "correct", "wrong", "precision", "reachable"]], "baseline_cosine_53")

    # per-stage latency at t = 0.85
    t85 = df[(df["mode"] == "cosine") & (np.isclose(pd.to_numeric(df["threshold"], errors="coerce"), 0.85))]
    rows = []
    for f in t85["result_file"]:
        p = resolve(f, res)
        j = read_json(p) if p else None
        if j:
            for sec, v in j["metrics"]["latency_breakdown"].items():
                if v:
                    rows.append({"stage": sec, "p50_ms": v["p50_s"] * 1000, "p95_ms": v["p95_s"] * 1000,
                                 "max_ms": v["max_s"] * 1000, "n": v["n"]})
    if rows:
        lat = pd.DataFrame(rows).groupby("stage", sort=False).mean().reset_index()
        say("Per-stage latency at t = 0.85 (mean over seeds of each seed's percentile; misses add a simulated 3 s):")
        say("")
        table(lat, "latency_breakdown_t085", nd=3)
    for png in sorted((summ.parent / "figures").glob("*.png")):
        say(f"- figure: [{png.name}]({rel(png)})")
    parity = Path(res) / "embeddings" / "parity_report.json"
    if parity.exists():
        say(f"- embedder precision parity: [{parity.name}]({rel(parity)})")
    say("")
    pts = g[g["mode"] == "cosine"].assign(setting=lambda d: "t=" + d["threshold"].astype(str))
    return pts[["setting", "correct", "wrong", "precision"]]


def section_scaling(res):
    d = Path(res) / "scaling"
    if not d.exists():
        return
    say("## 4. Scaling: lookup vs cache size, encoder throughput")
    for name in ("search", "embed"):
        f = d / f"{name}.csv"
        if f.exists():
            df = pd.read_csv(f)
            df.to_csv(TABLES / f"scaling_{name}.csv", index=False)
            say(f"**{name}.csv** ({len(df)} rows)")
            say("")
            table(df if len(df) <= 40 else df.head(40))
        png = d / f"{name}.png"
        if png.exists():
            say(f"- figure: [{png.name}]({rel(png)})")
    say("")


def section_scorer(res):
    say("## 5. Learned scorer (judge branch)")
    files = sorted(Path(res).glob("*_learned_c*_s*.json"))
    pts = None
    if files:
        rows = []
        for f in files:
            j = read_json(f)
            m = re.search(r"learned_c([\d.]+)_s(\d+)", f.name)
            if not j or not m:
                continue
            mt = j["metrics"]
            lb = mt["latency_breakdown"]
            rows.append({"cap": float(m.group(1)), "seed": int(m.group(2)), "queries": mt["queries"],
                         "hits": mt["hits"], "wrong_hits": mt["wrong_hits"], "hit_rate": mt["hit_rate"],
                         "max_possible_hit_rate": mt["max_possible_hit_rate"], "cache_errors": mt.get("cache_errors", 0),
                         "hit_p50_s": (lb.get("hit_total") or {}).get("p50_s"),
                         "lookup_mean_s": (lb.get("lookup") or {}).get("mean_s"),
                         "embed_mean": (lb.get("embed") or {}).get("mean_s")})
        df = pd.DataFrame(rows).drop_duplicates(["cap", "seed"], keep="last")
        g = stream_rates(df, ["cap"])
        say("Streams through the real cache with `configs/scorers/learned_149.json` at each certified cap:")
        say("")
        table(g, "learned_streams")
        pts = g.assign(setting=lambda d: "cap " + (d["cap"] * 100).round().astype(int).astype(str) + "%")
        pts = pts[["setting", "correct", "wrong", "precision"]]
    else:
        say("_learned streams not run_")
    hold = newest(Path(res) / "learned" / "*" / "summary.json")
    if hold:
        j = read_json(hold) or {}
        rows = [{"cap": cap, "method": meth, **vals}
                for cap, s in (j.get("holdout_summary") or {}).items() for meth, vals in s.items()]
        if rows:
            say("Held-out families (train on half the families, replay the other half; mean over folds):")
            say("")
            table(pd.DataFrame(rows), "learned_holdout")
        par = j.get("parity") or {}
        if par:
            prow = [{"setting": k, "pipeline_correct": (v.get("pipeline") or {}).get("correct"),
                     "pipeline_wrong": (v.get("pipeline") or {}).get("wrong"),
                     "offline_correct": (v.get("offline") or {}).get("correct"),
                     "offline_wrong": (v.get("offline") or {}).get("wrong"),
                     "lookup_ms": (v.get("pipeline") or {}).get("lookup_ms")} for k, v in par.items()]
            say("Parity, pipeline vs offline replay (should match):")
            say("")
            table(pd.DataFrame(prow), "learned_parity")
    for sub in ("scorers", "ltt"):
        f = newest(Path(res) / sub / "*" / "summary.json")
        if f:
            say(f"- {sub} summary: [{f.parent.name}/summary.json]({rel(f)})")
    say("")
    for sub, title in (("scorers_canon", "Canonical-cache scorer shortlist (no judge)"),
                       ("scorer_compare", "Scorers on the stream vs warm-cache protocols")):
        d = Path(res) / sub
        md = d / "summary.md"
        if md.exists():
            say(f"**{title}** ([{sub}/summary.md]({rel(md)})):")
            say("")
            # their own headings go one level below this report's sections
            say("\n".join("####" + ln.lstrip("#") if ln.startswith("#") else ln
                           for ln in md.read_text(encoding="utf-8").strip().splitlines()))
            say("")
        elif (d / "summary.json").exists():
            say(f"- {title}: [{sub}/summary.json]({rel(d / 'summary.json')})")
        for png in sorted((d / "plots").glob("*.png")):
            figure(png, png.stem)
    return pts


def section_judge(res, l4):
    say("## 6. LLM judge: precision / backend sweep (judge branch)")
    sums = sorted((Path(res) / "judge").glob("summary_*.csv"))
    if not sums:
        say("_judge stage not run_")
        return
    frames = []
    for f in sums:
        d = pd.read_csv(f)
        d.insert(0, "model", f.stem.replace("summary_", ""))
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    # gpu_used_mb is nvidia-smi for the whole card: subtract the memory in use when the judge stage started
    st = Path(ARGS.logs) / "stages.csv"
    if st.exists() and "gpu_used_mb" in df:
        s = pd.read_csv(st)
        s = s[s["stage"] == "judge"]
        if len(s):
            df["gpu_used_mb_own"] = df["gpu_used_mb"] - float(s.iloc[-1]["gpu_used_before_mb"])
    keep = [c for c in ("model", "tag", "auc", "spearman", "flips@0.5", "correct@1%", "correct@2%", "correct@5%",
                        "judge_rate@5%", "b1_p50_ms", "b1_p95_ms", "b5_p50_ms", "weights_mb", "gpu_used_mb_own")
            if c in df]
    table(df[keep], "judge_quant_h200")
    if l4:
        l4s = sorted((Path(l4) / "judge").glob("summary_*.csv"))
        if l4s:
            ldf = pd.concat([pd.read_csv(f).assign(model=f.stem.replace("summary_", "")) for f in l4s])
            cols = [c for c in ("correct@2%", "b1_p50_ms", "b1_p95_ms") if c in ldf and c in df]
            j = df[["model", "tag", *cols]].merge(ldf[["model", "tag", *cols]], on=["model", "tag"],
                                                  suffixes=("_h200", "_l4"))
            if "b1_p50_ms_h200" in j:
                j["b1_p50_speedup_vs_l4"] = j["b1_p50_ms_l4"] / j["b1_p50_ms_h200"]
            say("H200 vs the L4 runs (same scorer, same 149 questions; correct@2% should agree, latency should not):")
            say("")
            table(j, "judge_h200_vs_l4")
    for comp in sorted((Path(res) / "spike").glob("*/compare.txt")):
        txt = comp.read_text(encoding="utf-8", errors="replace")
        verdict = "PASS" if re.search(r'"PASS"\s*:\s*true', txt) else "check"
        say(f"- HF vs vLLM parity, {comp.parent.name}: **{verdict}** ([compare.txt]({rel(comp)}))")
    held = Path(res) / "heldout_summary.csv"
    if held.exists():
        say("")
        say("Held-out policy selection (pick on half the families, score on the other half):")
        say("")
        table(pd.read_csv(held), "judge_heldout")
    for png in sorted((Path(res) / "plots").rglob("*.png")):
        say(f"- figure: [{png.parent.name}/{png.name}]({rel(png)})")
    say("")


def section_pipeline(res, base_pts):
    say("## 7. Pipeline branch: verifiers, judge-min streams, warm-cache evals")
    p = Path(res) / "pipeline"
    if not p.exists():
        say("_pipeline stage not run_")
        return []
    pts_out = []
    sums = sorted(p.glob("*_baseline_summary.csv"))
    if sums:
        df = pd.concat([pd.read_csv(f) for f in sums], ignore_index=True)
        df["verifier"] = df["verifier"].fillna("none")
        df = df.drop_duplicates(["mode", "verifier", "threshold", "seed"], keep="last")
        g = stream_rates(df, ["mode", "verifier", "threshold"])
        g["verifier"] = g["verifier"].str.replace(r"judge-min:(\S+?)@", lambda m: f"judge-min({m.group(1).split('/')[-1]})@",
                                                  regex=True)
        g["verifier"] = g["verifier"].str.replace(r"@([0-9.eE+-]+)$", lambda m: f"@{float(m.group(1)):.3g}", regex=True)
        say("Streams (same 460-query streams as section 3; faiss CPU store):")
        say("")
        table(g, "pipeline_streams")
        cos = g[g["mode"] == "cosine"].copy()
        cols = ["setting", "correct", "wrong", "precision"]
        singles = []
        for ver, sub in cos.groupby("verifier"):
            if len(sub) > 1:      # a threshold sweep with this verifier: one curve over t
                pts_out.append((f"cosine + {ver}" if ver != "none" else "cosine (pipeline tree)",
                                sub.assign(setting=lambda d: "t=" + d["threshold"].astype(str))[cols]))
            else:
                singles.append(sub)
        if singles:               # one point per verifier setting (judge threshold sweep at fixed t): one curve
            one = pd.concat(singles)
            one["family"] = one["verifier"].str.split("@").str[0]
            for fam, sub in one.groupby("family"):
                sub = sub.assign(setting=lambda d: d["verifier"].str.split("@").str[-1].map(lambda x: f"@{x}")
                                 + ", t=" + d["threshold"].astype(str))
                pts_out.append((f"cosine + {fam} (verifier threshold sweep)", sub[cols]))
        # consistency: plain cosine here must equal section 3 at shared thresholds (same streams, same embedder)
        if base_pts is not None:
            mine = cos[cos["verifier"] == "none"].assign(setting=lambda d: "t=" + d["threshold"].astype(str))
            both = mine.merge(base_pts, on="setting", suffixes=("_pipeline", "_baseline"))
            if len(both):
                diff = (both["correct_pipeline"] - both["correct_baseline"]).abs().max()
                say(f"Consistency check, plain cosine pipeline tree vs section 3 at {len(both)} shared thresholds: "
                    f"max |difference in correct| = {diff:.4f} (0 expected; small values come from GPU vs CPU index ties).")
                say("")
    else:
        say("_no stream summaries_")
    fin = p / "final" / "summary.csv"
    if fin.exists():
        say("Warm-cache comparison, `eval_final` (family-grouped folds):")
        say("")
        table(pd.read_csv(fin), "pipeline_eval_final")
    rows = []
    for f in sorted(p.glob("diagnose/*/summary.json")):
        j = read_json(f) or {}
        base = {"tag": f.parent.name, "pairs": (j.get("pairs") or {}).get("n")}
        for name in ("cosine", "cosine+slots"):
            if isinstance(j.get(name), dict):
                rows.append({**base, "method": name, "correct": j[name].get("correct"), "wrong": j[name].get("wrong")})
        for name, v in (j.get("verifiers") or {}).items():
            rows.append({**base, "method": name, "correct": v.get("cv_correct"), "wrong": v.get("cv_wrong")})
    if rows:
        say("Judge / reranker diagnostic, cross-validated correct and wrong at the 5% cap:")
        say("")
        table(pd.DataFrame(rows), "pipeline_diagnostic")
    ver = p / "verifiers" / "sweep.csv"
    if ver.exists():
        say("Warm-cache verifier sweep (`eval_verifiers`, t = 0.80):")
        say("")
        table(pd.read_csv(ver), "pipeline_verifiers")
    for name in ("probes.txt", "adapter_summary.txt"):
        f = p / name
        if f.exists():
            say(f"**{name}**")
            say("```")
            say(f.read_text(encoding="utf-8", errors="replace").strip()[:6000])
            say("```")
    for png in sorted(p.rglob("*.png")):
        say(f"- figure: [{png.relative_to(p)}]({rel(png)})")
    say("")
    return pts_out


def section_cachebench(res):
    say("## 8. Semantic-cache benchmark suite")
    cm = Path(res) / "cache_metrics"
    rg = Path(res) / "regimes"
    if not cm.exists() and not rg.exists():
        say("_cachebench stage not run_")
        return
    summ = newest(rg / "*_regimes_summary.csv")
    if summ:
        df = pd.read_csv(summ)
        say(f"### 8a. Workload regimes (`{rel(summ)}`)")
        say("")
        say("Every hit is checked against the served entry's documents: **stale** = a document has a newer version, "
            "**unauthorized** = the user cannot read a document. Both must be 0 for SafeCache settings; "
            "`blocked_*` counts candidates the recheck stopped. Shares are of all queries, mean over seeds.")
        say("")
        g = df.groupby(["regime", "setting"], sort=False).agg(
            seeds=("seed", "nunique"), queries=("queries", "mean"), users=("users", "max"),
            hit_rate=("hit_rate", "mean"), correct=("correct", "mean"), wrong=("wrong_semantic", "mean"),
            stale_served=("stale_served", "sum"), unauthorized_served=("unauthorized_served", "sum"),
            blocked_stale=("blocked_stale", "mean"), blocked_access=("blocked_access", "mean"),
            reachable=("reachable", "mean"), missed=("missed_opportunities", "mean"),
            hit_p99_ms=("hit_p99_ms", "mean"), miss_overhead_p50_ms=("miss_overhead_p50_ms", "mean")).reset_index()
        bad = g[(g["stale_served"] > 0) | (g["unauthorized_served"] > 0)]
        safe_bad = bad[~bad["setting"].isin(["none", "exact"])]
        if len(safe_bad):
            say(f"**SAFETY INVARIANT VIOLATED** in {len(safe_bad)} regime/setting pairs (see table).")
        else:
            say("Safety invariant holds: no SafeCache setting served a stale or unauthorized answer.")
        say("")
        table(g, "regimes")
    if (cm / "operating_points.csv").exists():
        say("### 8b. Held-out operating points (pick the setting on half the families, score the other half)")
        say("")
        table(pd.read_csv(cm / "operating_points.csv"), "cm_operating_points")
    if (cm / "paired_tests.csv").exists():
        say("### 8c. Paired tests vs the reference method (McNemar, same queries in the same order)")
        say("")
        table(pd.read_csv(cm / "paired_tests.csv"), "cm_paired_tests", nd=4)
    if (cm / "metrics.csv").exists():
        m = pd.read_csv(cm / "metrics.csv")
        say("### 8d. Every setting: quality with 95% family-bootstrap CIs, latency tails")
        say("")
        cols = ["method", "setting", "seeds", "hit_rate", "correct", "correct_lo", "correct_hi", "wrong", "wrong_lo",
                "wrong_hi", "wrong_wilson_hi", "precision", "recall", "hit_p50_ms", "hit_p99_ms",
                "miss_overhead_p50_ms", "miss_overhead_p99_ms", "lookup_p99_ms"]
        table(m[[c for c in cols if c in m]], "cm_metrics")
    if (cm / "savings.csv").exists():
        sv = pd.read_csv(cm / "savings.csv")
        piv = sv[sv["miss_cost_s"] == 3].pivot_table(index=["method", "setting"], columns="penalty_s",
                                                       values="saved_per_query_s").reset_index()
        piv.columns = [f"saved_s_penalty_{c}" if isinstance(c, (int, float, np.integer)) else c for c in piv.columns]
        say("### 8e. Net time saved per query at a 3 s miss cost, by penalty per wrong answer (s)")
        say("")
        table(piv, "cm_savings_3s")
    if (cm / "wrong_hit_causes.csv").exists():
        say("### 8f. Where wrong hits come from (best setting within 5% wrong)")
        say("")
        table(pd.read_csv(cm / "wrong_hit_causes.csv"), "cm_wrong_causes", nd=0)
    for png in ("frontier_ci.png", "warmup.png"):
        if (cm / png).exists():
            say(f"![{png}]({rel(cm / png)})")
            say("")


def section_frontier(curves):
    say("## 0. Headline: correct vs unsafe answers, every method on the same streams")
    curves = [(n, d) for n, d in curves if d is not None and len(d)]
    if not curves:
        say("_nothing to compare yet_")
        return
    fig, ax = plt.subplots(figsize=(8, 5.5))
    best = []
    for i, (name, d) in enumerate(curves):
        d = d.sort_values("wrong")
        ax.plot(d["wrong"] * 100, d["correct"] * 100, "o-", ms=4, lw=1.2, label=name, color=f"C{i % 10}")
        best += best_at_caps(d, name)
    for cap in CAPS:
        ax.axvline(cap * 100, ls="--", lw=0.8, color="grey")
        ax.text(cap * 100, ax.get_ylim()[1], f" {cap:.0%}", fontsize=8, va="top", color="grey")
    ax.set_xlabel("wrong answers served (% of all queries)")
    ax.set_ylabel("correct answers served from cache (% of all queries)")
    ax.set_title("Each point = one setting, mean over seeds (149 questions, 460-query streams)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "frontier_all_methods.png", dpi=150)
    plt.close(fig)
    say("Best correct-hit share with mean wrong share under each cap. Settings are picked on the same streams they "
        "are scored on, so this is optimistic; the held-out table below (section 8b) is the one to quote.")
    say("")
    table(pd.DataFrame(best), "headline_best_at_cap")
    figure(FIGS / "frontier_all_methods.png", "frontier")


# ------------------------------------------------------------------ judge-branch sweeps (canon / bands / diagnostic)
CANON_CAPS = ("0.01", "0.02", "0.05")


def canon_runs(folder):
    """Newest *_canon.json per (model, precision tag) in folder -> list of dicts."""
    best, speed = {}, {}
    for f in sorted(Path(folder).glob("*_canon.json")):
        j = read_json(f)
        if j:
            key = (j["judge"]["model"], j["judge"]["tag"])
            best[key] = (f, j)
            if (j.get("scoring_speed") or {}).get("pairs_per_s"):
                speed[key] = j["scoring_speed"]["pairs_per_s"]
    # a re-run reads its scores from the cache and measures no throughput: keep the last measured one
    for key, (f, j) in best.items():
        if not (j.get("scoring_speed") or {}).get("pairs_per_s") and key in speed:
            j["scoring_speed"] = {"pairs_per_s": speed[key], "from_earlier_run": True}
    return list(best.values())


PREQUANT = re.compile(r"-(AWQ|GPTQ-Int\d)$", re.I)


def base_and_tag(jd):
    """Pre-quantized repos (Qwen3-4B-AWQ, ...-GPTQ-Int4) are compared with their base model:
    model Qwen3-4B, precision vllm-awq-fp16 (AWQ) / vllm-gptq-fp16 (GPTQ-Int4)."""
    name = jd["model"].split("/")[-1]
    m = PREQUANT.search(name)
    if not m:
        return name, jd["tag"]
    suffix = m.group(1)
    tag = jd["tag"] if "gptq" not in jd["tag"] or suffix.upper() == "AWQ" else f"{jd['tag']} ({suffix})"
    return name[:m.start()], tag


def canon_tables(runs):
    sysrows, qrows = [], []
    for f, j in runs:
        jd, lat, q = j["judge"], j.get("latency") or {}, j.get("quality") or {}
        model, tag = base_and_tag(jd)
        sysrows.append({"model": model, "precision": tag, "backend": jd["backend"],
                        # vLLM runs in its own worker and pre-allocates its whole share: torch's counter here is ~0
                        "weights_mb": jd.get("weights_mb"),
                        "peak_alloc_mb": lat.get("torch_peak_alloc_mb") if jd["backend"] == "hf" else None,
                        "b1_p50_ms": lat.get("batch1_p50_ms"), "b1_p95_ms": lat.get("batch1_p95_ms"),
                        "b1_p99_ms": lat.get("batch1_p99_ms"), "b5_p50_ms": lat.get("batch5_p50_ms"),
                        "pairs_per_s": (j.get("scoring_speed") or {}).get("pairs_per_s"),
                        "gpu_util_before_pct": lat.get("gpu_util_before_timing_pct"),
                        "auc_vs_lookalike": q.get("auc_judge_vs_lookalike"),
                        "auc_cosine_vs_lookalike": q.get("auc_cosine_vs_lookalike"), "file": f.name})
        for sc, v in (j.get("scorers") or {}).items():
            for kind in ("scorer_alone", "scorer_plus_judge"):
                h = (v.get(kind) or {}).get("held_out") or {}
                row = {"model": model, "precision": tag, "scorer": sc, "with": kind}
                for c in CANON_CAPS:
                    hc = h.get(c) or {}
                    row[f"correct@{float(c):.0%}"] = hc.get("correct")
                    row[f"wrong@{float(c):.0%}"] = hc.get("wrong")
                    row[f"calls@{float(c):.0%}"] = hc.get("judge_calls")
                qrows.append(row)
    return pd.DataFrame(sysrows), pd.DataFrame(qrows)


def section_canon(res, l4):
    say("## 9. Judge on the shortlisted scorers, canonical cache (models x precisions)")
    runs = canon_runs(Path(res) / "judge_canon")
    if not runs:
        say("_canon stage not run_")
        say("")
        return None, None
    sysdf, qdf = canon_tables(runs)
    say("Protocol (scripts/eval_judge_canon.py): cache = canonical question of every question, queries = the "
        "paraphrases; the same (query, candidate) pairs for every model and precision. Latency = judge forward pass, "
        "batch 1 (and 5), GPU synchronized; `peak_alloc_mb` = torch peak allocated (HF only: vLLM reserves its "
        "`judge.gpu_memory_utilization` share of the card up front, 0.11 on the shared H200, whatever the model size). "
        "`pairs_per_s` = scoring throughput at batch 16 over all pairs.")
    say("")
    table(sysdf.drop(columns=["file"]).sort_values(["model", "precision"]), "canon_system")
    say("Held-out correct / wrong share of all queries, thresholds picked on the other look-alike families:")
    say("")
    table(qdf.sort_values(["model", "precision", "scorer", "with"]), "canon_quality")
    if l4:
        l4runs = canon_runs(Path(l4) / "judge_canon")
        if l4runs:
            ls, lq = canon_tables(l4runs)
            j = sysdf.merge(ls, on=["model", "precision"], suffixes=("_h200", "_l4"))
            if len(j):
                j["b1_p50_speedup_vs_l4"] = j["b1_p50_ms_l4"] / j["b1_p50_ms_h200"]
                j["pairs_per_s_ratio_vs_l4"] = j["pairs_per_s_h200"] / j["pairs_per_s_l4"]
                say("H200 vs L4, same runs (quality should agree; latency should not):")
                say("")
                table(j[["model", "precision", "b1_p50_ms_h200", "b1_p50_ms_l4", "b1_p50_speedup_vs_l4",
                         "pairs_per_s_h200", "pairs_per_s_l4", "pairs_per_s_ratio_vs_l4",
                         "auc_vs_lookalike_h200", "auc_vs_lookalike_l4"]], "canon_h200_vs_l4")
    # the team's Part C analysis (canon_heldout, plot_canon_*, table_canon_best_config, variants, floor)
    D = Path(res) / "judge_canon"
    for sub, title in (("summary", "Part C analysis (team scripts)"), ("summary_quant", "Part C, AWQ / GPTQ runs")):
        mds = [D / sub / n for n in ("top_settings.md", "best_config.md", "variants.md", "blend_floor.md")
               if (D / sub / n).exists()]
        if mds:
            say(f"**{title}:** " + ", ".join(f"[{m.name}]({rel(m)})" for m in mds) +
                (f", [heldout.csv]({rel(D / sub / 'heldout.csv')})" if (D / sub / "heldout.csv").exists() else ""))
            say("")
        if (D / sub / "top_settings.md").exists():
            say("\n".join("####" + ln.lstrip("#") if ln.startswith("#") else ln
                           for ln in (D / sub / "top_settings.md").read_text(encoding="utf-8").strip().splitlines()))
            say("")
    for sub in ("plots", "plots_quant"):
        for png in sorted((D / sub).glob("*.png")):
            figure(png, f"{sub}/{png.stem}")
    return sysdf, qdf


def section_bands(res):
    say("## 10. Judge quality per cosine band")
    best = {}
    for f in sorted((Path(res) / "bands").glob("*_bands.json")):
        j = read_json(f)
        if j:
            best[(j["judge"]["model"], j["judge"]["tag"])] = j
    if not best:
        say("_bands stage not run_")
        say("")
        return
    rows = []
    for (m, tag), j in best.items():
        for band, mt in (j.get("metrics") or {}).items():
            jd, cs = mt.get("judge") or {}, mt.get("cosine") or {}
            rows.append({"model": m.split("/")[-1], "precision": tag, "band": band,
                         "n_paraphrase": (mt.get("n") or {}).get("paraphrase"),
                         "n_lookalike": (mt.get("n") or {}).get("look-alike"),
                         "judge_auc": jd.get("auc_vs_lookalike"), "cosine_auc": cs.get("auc_vs_lookalike"),
                         "judge_tpr@5%fpr": jd.get("tpr_at_fpr5"), "cosine_tpr@5%fpr": cs.get("tpr_at_fpr5"),
                         "judge_tpr@1%fpr": jd.get("tpr_at_fpr1"), "cosine_tpr@1%fpr": cs.get("tpr_at_fpr1"),
                         "pairs_per_s": (j.get("scoring_speed") or {}).get("pairs_per_s")})
    say("Per-pair rates within a class on a stratified sample (not shares of queries; not comparable with "
        "sections 6 and 9). Same sampled pairs for every model and precision.")
    say("")
    table(pd.DataFrame(rows).sort_values(["band", "model", "precision"]), "bands")
    for png in sorted((Path(res) / "bands" / "plots").glob("*.png")):
        figure(png, png.stem)


def section_diagnostic(res):
    say("## 11. Warm-cache diagnostic: cosine + slots + judge")
    f = Path(res) / "diagnose" / "summary.csv"
    if not f.exists():
        say("_diagnostic stage not run_")
        say("")
        return
    say("Every other phrasing is cached; `cv_correct` / `cv_wrong` use thresholds picked on other families "
        "(the honest numbers), `correct_at_cap` is in-sample. Protocol differs from sections 6 and 9.")
    say("")
    table(pd.read_csv(f), "diagnostic")


def section_profile(res):
    say("## 12. Profiling: where the time goes")
    d = Path(res) / "profile"
    if not (d / "timings.csv").exists():
        say("_profile stage not run_")
        say("")
        return None
    pk = read_json(d / "peaks.json") or {}
    peaks = {k: v for k, v in pk.items() if isinstance(v, (int, float))}
    if peaks:
        say("Measured on this GPU (shared card: includes interference from other jobs): " +
            ", ".join(f"`{k}` = {fmt(v, 1)}" for k, v in peaks.items()))
        say("")
    t = pd.read_csv(d / "timings.csv")
    say("Per-stage latency (ms). Hit path = warm cache, one paraphrase per query, GPU synchronized; "
        "judge rows = one HF forward pass over `batch` pairs.")
    say("")
    table(t, "profile_timings")
    if (d / "roofline.csv").exists():
        r = pd.read_csv(d / "roofline.csv")
        cols = [c for c in ("component", "batch", "tokens", "seconds", "intensity", "achieved_tflops",
                            "achieved_weight_gbs") if c in r]
        say("Roofline points (FLOPs ~ 2 x params x tokens, bytes ~ weights read once: estimates):")
        say("")
        table(r[cols], "profile_roofline")
    for png in ("hit_path.png", "roofline.png"):
        if (d / png).exists():
            figure(d / png, png)
    traces = sorted((d / "traces").glob("*.json"))
    if traces:
        say("torch.profiler traces (open in https://ui.perfetto.dev): " +
            ", ".join(f"[{x.name}]({rel(x)})" for x in traces))
        say("")
    return t


def section_deliverables(canon_sys, canon_q, prof):
    """README section 4 / slides 9-11: baseline vs optimized, numbers only."""
    say("## 13. Baseline vs optimized (README section 4, slides 9-11)")
    if canon_sys is None or not len(canon_sys):
        say("_needs the canon stage_")
        say("")
        return
    say("Baseline per model = HF transformers fp16 (`hf-none-fp16`). Ratios > 1 mean better than that baseline "
        "(speedup = baseline p50 / p50; memory saving = baseline / value). Task metric = held-out correct share at "
        "<= 2% wrong, `learned LR+slots` + judge; delta in percentage points vs the baseline precision.")
    say("")
    q = canon_q[(canon_q["scorer"] == "learned LR+slots") & (canon_q["with"] == "scorer_plus_judge")] \
        if canon_q is not None and len(canon_q) else pd.DataFrame()
    rows = []
    for m, g in canon_sys.groupby("model"):
        base = g[g["precision"] == "hf-none-fp16"]
        b = base.iloc[0] if len(base) else None
        qb = q[(q["model"] == m) & (q["precision"] == "hf-none-fp16")]["correct@2%"]
        qb = float(qb.iloc[0]) if len(qb) else None
        for _, r in g.iterrows():
            qr = q[(q["model"] == m) & (q["precision"] == r["precision"])]["correct@2%"]
            qr = float(qr.iloc[0]) if len(qr) else None
            rows.append({
                "model": m, "precision": r["precision"],
                "role": "baseline" if r["precision"] == "hf-none-fp16" else "optimized",
                "correct@2%": qr, "delta_pp": (100 * (qr - qb)) if (qr is not None and qb is not None) else None,
                "auc_vs_lookalike": r["auc_vs_lookalike"], "b1_p50_ms": r["b1_p50_ms"], "b1_p99_ms": r["b1_p99_ms"],
                "pairs_per_s": r["pairs_per_s"], "peak_alloc_mb": r["peak_alloc_mb"], "weights_mb": r["weights_mb"],
                "speedup_p50": (b["b1_p50_ms"] / r["b1_p50_ms"]) if b is not None else None,
                "throughput_x": (r["pairs_per_s"] / b["pairs_per_s"]) if b is not None else None,
                "memory_saving_x": (b["peak_alloc_mb"] / r["peak_alloc_mb"])
                if b is not None and r["peak_alloc_mb"] else None})
    order = ["hf-none-fp16", "hf-int8-fp16", "hf-nf4-fp16", "vllm-none-fp16", "vllm-fp8-fp16"]
    df = pd.DataFrame(rows)
    df["_o"] = df["precision"].map(lambda t: order.index(t) if t in order else len(order))
    df = df.sort_values(["model", "_o", "precision"]).drop(columns="_o")
    table(df, "baseline_vs_optimized")
    # trade-off figure: latency vs task metric, one colour per model, one marker per precision
    if len(df) and df["correct@2%"].notna().any():
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
        marks = {"hf-none-fp16": "o", "hf-int8-fp16": "s", "hf-nf4-fp16": "D", "vllm-none-fp16": "^", "vllm-fp8-fp16": "v"}
        for i, (m, g) in enumerate(df.groupby("model")):
            for _, r in g.iterrows():
                mk = marks.get(r["precision"], "x")
                axs[0].scatter(r["b1_p50_ms"], 100 * (r["correct@2%"] or np.nan), color=f"C{i}", marker=mk, s=40)
                axs[1].scatter(r["peak_alloc_mb"], 100 * (r["correct@2%"] or np.nan), color=f"C{i}", marker=mk, s=40)
            axs[0].plot([], [], color=f"C{i}", lw=6, label=m)
        for k, v in marks.items():
            axs[1].scatter([], [], marker=v, color="grey", label=k)
        axs[0].set_xlabel("judge latency p50, batch 1 (ms)")
        axs[1].set_xlabel("judge peak allocated GPU memory (MB)")
        for a in axs:
            a.set_ylabel("held-out correct @ <=2% wrong (%)")
            a.grid(alpha=0.3)
            a.set_xscale("log")
            a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axs[0].legend(fontsize=7, title="model", title_fontsize=7)
        axs[1].legend(fontsize=7, title="precision", title_fontsize=7)
        fig.suptitle("Judge precision / backend: speed and memory vs task metric (canonical cache)")
        fig.tight_layout()
        fig.savefig(FIGS / "tradeoff_latency_memory_vs_correct.png", dpi=150)
        plt.close(fig)
        figure(FIGS / "tradeoff_latency_memory_vs_correct.png", "trade-off")
    if prof is not None and len(prof):
        e = prof[prof["stage"].isin(["embed", "lookup", "recheck", "hit"])]
        if len(e):
            say("Embedder precision on the hit path (fp32 = baseline):")
            say("")
            table(e.pivot_table(index="stage", columns="embed_dtype", values="p50_ms").reset_index(),
                  "embed_precision_p50")


# ------------------------------------------------------------------ warm / cold experiments (configs/experiments/*.yaml)
CAP_PCTS = (1.0, 2.0, 5.0)


def warm_heldout(res, top_k=5):
    f = Path(res) / "warm" / "w2_families_judge" / f"top{top_k}" / "heldout.csv"
    return pd.read_csv(f) if f.exists() else None


def section_summary(res):
    """Baseline vs best improvement for both protocols, at the 2% wrong-hit budget (warm) / same streams (cold)."""
    rows = []
    w0 = read_json(Path(res) / "warm" / "w0_baseline_cosine_top3" / "summary.json") \
        if (Path(res) / "warm" / "w0_baseline_cosine_top3" / "summary.json").exists() else None
    h = warm_heldout(res, 3)
    if w0 and h is not None:
        c = w0["scorers"]["cosine"]["held_out"]["0.02"]
        rows.append({"protocol": "warm (canonical cache, 311 paraphrases)", "role": "baseline 1",
                     "setup": "cosine, top-3", "correct %": 100 * c["correct"], "wrong %": 100 * c["wrong"],
                     "judge calls / query": 0.0})
        b = h[(h.model == "Qwen3-4B") & (h.method == "scorer+judge") & (h.cap == 2.0)].sort_values("correct").tail(1)
        for _, r in b.iterrows():
            rows.append({"protocol": "warm (canonical cache, 311 paraphrases)", "role": "best improvement",
                         "setup": f"{r.scorer} + Qwen3-4B judge ({r.family}), top-3", "correct %": r.correct,
                         "wrong %": r.wrong, "judge calls / query": r.calls})
    f = Path(res) / "cold" / "c1_families_judge" / "top3" / "replay_runs.csv"
    if f.exists():
        d = pd.read_csv(f, dtype={"capacity": str})
        d = d[(d.workload == "bench") & (d.spot == "none")].groupby("setup").mean(numeric_only=True)
        for setup, role, label in (("cosine@0.87", "baseline 2", "cosine @ 0.87, top-3"),
                                   ("ours", "best improvement", "cosine+slots + Qwen3-4B judge, top-3")):
            if setup in d.index:
                r = d.loc[setup]
                rows.append({"protocol": "cold (empty cache, 460-query streams)", "role": role, "setup": label,
                             "correct %": 100 * r.all_correct, "wrong %": 100 * r.all_wrong,
                             "judge calls / query": r.judge_calls_per_query})
    if not rows:
        return
    say("## Summary: baselines and the best improvement")
    say("Warm: held-out correct and wrong hits as % of queries at a 2% wrong-hit budget (5 folds by look-alike "
        "family). Cold: % of all queries on the 460-query streams, mean over seeds. Details in sections A and B.")
    say("")
    table(pd.DataFrame(rows), "summary_baselines", nd=1)


def section_warm(res):
    root = Path(res) / "warm"
    say("## A. Warm cache: Baseline 1 (cosine, top-3) and improvements")
    if not root.exists():
        say("_not run: `python -m scripts.run_experiment configs/experiments/w*.yaml --cpu-only`_")
        say("")
        return
    say("Cache = the 149 canonical questions; queries = 311 paraphrases. Held-out: the operating point is picked on 4 "
        "of 5 look-alike-family folds and scored on the 5th. Cells are % of queries.")
    say("")
    s = root / "w1_scorer_families" / "summary.json"
    if s.exists():
        j = read_json(s)
        rows = []
        for name, r in j["scorers"].items():
            row = {"scorer": name, f"recall@{r['top_k']} %": 100 * r["recall"]}
            for cap in ("0.01", "0.02", "0.05"):
                row[f"correct@{float(cap):.0%}"] = 100 * r["held_out"][cap]["correct"]
                row[f"wrong@{float(cap):.0%}"] = 100 * r["held_out"][cap]["wrong"]
            rows.append(row)
        say(f"### A0–A1. Baseline and scorer families (W0, W1; top-{j['top_k']}, no judge)")
        say("`cosine` is Baseline 1. The two best at the 2% budget feed the judge (`top_scorers.json`).")
        say("")
        table(pd.DataFrame(rows).sort_values("correct@2%", ascending=False), "warm_scorer_families", nd=1)
        figure(root / "w1_scorer_families" / "plots" / "scorers_frontier.png", "scorer families")
    for k in (5, 3):
        h = warm_heldout(res, k)
        if h is None:
            continue
        h = h[(h.model == "Qwen3-4B") & h.cap.isin(CAP_PCTS) & h.method.isin(["scorer", "judge", "scorer+judge"])]
        p = h.pivot_table(index=["scorer", "method"], columns="cap", values="correct").reset_index()
        p.columns = [c if isinstance(c, str) else f"correct@{c:g}%" for c in p.columns]
        say(f"### A2. Scorer + judge (W2, Qwen3-4B vLLM fp16, top-{k})")
        say("`scorer+judge` = blend or band, whichever wins on the training folds.")
        say("")
        table(p, f"warm_families_judge_top{k}", nd=1)
    figure(root / "w2_families_judge" / "families_judge_Qwen3-4B.png", "families with and without the judge")
    say("### A3. Prompt variants and stored phrasings (W3)")
    say("Needs a GPU (`configs/experiments/w3_prompt_variants.yaml`); see section 7 when it has run.")
    say("")
    say("### A4. Judge quantization (W4): sections 9 and 13 below (`results/h200_149/judge_canon`).")
    say("")
    g = sorted(root.glob("w5_blend_band/gate3_*.json"))
    if g:
        j = read_json(g[-1])
        say("### A5. Blend vs band operating point (W5)")
        say(f"Judge {j['judge']['model']} ({j['judge']['reference_tag']}), {j['scorer']}, wrong-hit cap "
            f"{j['wrong_hit_cap']:.0%}.")
        say("")
        table(pd.DataFrame([{"policy": "blend", **j["blend"], **j["blend_fit"]},
                            {"policy": "band", **j["band"], **j["band_fit"]}]), "warm_blend_band", nd=3)
    a = sorted(root.glob("w6_checks_ablation/*/summary.csv"))
    if a:
        d = pd.read_csv(a[-1])
        d = d[d.judge == "none"]
        p = d.pivot_table(index=["filter", "scorer"], columns="cap", values="cv_correct").reset_index()
        p = p.rename(columns={"scorer": "learned scorer"})
        p.columns = [c if isinstance(c, str) else f"correct@{c:.0%}" for c in p.columns]
        for c in p.columns[2:]:
            p[c] = 100 * p[c]
        say("### A6. Checks ablation without a judge (W6, held-out)")
        say("`fam_oracle` uses the true look-alike families (an upper bound); `fam_auto` finds them automatically.")
        say("")
        table(p, "warm_checks_ablation", nd=1)


def section_cold(res):
    root = Path(res) / "cold"
    say("## B. Cold cache: Baseline 2 (cosine, top-3) and improvements")
    if not root.exists():
        say("_not run: `python -m scripts.run_experiment configs/experiments/c*.yaml --cpu-only`_")
        say("")
        return
    say("The cache starts empty and fills as queries miss. bench = 460-query streams (every phrasing once); zipf = "
        "5,000 queries with popularity shifts and a size limit, counted after the first 1,000.")
    say("")
    s = newest(root / "c0_baseline_cosine_top3" / "*_baseline_summary.csv")
    if s:
        d = pd.read_csv(s)
        d = d[d["mode"] == "cosine"].copy()
        d["correct %"] = 100 * (d.hits - d.wrong_hits) / d.queries
        d["wrong %"] = 100 * d.wrong_hits / d.queries
        t = d.groupby("threshold")[["correct %", "wrong %"]].mean().reset_index()
        t["threshold"] = t["threshold"].map(lambda v: f"{v:.2f}")
        say(f"### B0. Baseline 2: cosine threshold sweep, top-3 (C0, {d.seed.nunique()} seeds)")
        say("")
        table(t, "cold_baseline_cosine_top3", nd=1)
        figure(root / "c0_baseline_cosine_top3" / "figures" / "2_precision_vs_coverage.png", "cosine sweep")
    for k in (5, 3):
        f = root / "c1_families_judge" / f"top{k}" / "replay_runs.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, dtype={"capacity": str})
        b = d[(d.workload == "bench") & (d.spot == "none")].groupby("setup", sort=False).mean(numeric_only=True)
        t = pd.DataFrame({"correct %": 100 * b.all_correct, "wrong %": 100 * b.all_wrong,
                          "judge calls / query": b.judge_calls_per_query,
                          "saved s / query": b.all_saved_s_per_query}).reset_index()
        say(f"### B1–B2. Families with and without the judge (C1, bench, top-{k}, {d.seed.nunique()} seeds)")
        say("No judge: `cosine@0.87`, `cosine+slots@0.87`, learned `scorer` with the automatic look-alike check "
            "(`family_auto`). With the Qwen3-4B judge (min of both prompts): `baseline` = cosine + judge, "
            "`judge4B@2%` = the same with a stricter P(Yes) threshold, `ours` = cosine + slots + judge.")
        say("")
        table(t, f"cold_families_judge_top{k}", nd=2)
    figure(root / "c1_families_judge" / "plots" / "cold_bench.png", "cold bench")
    figure(root / "c1_families_judge" / "plots" / "cold_capacity.png", "cache hold")
    f = root / "c2_capacity_spotchecks" / "judge_spotchecks" / "replay_runs.csv"
    if f.exists():
        d = pd.read_csv(f, dtype={"capacity": str})
        b = d[d.workload == "bench"].groupby(["setup", "spot"], sort=False).mean(numeric_only=True)
        t = pd.DataFrame({"correct %": 100 * b.all_correct, "wrong %": 100 * b.all_wrong,
                          "spot-checked %": 100 * b.all_spot_checked,
                          "saved s / query": b.all_saved_s_per_query}).reset_index()
        say("### B5–B6. Cache hold %, eviction and spot checks (C2)")
        say("")
        table(t, "cold_spotchecks", nd=2)
        for p in ("cold_spotchecks.png", "cold_policies_scorer_slots_family_auto.png"):
            figure(root / "c2_capacity_spotchecks" / "plots" / p, p[:-4])
    lat = root / "c3_judge_precision_latency" / "plots" / "cold_latency.png"
    if lat.exists():
        say("### B7. Latency, TTFT and memory on the H200 (C3)")
        say("Batch-1 judge time per candidate is the time to the first (and only) token the judge needs.")
        say("")
        figure(lat, "cold latency")


# ------------------------------------------------------------------ main
def main():
    global OUT, TABLES, FIGS, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/h200_149")
    ap.add_argument("--logs", default="logs/h200_149")
    ap.add_argument("--l4", help="L4 results folder to compare the judge sweep against, e.g. results/gcp_l4_149")
    ap.add_argument("--h200-53", help="earlier 53-question baseline folder, e.g. results/h200/cuda_fp32_torch")
    ARGS = ap.parse_args()
    OUT = Path(ARGS.res) / "report"
    TABLES, FIGS = OUT / "tables", OUT / "figures"
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    body_start = len(LINES)
    section_warm(ARGS.res)
    section_cold(ARGS.res)
    section_run(ARGS.logs)
    section_gpu_timeline(ARGS.logs)
    base_pts = section_baseline(ARGS.res, ARGS.h200_53)
    section_scaling(ARGS.res)
    learned_pts = section_scorer(ARGS.res)
    section_judge(ARGS.res, ARGS.l4)
    pipe_curves = section_pipeline(ARGS.res, base_pts)
    section_cachebench(ARGS.res)
    canon_sys, canon_q = section_canon(ARGS.res, ARGS.l4)
    section_bands(ARGS.res)
    section_diagnostic(ARGS.res)
    prof = section_profile(ARGS.res)
    section_deliverables(canon_sys, canon_q, prof)
    body = LINES[body_start:]
    del LINES[body_start:]

    say(f"# SafeCache on the H200: results report")
    say("")
    say(f"Generated {datetime.now():%Y-%m-%d %H:%M} from `{ARGS.res}` and `{ARGS.logs}` by `jobs/make_report.py`. "
        "Tables are also saved as CSV in `tables/`.")
    say("")
    section_summary(ARGS.res)
    section_frontier([("cosine (baseline)", base_pts), ("learned scorer", learned_pts), *pipe_curves])
    ops = Path(ARGS.res) / "cache_metrics" / "operating_points.csv"
    if ops.exists():
        o = pd.read_csv(ops)
        say("Held-out version (the number to quote): setting picked on half the question families, scored on the "
            "other half, 200 random splits; `budget_violated` = share of splits whose test wrong share exceeded the budget.")
        say("")
        table(o[["method", "wrong_budget", "test_correct", "test_correct_lo", "test_correct_hi", "test_wrong",
                 "budget_violated", "most_picked"]])
    LINES.extend(body)
    (OUT / "REPORT.md").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'REPORT.md'}  ({len(list(TABLES.glob('*.csv')))} tables, {len(list(FIGS.glob('*.png')))} figures)")


if __name__ == "__main__":
    ARGS = None
    main()
