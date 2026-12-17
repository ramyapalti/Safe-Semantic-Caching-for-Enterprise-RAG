"""Experiment-tracking export of one run_all.sh results folder: a static dashboard and, optionally, Weights & Biases.

Every result becomes one "run" with a group, tags (`baseline` or `optimized`, plus the component), its configuration
and its summary metrics; the GPU monitor becomes a system-metrics run (memory, utilization, power over time).

  # static export only (works on the server, no account needed) -> <res>/dashboard/{index.html, runs.csv, ...}
  python jobs/export_dashboard.py --res results/h200_149 --logs logs/h200_149
  # also upload to a public W&B project (on the laptop, after `wandb login`; make the project public in its settings)
  python jobs/export_dashboard.py --res results/h200_149 --logs logs/h200_149 --wandb safecache-hpml --entity <team>

Baseline / optimized tags (README template section 7):
  cache policy   plain cosine threshold = baseline; learned scorer, scorer + judge = optimized
  judge          HF transformers fp16 = baseline; int8 / nf4 / vLLM fp16 / vLLM fp8 = optimized
  embedder       fp32 = baseline; bf16 / fp16 = optimized
  warm / cold    Baseline 1 (warm) and Baseline 2 (cold) = plain cosine on the top-3 candidates; scorer families,
                 + judge, spot checks = optimized. Tagged `warm` or `cold` as well.
Reads the CSV tables jobs/make_report.py writes (<res>/report/tables), so run the report first.
"""
import argparse
import html
import json
import shutil
from pathlib import Path

import pandas as pd


def read_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def num(v):
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


def clean(d):
    return {k: (num(v) if num(v) is not None else v) for k, v in d.items() if v is not None and v == v}


def collect(res, logs):
    res, runs = Path(res), []
    tables = res / "report" / "tables"

    def tab(name):
        f = tables / f"{name}.csv"
        return pd.read_csv(f) if f.exists() else None

    # cache policy: cosine threshold sweep (baseline) and learned scorer streams (optimized)
    b = tab("baseline_cosine_149")
    if b is not None:
        tcol = next((c for c in ("threshold", "t") if c in b), None)
        for _, r in b.iterrows():
            t = r[tcol] if tcol else "?"
            runs.append({"name": f"cosine t={t}", "group": "cache-policy", "tags": ["baseline", "cache-policy"],
                         "config": {"policy": "cosine", "threshold": num(t)}, "summary": clean(r.to_dict())})
    ls = tab("learned_streams")
    if ls is not None:
        for _, r in ls.iterrows():
            runs.append({"name": f"learned cap={r.get('cap')}", "group": "cache-policy",
                         "tags": ["optimized", "cache-policy"], "config": {"policy": "learned", "cap": num(r.get("cap"))},
                         "summary": clean(r.to_dict())})
    ops = res / "cache_metrics" / "operating_points.csv"
    if ops.exists():
        o = pd.read_csv(ops)
        for m, g in o.groupby("method"):
            summ = {}
            for _, r in g.iterrows():
                k = f"{float(r['wrong_budget']):.0%}"
                summ.update({f"heldout_correct@{k}": num(r.get("test_correct")),
                             f"heldout_wrong@{k}": num(r.get("test_wrong")),
                             f"budget_violated@{k}": num(r.get("budget_violated"))})
            runs.append({"name": f"operating points: {m}", "group": "cache-policy-heldout",
                         "tags": ["baseline" if m.startswith("cosine") else "optimized", "cache-policy"],
                         "config": {"policy": m}, "summary": clean(summ)})

    # judge: canonical-cache sweep, one run per (model, precision): the newest file, as in the report
    newest = {}
    for f in sorted((res / "judge_canon").glob("*_canon.json")):
        j = read_json(f)
        if j:
            newest[(j["judge"]["model"], j["judge"]["tag"])] = (f, j)
    for f, j in newest.values():
        jd, lat, q = j["judge"], j.get("latency") or {}, j.get("quality") or {}
        summ = {"latency_b1_p50_ms": lat.get("batch1_p50_ms"), "latency_b1_p95_ms": lat.get("batch1_p95_ms"),
                "latency_b1_p99_ms": lat.get("batch1_p99_ms"), "latency_b5_p50_ms": lat.get("batch5_p50_ms"),
                "throughput_pairs_per_s": (j.get("scoring_speed") or {}).get("pairs_per_s"),
                "peak_alloc_mb": lat.get("torch_peak_alloc_mb"), "weights_mb": jd.get("weights_mb"),
                "gpu_util_before_pct": lat.get("gpu_util_before_timing_pct"),
                "auc_vs_lookalike": q.get("auc_judge_vs_lookalike"), "auc_vs_all": q.get("auc_judge_vs_all")}
        for sc, v in (j.get("scorers") or {}).items():
            for kind in ("scorer_alone", "scorer_plus_judge"):
                for cap, h in ((v.get(kind) or {}).get("held_out") or {}).items():
                    key = f"{sc}/{'judge' if kind == 'scorer_plus_judge' else 'alone'}@{float(cap):.0%}"
                    summ[f"{key}/correct"] = h.get("correct")
                    summ[f"{key}/wrong"] = h.get("wrong")
        runs.append({"name": f"canon {jd['model'].split('/')[-1]} {jd['tag']}", "group": "judge-canon",
                     "tags": ["baseline" if jd["tag"] == "hf-none-fp16" else "optimized", "judge", jd["backend"]],
                     "config": {k: jd.get(k) for k in ("model", "backend", "quant", "dtype", "prompt_id")} |
                               {"device": j.get("device"), "cache": j.get("cache"), "queries": j.get("queries"),
                                "gpu": (j.get("runtime") or {}).get("gpu_name") or (j.get("runtime") or {}).get("device_name")},
                     "summary": clean(summ), "file": str(f)})

    # judge quality per cosine band
    for f in sorted((res / "bands").glob("*_bands.json")):
        j = read_json(f)
        if not j:
            continue
        jd, summ = j["judge"], {"throughput_pairs_per_s": (j.get("scoring_speed") or {}).get("pairs_per_s")}
        for band, mt in (j.get("metrics") or {}).items():
            for who in ("judge", "cosine"):
                m = mt.get(who) or {}
                summ[f"{band}/{who}_auc"] = m.get("auc_vs_lookalike")
                summ[f"{band}/{who}_tpr@5%fpr"] = m.get("tpr_at_fpr5")
        runs.append({"name": f"bands {jd['model'].split('/')[-1]} {jd['tag']}", "group": "judge-bands",
                     "tags": ["baseline" if jd["tag"] == "hf-none-fp16" else "optimized", "judge"],
                     "config": {k: jd.get(k) for k in ("model", "backend", "quant", "dtype")} |
                               {"edges": j.get("edges"), "per_cell": j.get("per_cell")},
                     "summary": clean(summ)})

    # profiling: embedder precision and judge forward
    t = res / "profile" / "timings.csv"
    if t.exists():
        p = pd.read_csv(t)
        for dt, g in p[p["embed_dtype"].fillna("") != ""].groupby("embed_dtype"):
            summ = {f"{r['stage']}_p50_ms": r["p50_ms"] for _, r in g.iterrows()}
            summ |= {f"{r['stage']}_p99_ms": r["p99_ms"] for _, r in g.iterrows()}
            runs.append({"name": f"hit path embed {dt}", "group": "profile",
                         "tags": ["baseline" if dt == "fp32" else "optimized", "embedder"],
                         "config": {"embed_dtype": dt}, "summary": clean(summ)})
        for st, g in p[p["stage"].astype(str).str.startswith("judge")].groupby("stage"):
            hist = [clean(r[["batch", "p50_ms", "p95_ms", "p99_ms", "pairs_per_s"]].to_dict()) for _, r in g.iterrows()]
            runs.append({"name": f"profile {st}", "group": "profile",
                         "tags": ["baseline" if "none" in st else "optimized", "judge"],
                         "config": {"judge": st}, "summary": hist[-1] if hist else {}, "history": hist})

    # warm / cold experiments (configs/experiments/*.yaml): Baseline 1 / 2 = plain cosine, top-3; the rest optimized
    w = tab("warm_scorer_families")
    if w is not None:
        for _, r in w.iterrows():
            runs.append({"name": f"warm: {r['scorer']} (top-3, no judge)", "group": "warm-scorer-families",
                         "tags": ["baseline" if r["scorer"] == "cosine" else "optimized", "warm", "scorer-family"],
                         "config": {"protocol": "warm", "scorer": r["scorer"], "top_k": 3, "judge": "none"},
                         "summary": clean(r.drop("scorer").to_dict())})
    for k in (5, 3):
        w = tab(f"warm_families_judge_top{k}")
        if w is None:
            continue
        for _, r in w.iterrows():
            base = r["scorer"] == "cosine" and r["method"] == "scorer"
            runs.append({"name": f"warm: {r['scorer']} / {r['method']} (top-{k})", "group": "warm-families-judge",
                         "tags": ["baseline" if base else "optimized", "warm", "judge" if "judge" in r["method"] else "scorer-family"],
                         "config": {"protocol": "warm", "scorer": r["scorer"], "method": r["method"], "top_k": k,
                                    "judge": "Qwen3-4B vllm-none-fp16" if "judge" in r["method"] else "none"},
                         "summary": clean(r.drop(["scorer", "method"]).to_dict())})
    c = tab("cold_baseline_cosine_top3")
    if c is not None:
        for _, r in c.iterrows():
            runs.append({"name": f"cold: cosine t={r['threshold']} (top-3)", "group": "cold-baseline",
                         "tags": ["baseline", "cold", "cache-policy"],
                         "config": {"protocol": "cold", "scorer": "cosine", "threshold": num(r["threshold"]), "top_k": 3},
                         "summary": clean(r.drop("threshold").to_dict())})
    for k in (5, 3):
        c = tab(f"cold_families_judge_top{k}")
        if c is None:
            continue
        for _, r in c.iterrows():
            runs.append({"name": f"cold: {r['setup']} (top-{k})", "group": "cold-families-judge",
                         "tags": ["baseline" if r["setup"].startswith("cosine@") else "optimized", "cold",
                                  "judge" if r.get("judge calls / query", 0) else "scorer-family"],
                         "config": {"protocol": "cold", "setup": r["setup"], "top_k": k},
                         "summary": clean(r.drop("setup").to_dict())})
    c = tab("cold_spotchecks")
    if c is not None:
        for _, r in c.iterrows():
            runs.append({"name": f"cold: {r['setup']} + spot {r['spot']}", "group": "cold-spot-checks",
                         "tags": ["optimized", "cold", "spot-checks"],
                         "config": {"protocol": "cold", "setup": r["setup"], "spot": r["spot"]},
                         "summary": clean(r.drop(["setup", "spot"]).to_dict())})

    # system metrics over the whole run
    mon = Path(logs) / "gpu_monitor.csv"
    if mon.exists():
        g = pd.read_csv(mon, skipinitialspace=True)
        for c in ("memory_used_mb", "util_pct", "power_w"):
            g[c] = pd.to_numeric(g[c], errors="coerce")
        g["timestamp"] = pd.to_datetime(g["timestamp"], errors="coerce")
        g = g.dropna(subset=["timestamp"])
        if len(g):
            g["t_s"] = (g["timestamp"] - g["timestamp"].iloc[0]).dt.total_seconds()
            g = g.iloc[::max(1, len(g) // 5000)]          # at most ~5000 points
            hist = [clean({"t_s": r.t_s, "system/gpu_memory_used_mb": r.memory_used_mb,
                           "system/gpu_util_pct": r.util_pct, "system/gpu_power_w": r.power_w})
                    for r in g.itertuples()]
            runs.append({"name": "system: GPU over the run", "group": "system", "tags": ["system"],
                         "config": {"source": str(mon)}, "summary": {"peak_gpu_memory_used_mb": g["memory_used_mb"].max(),
                                                                     "mean_gpu_util_pct": g["util_pct"].mean()},
                         "history": hist})
    return runs


def static_export(runs, res, logs, out):
    out.mkdir(parents=True, exist_ok=True)
    flat = []
    for r in runs:
        row = {"name": r["name"], "group": r["group"], "tags": " ".join(r["tags"])}
        row |= {f"config.{k}": v for k, v in (r.get("config") or {}).items()}
        row |= {f"summary.{k}": v for k, v in (r.get("summary") or {}).items()}
        flat.append(row)
    df = pd.DataFrame(flat)
    df.to_csv(out / "runs.csv", index=False)
    (out / "runs.json").write_text(json.dumps(runs, indent=1, default=str), encoding="utf-8")
    for f in ("gpu_monitor.csv", "stages.csv", "steps.csv"):
        if (Path(logs) / f).exists():
            shutil.copy(Path(logs) / f, out / f)
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    pngs = []
    for src in sorted(Path(res).rglob("*.png")):
        if out in src.parents:
            continue
        name = "__".join(src.relative_to(res).parts)
        shutil.copy(src, figs / name)
        pngs.append(name)
    parts = ["<!doctype html><meta charset='utf-8'><title>SafeCache experiment dashboard</title>",
             "<style>body{font:14px system-ui;margin:24px;max-width:1400px}table{border-collapse:collapse;font-size:12px}"
             "td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}th{background:#f3f3f3}"
             ".baseline{background:#eef4ff}.optimized{background:#effaf0}img{max-width:640px;margin:6px;border:1px solid #ddd}"
             "</style>",
             f"<h1>SafeCache experiment dashboard</h1><p>Static export of <code>{html.escape(str(res))}</code>. "
             "Rows tagged <b>baseline</b> (blue) and <b>optimized</b> (green). Raw data: "
             "<a href='runs.csv'>runs.csv</a>, <a href='runs.json'>runs.json</a>, "
             "<a href='gpu_monitor.csv'>gpu_monitor.csv</a>, <a href='stages.csv'>stages.csv</a>.</p>"]
    if len(df):
        for grp, g in df.groupby("group", sort=False):
            g = g.dropna(axis=1, how="all")
            parts.append(f"<h2>{html.escape(grp)}</h2>")
            rows = []
            for _, r in g.iterrows():
                cls = "baseline" if "baseline" in r["tags"].split() else "optimized" if "optimized" in r["tags"].split() else ""
                cells = "".join(f"<td>{html.escape(f'{v:.4g}' if isinstance(v, float) else str(v))}</td>" for v in r.values)
                rows.append(f"<tr class='{cls}'>{cells}</tr>")
            head = "".join(f"<th>{html.escape(c.replace('summary.', '').replace('config.', 'cfg.'))}</th>" for c in g.columns)
            parts.append(f"<table><tr>{head}</tr>{''.join(rows)}</table>")
    parts.append("<h2>Figures</h2>")
    parts += [f"<figure style='display:inline-block'><img src='figures/{html.escape(n)}'>"
              f"<figcaption>{html.escape(n)}</figcaption></figure>" for n in pngs]
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")
    print(f"static dashboard: {out / 'index.html'}  ({len(runs)} runs, {len(pngs)} figures)")


def wandb_upload(runs, project, entity, res):
    import wandb
    for r in runs:
        run = wandb.init(project=project, entity=entity, name=r["name"], group=r["group"], tags=r["tags"],
                         config=r.get("config") or {}, job_type=r["group"], reinit=True)
        for h in r.get("history") or []:
            run.log(h)
        run.summary.update(r.get("summary") or {})
        if r.get("file"):
            art = wandb.Artifact(f"result-{abs(hash(r['file'])) % 10**8}", type="result")
            art.add_file(r["file"])
            run.log_artifact(art)
        run.finish()
    fig_dir = Path(res) / "report" / "figures"
    if fig_dir.exists():
        run = wandb.init(project=project, entity=entity, name="report figures", group="report", tags=["report"],
                         reinit=True)
        run.log({p.stem: wandb.Image(str(p)) for p in sorted(fig_dir.glob("*.png"))})
        run.finish()
    print(f"uploaded {len(runs)} runs to W&B project {entity + '/' if entity else ''}{project}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/h200_149")
    ap.add_argument("--logs", default="logs/h200_149")
    ap.add_argument("--out", help="default: <res>/dashboard (copy to results/dashboard/ for the submission)")
    ap.add_argument("--wandb", help="W&B project name; omit for the static export only")
    ap.add_argument("--entity", help="W&B entity (team or user)")
    a = ap.parse_args()
    runs = collect(a.res, a.logs)
    static_export(runs, Path(a.res), a.logs, Path(a.out) if a.out else Path(a.res) / "dashboard")
    if a.wandb:
        wandb_upload(runs, a.wandb, a.entity, a.res)


if __name__ == "__main__":
    main()
