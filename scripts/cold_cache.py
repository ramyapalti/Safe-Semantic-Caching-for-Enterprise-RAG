"""Baseline 2, cold cache (the cache starts empty): every cold-start and limited-cache experiment, with and without
spot checks, plus real GPU latency. Was h200/part3.py (sv-main); see h200/README.md for the H200 run.

Setups (--setups, comma separated) are combinations of components: a cosine floor t on the dense top-k candidates
(--top-k), the learned scorer (threshold s), the slot rules, the automatic look-alike check and a judge (model, prompt,
P(Yes) threshold). Names: baseline (cosine + Qwen3-4B judge), ours (cosine + slot rules + judge), cosine@0.87 and
cosine+slots@0.87 (no judge, today's cutoff), and every setup in scripts/end_to_end.py SETUPS. More with
--extra-setups FILE.yaml ({name: {t: 0.6, s: null, slots: true, family_auto: false, judge: [model, min, 1e-8]}}).
Spot checks (--spots): none, random 2%, sure but alone, judge unsure. Capacities (--fractions): share of the questions.

Stages (--stages, comma separated, run in this order):
  check    GPU, memory, other processes on the GPU, package versions -> env.json
  prefill  judge P(Yes) on this GPU for every (question, cached question, cached answer) a run can ask about
           (cosine >= the lowest floor of the setups) -> judge_cache/<model>_<tag>.json
  timing   request-path latency, one query at a time: BGE-M3 embedding, cosine top-5 on the GPU for several
           cache sizes, and the judge per candidate (question prompt, answer prompt, min prompt) -> timing.json
  replay   the Part 3 grid from the H200 judge scores, with the judge time measured in `timing`:
           setups {baseline, ours} x spot checks {none, random 2%, sure but alone, judge unsure}
           x workloads {bench: 460-query streams, empty cache, no size limit, seeds 0-2;
                        zipf: 5,000 queries, cache holds 10/25/50% of the questions, seeds 0-2}
           -> replay_runs.csv, replay_summary.md; agreement.json compares the H200 scores with the laptop's
  live     the same setups and spot checks replayed with REAL calls on the GPU for every query (embedding,
           cosine search, slot rules, judge; nothing reused across queries) -> live_queries.csv (one row per
           query), live_summary.md. RAG itself is not run: a miss adds the RAG time of the deployment.

Accuracy needs no GPU once judge_cache exists: `--stages replay` reruns it on any machine, and --judge-cache reads
the scores of an earlier run, so a new setup is replayed into a new folder:
  python -m scripts.cold_cache --stages replay --device cpu --out results/h200_149/cold/c1 \\
      --judge-cache results/h200_part3/2026-12-15_233245_hf-bf16/judge_cache/Qwen_Qwen3-4B_hf-none-bf16.json \\
      --setups baseline,ours,cosine@0.87,cosine+slots@0.87 --top-k 3
"""
import argparse
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]   # repo root (scripts/) and src/ (safecache)
os.chdir(ROOT)
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from safecache.config import load_config                                       # noqa: E402
from safecache.lookalikes import LookalikeCheck                                  # noqa: E402
from scripts.cache_capacity import make_stream, run                              # noqa: E402
from scripts.end_to_end import NO, SETUPS, bench_streams, judged_cache_class     # noqa: E402
from scripts.warm_ablation import md_table, scorer_matrix, setup                 # noqa: E402

HERE = ROOT / "h200"                     # the H200 run folder: config.yaml, laptop judge scores
LAPTOP_SCORES = HERE / "laptop_judge_scores_Qwen3-4B_bf16.json"
# baseline = the company's assumed pipeline (cosine + judge); ours = cosine + slot rules + judge.
# Thresholds were chosen on the laptop (Apple M5, bf16) in the warm cache at a 5% wrong-hit limit.
NAMED = {"baseline": SETUPS["judge4B"], "ours": SETUPS["starship204"],
         "cosine@0.87": {"t": 0.87, "s": NO, "slots": False, "family_auto": False},
         "cosine+slots@0.87": {"t": 0.87, "s": NO, "slots": True, "family_auto": False}, **SETUPS}
PART3 = {k: NAMED[k] for k in ("baseline", "ours")}   # the setups this run uses (--setups replaces it)
# name: (share of hits checked, mode, rule settings)
SPOT = {"none": (0.0, "random", {}),
        "random 2%": (0.02, "random", {}),
        "sure but alone": (1.0, "rule", {"rule_kind": "lonely"}),
        "judge unsure": (1.0, "rule", {"rule_kind": "low"})}
SIM = dict(k=5, warmup=1000, decay=500, window=1000, freq_cos=0.85, audit_margin=0.5, rule_hi=0.9, rule_lo=0.5,
           rule_top=3, rule_need=2, rule_kind="lonely", rule_low=0.01, rule_rival=0.1)
FRACTIONS = (0.10, 0.25, 0.50)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gpu_state():
    """One nvidia-smi snapshot: GPU name, memory, utilisation, and every process on the GPU."""
    def q(args):
        try:
            return subprocess.check_output(["nvidia-smi", *args], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    gpu = q(["--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"])
    apps = q(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    out = {"time": datetime.now().isoformat(timespec="seconds"), "gpu": gpu, "processes": apps}
    if gpu:
        name, drv, used, total, util = [x.strip() for x in gpu.splitlines()[0].split(",")]
        out.update(name=name, driver=drv, mem_used_mb=float(used), mem_total_mb=float(total), util_pct=float(util))
    return out


def sync(device):
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def pct(x):
    x = np.asarray(x, float)
    if not len(x):
        return {}
    return {"n": int(len(x)), "mean_ms": round(float(x.mean()), 3), "p50_ms": round(float(np.percentile(x, 50)), 3),
            "p95_ms": round(float(np.percentile(x, 95)), 3), "p99_ms": round(float(np.percentile(x, 99)), 3)}


# ---------------------------------------------------------------- judge scores
class Scores:
    """P(Yes) per (prompt kind, text a, text b), filled on this GPU. Same interface as
    scripts.end_to_end.JudgeScores: score(new_q, cached_q, cached_answer, prompt) and .ms (ms per candidate)."""

    def __init__(self, path, load_judge, ms=None):
        self.path, self.load_judge, self.ms = path, load_judge, ms or {}
        self.cache = json.loads(path.read_text()) if path.exists() else {}
        self.j, self.missing = None, 0

    def _get(self, kind, a, b):
        key = f"{kind}\t{a}\t{b}"
        if key not in self.cache:                  # should not happen after prefill; scored one at a time
            self.j = self.j or self.load_judge()
            self.cache[key] = self.j.score([(a, b)], batch_size=1, kind=kind)[0]
            self.missing += 1
        return self.cache[key]

    def score(self, a, b, answer_b, prompt):
        q = (self._get("q", a, b) + self._get("q", b, a)) / 2 if prompt in ("q", "min") else None
        an = self._get("a", a, answer_b) if prompt in ("a", "min") else None
        return {"q": q, "a": an, "min": None if q is None or an is None else min(q, an)}[prompt]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache))


class LiveScores:
    """Calls the judge for real on every query. Within one query a pair is scored once (the rule-based spot
    check asks again about the hit); nothing is reused across queries. Prompt min = the question prompt in
    both orders (one batch of 2) and then the answer prompt (batch of 1)."""

    def __init__(self, judge, device):
        self.j, self.device, self.ms = judge, device, {}   # .ms empty: the measured time is charged instead
        self.memo, self.query_ms, self.query_calls = {}, 0.0, 0

    def begin(self):
        self.memo.clear()
        self.query_ms, self.query_calls = 0.0, 0

    def score(self, a, b, answer_b, prompt):
        key = (a, b, prompt)
        if key in self.memo:
            return self.memo[key]
        t0 = time.perf_counter()
        q = an = None
        if prompt in ("q", "min"):
            s = self.j.score([(a, b), (b, a)], batch_size=2, kind="q")
            q = (s[0] + s[1]) / 2
        if prompt in ("a", "min"):
            an = self.j.score([(a, answer_b)], batch_size=1, kind="a")[0]
        sync(self.device)
        self.query_ms += 1000 * (time.perf_counter() - t0)
        self.query_calls += 1
        v = {"q": q, "a": an, "min": None if q is None or an is None else min(q, an)}[prompt]
        self.memo[key] = v
        return v


def make(args):
    """The judge, built only when a stage needs the GPU."""
    from safecache.judge import make_judge
    log(f"loading {args.model} ({args.backend}, {args.dtype}) on {args.device}")
    t0 = time.perf_counter()
    j = make_judge(args.model, backend=args.backend, device=args.device, dtype=args.dtype, quant=args.quant,
                   gpu_memory_utilization=args.gpu_memory_utilization)
    log(f"  loaded in {time.perf_counter() - t0:.0f}s")
    return j


def judge_tag(args):
    return f"{args.backend}-{args.quant}-{args.dtype}"


def cache_path(args):
    if args.judge_cache:
        return Path(args.judge_cache)
    return Path(args.out) / "judge_cache" / f"{args.model.replace('/', '_')}_{judge_tag(args)}.json"


def with_judge(gate, args):
    """The setup's judge runs on --model (its prompt and threshold are kept); setups without a judge stay without."""
    return {**gate, "judge": (args.model, *gate["judge"][1:])} if gate.get("judge") else gate


def candidate_pairs(d, floor):
    I, J = np.where(d["S"] >= floor)
    return I, J


# ---------------------------------------------------------------- stages
def stage_check(args, out):
    import torch
    import transformers
    env = {"started": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
           "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
           "cuda_available": torch.cuda.is_available(), "device": args.device, "model": args.model,
           "backend": args.backend, "dtype": args.dtype, "gpu_before": gpu_state(), "args": vars(args)}
    try:
        env["git_commit"] = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        pass
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        env["torch_free_mb"], env["torch_total_mb"] = free / 1e6, total / 1e6
    (out / "env.json").write_text(json.dumps(env, indent=2))
    g = env["gpu_before"]
    log(f"GPU: {g.get('name')} | used {g.get('mem_used_mb')} of {g.get('mem_total_mb')} MB | "
        f"busy {g.get('util_pct')}% | torch {torch.__version__} cuda {torch.version.cuda}")
    log(f"processes on the GPU: {g.get('processes') or 'none listed'}")
    if g.get("util_pct", 0) and g["util_pct"] > 5:
        log("WARNING: someone else is computing on the GPU right now; timings will be noisy. Wait until "
            "nvidia-smi shows ~0% before the timing and live stages.")
    need = 8_000 + 3_000
    if env.get("torch_free_mb") is not None and env["torch_free_mb"] < need:
        raise SystemExit(f"only {env['torch_free_mb']:.0f} MB free on the GPU; need about {need} MB "
                         "(Qwen3-4B in bf16 + BGE-M3)")


def stage_prefill(args, out, d):
    floor = min(g["t"] for g in PART3.values())
    I, J = candidate_pairs(d, floor)
    txt, own, ans = d["txt"], d["own"], d["answer_of"]
    sc = Scores(cache_path(args), None)
    if args.seed_cache:                               # only for a dry run on another machine
        sc.cache.update({k: v for k, v in json.loads(Path(args.seed_cache).read_text()).items() if k != "__timing__"})
    todo_q = sorted({k for i, j in zip(I, J) for k in ((txt[i], txt[j]), (txt[j], txt[i]))
                     if f"q\t{k[0]}\t{k[1]}" not in sc.cache})
    todo_a = sorted({(txt[i], ans[own[j]]) for i, j in zip(I, J) if f"a\t{txt[i]}\t{ans[own[j]]}" not in sc.cache})
    log(f"prefill: {len(I)} candidate pairs at cosine >= {floor}; to score: {len(todo_q)} question prompts, "
        f"{len(todo_a)} answer prompts (batch {args.batch_size})")
    if todo_q or todo_a:
        j = make(args)
        t0 = time.perf_counter()
        for kind, todo in (("q", todo_q), ("a", todo_a)):
            for s in range(0, len(todo), 512):
                chunk = todo[s:s + 512]
                for p, v in zip(chunk, j.score(chunk, batch_size=args.batch_size, kind=kind)):
                    sc.cache[f"{kind}\t{p[0]}\t{p[1]}"] = v
                sc.save()
                log(f"  {kind}: {min(s + 512, len(todo))}/{len(todo)}  {time.perf_counter() - t0:.0f}s")
        rate = (len(todo_q) + len(todo_a)) / (time.perf_counter() - t0)
        (out / "prefill.json").write_text(json.dumps({"prompts": len(todo_q) + len(todo_a), "per_second": rate,
                                                      "batch_size": args.batch_size, "gpu": gpu_state()}, indent=2))
        log(f"prefill done: {rate:.0f} prompts/s")
        del j
    sc.save()


def stage_timing(args, out, d):
    import torch
    from safecache.m3 import M3Encoder
    rng = np.random.default_rng(0)
    txt, own, ans = d["txt"], d["own"], d["answer_of"]
    res = {"gpu_before": gpu_state(), "samples": args.timing_samples}
    dev = args.device

    enc = M3Encoder(d["model_path"], device=dev)
    pick = rng.choice(d["n"], size=min(args.timing_samples, d["n"]), replace=False)
    for x in pick[:10]:
        enc.encode([txt[x]], outputs=("dense",), batch_size=1)
    t = []
    for x in pick:
        t0 = time.perf_counter()
        enc.encode([txt[x]], outputs=("dense",), batch_size=1)          # .cpu() inside waits for the GPU
        t.append(1000 * (time.perf_counter() - t0))
    res["embed_dense_batch1"] = pct(t)
    log(f"embedding, one query: {res['embed_dense_batch1']}")

    dense = torch.tensor(d["enc"]["dense"], device=dev)
    for size in (d["n"], 10_000, 100_000):
        if size <= d["n"]:
            M = dense
        else:
            M = torch.nn.functional.normalize(torch.randn(size, dense.shape[1], device=dev), dim=-1)
        t = []
        for r in range(args.timing_samples + 10):
            qv = dense[int(pick[r % len(pick)])]
            sync(dev)
            t0 = time.perf_counter()
            torch.topk(M @ qv, 5).indices.cpu()
            if r >= 10:
                t.append(1000 * (time.perf_counter() - t0))
        res[f"search_top5_{size}"] = pct(t)
        log(f"cosine top-5 over {size} cached: {res[f'search_top5_{size}']}")
    del M, dense, enc
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()

    j = make(args)
    I, J = candidate_pairs(d, min(g["t"] for g in PART3.values()))
    sel = rng.choice(len(I), size=min(args.timing_samples, len(I)), replace=False)
    pairs = [(txt[I[s]], txt[J[s]], ans[own[J[s]]]) for s in sel]
    for a, b, an in pairs[:10]:
        j.score([(a, b), (b, a)], batch_size=2, kind="q")
        j.score([(a, an)], batch_size=1, kind="a")
    m = {"q_one_pass": [], "q_both_orders_batch2": [], "a_one_pass": [], "min_per_candidate": []}
    for a, b, an in pairs:
        t0 = time.perf_counter()
        j.score([(a, b)], batch_size=1, kind="q")
        t1 = time.perf_counter()
        j.score([(a, b), (b, a)], batch_size=2, kind="q")
        t2 = time.perf_counter()
        j.score([(a, an)], batch_size=1, kind="a")
        t3 = time.perf_counter()
        m["q_one_pass"].append(1000 * (t1 - t0))
        m["q_both_orders_batch2"].append(1000 * (t2 - t1))
        m["a_one_pass"].append(1000 * (t3 - t2))
        m["min_per_candidate"].append(1000 * (t3 - t1))
    for k, v in m.items():
        res[f"judge_{k}"] = pct(v)
        log(f"judge {k}: {res[f'judge_{k}']}")
    res["ms_per_candidate"] = {"q": res["judge_q_both_orders_batch2"]["p50_ms"],
                               "a": res["judge_a_one_pass"]["p50_ms"],
                               "min": res["judge_min_per_candidate"]["p50_ms"]}
    res["gpu_after"] = gpu_state()
    if str(dev).startswith("cuda"):
        res["torch_max_allocated_mb"] = torch.cuda.max_memory_allocated() / 1e6
    (out / "timing.json").write_text(json.dumps(res, indent=2))
    rows = [{"step": k, **v} for k, v in res.items() if isinstance(v, dict) and "p50_ms" in v]
    pd.DataFrame(rows).to_csv(out / "timing.csv", index=False)
    del j


def jobs_for(d, workload, seeds, zipf_queries):
    n_q = len(set(d["own"]))
    if workload == "bench":
        return [(seed, s, {q: 3.0 for q in set(d["own"])}, None)
                for seed, s in zip(seeds, bench_streams(d, "data/processed/bench149_seed{seed}.jsonl", seeds))]
    out = []
    for seed in seeds:
        stream, cost = make_stream(d, zipf_queries, 1.0, 4, 0.3, 3.0, seed)
        out += [(seed, stream, cost, max(1, int(round(f * n_q)))) for f in FRACTIONS]
    return out


def sim_args(workload, spot_kw, warmup):
    return argparse.Namespace(**{**SIM, **spot_kw, "warmup": 0 if workload == "bench" else warmup})


def summarize(df, key_of, n_q, extra=None):
    lines = []
    for workload in df.workload.unique():
        s = df[df.workload == workload]
        key = key_of[workload]
        m = s.groupby(["setup", "spot", "capacity"], sort=False).mean(numeric_only=True).reset_index()
        m["cell"] = [f"{c:.1%} ({w:.1%}) j{jc:.2f} spot {sp:.1%}" for c, w, jc, sp in
                     zip(m[f"{key}_correct"], m[f"{key}_wrong"], m["judge_calls_per_query"], m[f"{key}_spot_checked"])]
        if extra:
            m["cell"] = [c + extra(r, key) for c, (_, r) in zip(m["cell"], m.iterrows())]
        m["row"] = m["setup"] + " + " + m["spot"]
        piv = m.pivot(index="row", columns="capacity", values="cell").reindex(list(dict.fromkeys(m["row"])))
        if workload != "bench":
            piv = piv[[c for c in map(str, sorted(int(x) for x in piv.columns))]]
            piv.columns = [f"{c} entries ({int(c) / n_q:.0%})" for c in piv.columns]
        lines += [f"## {workload}", "", md_table(piv), ""]
    return lines


def stage_replay(args, out, d, P, look):
    tf = out / "timing.json"
    if not tf.exists() and args.judge_cache:          # replay of an earlier run's scores: use that run's timing
        tf = Path(args.judge_cache).resolve().parent.parent / "timing.json"
    t = json.loads(tf.read_text()) if tf.exists() else {}
    ms = t.get("ms_per_candidate", {})
    if not ms:
        log("no timing.json: replay reports accuracy only (judge time 0)")
    sc = Scores(cache_path(args), lambda: make(args), ms)
    cls = judged_cache_class({args.model: sc}, d["answer_of"], d["own"], d["txt"])
    n_q = len(set(d["own"]))
    rows = []
    for workload in args.workloads:
        for (seed, stream, cost, cap), (name, gate), (spot, (rate, mode, kw)) in itertools.product(
                jobs_for(d, workload, args.seeds, args.zipf_queries), PART3.items(), SPOT.items()):
            gate = with_judge(gate, args)
            policy = "unlimited" if cap is None else "group_gdsf"
            r = run(d, P, look, stream, cost, gate, policy, cap, sim_args(workload, kw, 1000), seed, rate, mode, cls)
            rows.append({"workload": workload, "setup": name, "spot": spot, "seed": seed,
                         "capacity": str(cap or "unlimited"), **r})
            key = "all" if workload == "bench" else "steady"
            log(f"replay {workload:5} {name:8} {spot:15} seed {seed} cap {str(cap):>9}: correct "
                f"{r[key + '_correct']:.3f} wrong {r[key + '_wrong']:.3f} spot {r[key + '_spot_checked']:.3f} "
                f"judge/q {r['judge_calls_per_query']:.2f}")
    sc.save()
    df = pd.DataFrame(rows)
    df.to_csv(out / "replay_runs.csv", index=False)
    lines = [f"# Part 3 replay on {gpu_state().get('name') or args.device} ({out.name})", "",
             "Cells: correct hits (wrong hits) as shares of queries, judge calls per query, share of queries "
             "spot-checked. bench = 460-query streams, empty cache, no size limit, all queries. zipf = 5,000 "
             "queries after the first 1,000, group-aware GDSF. Judge scores from this GPU "
             f"({judge_tag(args)}); thresholds chosen on the laptop. Judge ms per candidate: {ms or 'not measured'}.",
             ""]
    lines += summarize(df, {"bench": "all", "zipf": "steady"}, n_q,
                       extra=lambda r, key: f" saved {r[key + '_saved_s_per_query']:.2f}s")
    (out / "replay_summary.md").write_text("\n".join(lines))
    log(f"replay: {sc.missing} pairs were missing from the prefill and scored on demand")
    agreement(args, out, d, sc)


def agreement(args, out, d, sc):
    """How far the H200 scores are from the laptop's, at the candidate level that the thresholds see."""
    if not LAPTOP_SCORES.exists():
        return
    lap = json.loads(LAPTOP_SCORES.read_text())
    txt, own, ans = d["txt"], d["own"], d["answer_of"]
    I, J = candidate_pairs(d, min(g["t"] for g in PART3.values()))
    a_l, a_h = [], []
    for i, j in zip(I, J):
        keys = [f"q\t{txt[i]}\t{txt[j]}", f"q\t{txt[j]}\t{txt[i]}", f"a\t{txt[i]}\t{ans[own[j]]}"]
        if all(k in lap and k in sc.cache for k in keys):
            f = lambda c: min((c[keys[0]] + c[keys[1]]) / 2, c[keys[2]])
            a_l.append(f(lap))
            a_h.append(f(sc.cache))
    a_l, a_h = np.array(a_l), np.array(a_h)
    if not len(a_l):
        return
    rank = lambda x: np.argsort(np.argsort(x))
    res = {"candidates": int(len(a_l)), "mean_abs_diff": float(np.abs(a_l - a_h).mean()),
           "spearman": float(np.corrcoef(rank(a_l), rank(a_h))[0, 1]),
           "flips": {str(t): float(((a_l >= t) != (a_h >= t)).mean()) for t in (1e-8, 3e-8, 1e-4, 0.01, 0.5, 0.9)}}
    (out / "agreement.json").write_text(json.dumps(res, indent=2))
    log(f"agreement with laptop scores (judge min per candidate): {res}")


def stage_live(args, out, d, P, look):
    import gc
    import torch
    from safecache.m3 import M3Encoder
    dev = args.device
    gc.collect()
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    j = make(args)
    enc = M3Encoder(d["model_path"], device=dev)
    dense = torch.tensor(d["enc"]["dense"], device=dev)
    txt, own = d["txt"], d["own"]
    live = LiveScores(j, dev)
    base = judged_cache_class({args.model: live}, d["answer_of"], d["own"], d["txt"])
    records = []

    class LiveCache(base):
        """Times every query for real: embedding, cosine search on the GPU, checks with live judge calls,
        and the rule-based spot check. The decision logic is the same as in the replay."""
        def lookup(self, x):
            live.begin()
            rec = dict(self.tags, query=len(records), phrasing=int(x), embed_ms=0.0, search_ms=0.0, checks_ms=0.0,
                       audit_ms=0.0, judge_ms=0.0, judge_calls=0, cached_entries=int(self.alive.sum()))
            if self.alive[x]:                                  # word-for-word repeat: a text lookup, no model
                j_, exact = super().lookup(x)
                rec.update(outcome="exact", correct=True)
                records.append(rec)
                return j_, exact
            t0 = time.perf_counter()
            enc.encode([txt[x]], outputs=("dense",), batch_size=1)
            t1 = time.perf_counter()
            idx = np.flatnonzero(self.alive)
            if len(idx):
                ii = torch.as_tensor(idx, device=dev)
                torch.topk(dense[ii] @ dense[int(x)], min(5, len(idx))).indices.cpu()
            t2 = time.perf_counter()
            j_, exact = super().lookup(x)
            t3 = time.perf_counter()
            rec.update(embed_ms=1000 * (t1 - t0), search_ms=1000 * (t2 - t1), checks_ms=1000 * (t3 - t2),
                       judge_ms=live.query_ms, judge_calls=live.query_calls,
                       outcome="miss" if j_ is None else "hit", correct=None if j_ is None else bool(own[j_] == own[x]))
            self.overhead_s += t3 - t0
            records.append(rec)
            return j_, exact

        def rule_audit(self, x, j_):
            ms0, c0 = live.query_ms, live.query_calls
            t0 = time.perf_counter()
            r = super().rule_audit(x, j_)
            dt = time.perf_counter() - t0
            self.overhead_s += dt
            records[-1].update(audit_ms=1000 * dt, spot_checked=bool(r), judge_ms=records[-1]["judge_ms"] + live.query_ms - ms0,
                               judge_calls=records[-1]["judge_calls"] + live.query_calls - c0)
            return r

    spots = {k: v for k, v in SPOT.items() if k in args.live_spots}
    n_q = len(set(d["own"]))
    rows = []
    for workload in args.workloads:
        seeds = args.seeds if workload == "bench" else args.seeds[:1]
        for (seed, stream, cost, cap), (name, gate), (spot, (rate, mode, kw)) in itertools.product(
                jobs_for(d, workload, seeds, args.live_zipf_queries), PART3.items(), spots.items()):
            gate = with_judge(gate, args)
            policy = "unlimited" if cap is None else "group_gdsf"
            LiveCache.tags = {"workload": workload, "setup": name, "spot": spot, "seed": seed,
                              "capacity": str(cap or "unlimited")}
            n0 = len(records)
            t0 = time.perf_counter()
            r = run(d, P, look, stream, cost, gate, policy, cap,
                    sim_args(workload, kw, args.live_zipf_queries // 5), seed, rate, mode, LiveCache)
            rows.append({**LiveCache.tags, **r, "wall_s": time.perf_counter() - t0})
            q = pd.DataFrame(records[n0:])
            sem = q[q.outcome == "hit"]
            log(f"live {workload:5} {name:8} {spot:15} seed {seed} cap {str(cap):>9}: {len(q)} queries in "
                f"{time.perf_counter() - t0:.0f}s; semantic hit p50 "
                f"{(sem.embed_ms + sem.search_ms + sem.checks_ms + sem.audit_ms).median():.1f} ms")
            pd.DataFrame(records).to_csv(out / "live_queries.csv", index=False)
            pd.DataFrame(rows).to_csv(out / "live_runs.csv", index=False)
    live_summary(out, pd.DataFrame(records), pd.DataFrame(rows), n_q)


def live_summary(out, q, runs, n_q):
    q = q.assign(total_ms=q.embed_ms + q.search_ms + q.checks_ms + q.audit_ms)
    lines = [f"# Part 3 live latency ({out.name}, {gpu_state().get('name')})", "",
             "SafeCache time per query, measured on this GPU, one query at a time. RAG is not included: a miss and "
             "a spot-checked query also pay the deployment's RAG time. exact = word-for-word repeat (text lookup, "
             "no model).", ""]
    g = q.groupby(["workload", "setup", "spot", "capacity"], sort=False)
    t = []
    for keys, s in g:
        hit, miss = s[s.outcome == "hit"], s[s.outcome == "miss"]
        sem = s[s.outcome != "exact"]
        t.append({"run": " / ".join(map(str, keys)), "queries": len(s),
                  "semantic hit p50 ms": round(hit.total_ms.median(), 1) if len(hit) else None,
                  "semantic hit p95 ms": round(hit.total_ms.quantile(0.95), 1) if len(hit) else None,
                  "miss overhead p50 ms": round(miss.total_ms.median(), 1) if len(miss) else None,
                  "miss overhead p95 ms": round(miss.total_ms.quantile(0.95), 1) if len(miss) else None,
                  "embed p50 ms": round(sem.embed_ms.median(), 1), "search p50 ms": round(sem.search_ms.median(), 2),
                  "judge ms / query": round(s.judge_ms.mean(), 1), "judge calls / query": round(s.judge_calls.mean(), 2),
                  "spot-checked": f"{s['spot_checked'].eq(True).mean():.1%}" if "spot_checked" in s else "0.0%"})
    lines += [md_table(pd.DataFrame(t).set_index("run")), ""]
    key_of = {"bench": "all", "zipf": "steady"}
    if len(runs):
        lines += ["## Accuracy in the live runs (judge scored one query at a time)", ""]
        lines += summarize(runs, key_of, n_q)
    (out / "live_summary.md").write_text("\n".join(lines))
    log(f"wrote {out / 'live_summary.md'}")


def configure(args):
    """Apply --setups / --extra-setups / --spots / --fractions / --top-k to the module-level tables the stages use."""
    global PART3, SPOT, FRACTIONS
    named = dict(NAMED)
    if args.extra_setups:
        import yaml
        for name, g in (yaml.safe_load(Path(args.extra_setups).read_text()) or {}).items():
            g = dict(g)
            g["s"] = NO if g.get("s") is None else float(g["s"])
            if g.get("judge"):
                g["judge"] = (g["judge"][0], g["judge"][1], float(g["judge"][2]))
            named[name] = {"slots": False, "family_auto": False, **g}
    names = [x.strip() for x in args.setups.split(",") if x.strip()]
    bad = [n for n in names if n not in named]
    if bad:
        raise SystemExit(f"unknown setup(s) {bad}; choose from {sorted(named)} or add them with --extra-setups")
    PART3 = {n: named[n] for n in names}
    spots = [x.strip() for x in args.spots.split(",") if x.strip()]
    if [x for x in spots if x not in SPOT]:
        raise SystemExit(f"unknown spot check in {spots}; choose from {list(SPOT)}")
    SPOT = {k: SPOT[k] for k in spots}
    FRACTIONS = tuple(args.fractions)
    SIM["k"] = args.top_k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--out", default=f"results/h200_part3/{datetime.now():%Y-%m-%d_%H%M%S}")
    ap.add_argument("--stages", default="check,prefill,timing,replay,live")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--dtype", default="bf16", help="bf16 matches the laptop runs the thresholds came from")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.11, help="vLLM only (shared H200)")
    ap.add_argument("--batch-size", type=int, default=32, help="prefill batch")
    ap.add_argument("--timing-samples", type=int, default=300)
    ap.add_argument("--workloads", nargs="*", default=["bench", "zipf"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--zipf-queries", type=int, default=5000)
    ap.add_argument("--live-zipf-queries", type=int, default=2000, help="live zipf runs: seed 0 only, this many")
    ap.add_argument("--live-spots", nargs="*", default=["none", "sure but alone", "judge unsure"],
                    help="random 2%% is left out of live runs: its accuracy is in the replay")
    ap.add_argument("--seed-cache", help="dry run only: start the judge cache from another machine's scores")
    ap.add_argument("--quant", default="none", help="judge precision. hf: none|int8|nf4  vllm: none|fp8|awq|gptq")
    ap.add_argument("--judge-cache", help="read (and extend) this judge-score file instead of <out>/judge_cache/")
    ap.add_argument("--setups", default="baseline,ours", help="comma separated, from " + str(sorted(NAMED)).replace("%", "%%"))
    ap.add_argument("--extra-setups", help="YAML with more setups: {name: {t, s, slots, family_auto, judge}}")
    ap.add_argument("--top-k", type=int, default=SIM["k"], help="dense candidates per query (default 5)")
    ap.add_argument("--spots", default=",".join(SPOT), help="spot checks to replay, comma separated, from " + str(list(SPOT)).replace("%", "%%"))
    ap.add_argument("--fractions", type=float, nargs="*", default=list(FRACTIONS),
                    help="zipf workload: cache capacity as a share of the questions")
    args = ap.parse_args()
    configure(args)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    log(f"stages {stages} -> {out}")
    if "check" in stages:
        stage_check(args, out)
    if set(stages) - {"check"}:
        cfg = load_config(args.config)
        dev = args.device if set(stages) & {"timing", "live"} else "cpu"
        d = setup(cfg, dev, args.top_k, 0.75, 0.05)
        d["model_path"] = cfg["embedding"]["model_path"]
        P = scorer_matrix(d)
        groups = {a: g for g, a in enumerate(sorted(set(d["answer_of"].values())))}
        look = LookalikeCheck(d["S"], d["enc"]["sparse"], [groups[d["answer_of"][q]] for q in d["own"]],
                              near=0.75, min_w=0.05)
        for name, fn in (("prefill", lambda: stage_prefill(args, out, d)), ("timing", lambda: stage_timing(args, out, d)),
                         ("replay", lambda: stage_replay(args, out, d, P, look)),
                         ("live", lambda: stage_live(args, out, d, P, look))):
            if name in stages:
                t0 = time.perf_counter()
                log(f"=== {name}")
                fn()
                log(f"=== {name} done in {time.perf_counter() - t0:.0f}s")
    log("all done")


if __name__ == "__main__":
    main()
