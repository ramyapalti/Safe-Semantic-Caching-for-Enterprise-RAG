"""End to end on a live stream (the cache starts empty): the checks chosen in Part 1 (scripts/warm_ablation.py),
optionally with a judge, plus the cache policy and spot checks from Part 2 (scripts/cache_capacity.py).

Workloads:
  bench   the 460-query cold-start streams data/processed/bench149_seed{0,1,2}.jsonl: every phrasing once,
          RAG cost 3 s, unlimited cache. Same shape as starship204's stream replay on the `pipeline` branch
          (best possible 67.6%), so his 55.4% correct at 3.8% wrong is directly comparable.
  zipf    the Part 2 workload (Zipf popularity that shifts over time) with limited capacity and
          group-aware GDSF.

The judge is the last check: it runs only on candidates every other check accepted, and each call's
time (batch of one, measured in Part 1) is subtracted from the time saved. Scores come from the
Part 1 judge cache (results/local/warm/judge_cache/); missing pairs are scored on demand and added.

  python -m scripts.end_to_end --setups starship204 best best_agnostic
Writes results/local/end_to_end/<timestamp>/: runs.csv, summary.md, run.json.
"""
import argparse
import itertools
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from safecache.config import load_config
from safecache.lookalikes import LookalikeCheck
from safecache.providers import normalize, read_jsonl
from scripts.cache_capacity import Cache, make_stream, run
from scripts.warm_ablation import judge_cache_path, md_table, scorer_matrix, setup

OUT = Path("results/local/end_to_end")
NO = -np.inf
# t: cosine floor, s: learned scorer floor, judge: (model, prompt, P(Yes) floor). Thresholds with a judge are
# the in-sample warm-cache picks at the 5% cap from Part 1 (results/local/warm/<run>/summary.csv).
# Part 1 run: results/local/warm/2026-12-12_141604 (149 questions, Qwen3 judges in bf16 on an Apple M5).
Q4, Q17 = "Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B"
SETUPS = {
    # starship204's stream setup, to check this simulator against his 55.4% / 3.8%
    "starship204": {"t": 0.60, "s": NO, "slots": True, "family_auto": False, "judge": (Q4, "min", 1e-8)},
    # no judge (Part 1 best with and without the corpus-specific slot rules)
    "scorer+slots+family_auto": {"t": 0.50, "s": 0.9677, "slots": True, "family_auto": True},
    "scorer+family_auto": {"t": 0.50, "s": 0.9834, "slots": False, "family_auto": True},
    # domain-agnostic with a judge (no slot rules)
    "judge4B": {"t": 0.69, "s": NO, "slots": False, "family_auto": False, "judge": (Q4, "min", 3e-8)},
    "judge4B@2%": {"t": 0.675, "s": NO, "slots": False, "family_auto": False, "judge": (Q4, "min", 0.0115)},
    "family_auto+judge4B": {"t": 0.60, "s": NO, "slots": False, "family_auto": True, "judge": (Q4, "min", 5.63e-8)},
    "family_auto+judge1.7B": {"t": 0.715, "s": NO, "slots": False, "family_auto": True, "judge": (Q17, "min", 2.77e-4)},
    # with slot rules, cheaper judge
    "slots+family_auto+judge1.7B": {"t": 0.60, "s": NO, "slots": True, "family_auto": True,
                                    "judge": (Q17, "min", 8.38e-6)},
}


class JudgeScores:
    """P(Yes) per pair and prompt, from the Part 1 cache; missing pairs are scored with a batch of one."""

    def __init__(self, model, device, dtype):
        self.model, self.device, self.dtype = model, device, dtype
        self.path = judge_cache_path(model, dtype)
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.ms = (self.cache.get("__timing__") or {}).get("ms_per_candidate")
        self.j, self.new = None, 0

    def _get(self, kind, a, b):
        key = f"{kind}\t{a}\t{b}"
        if key not in self.cache:
            if self.j is None:
                from safecache.judge import Judge
                print(f"  loading {self.model} for pairs missing from the cache", flush=True)
                self.j = Judge(self.model, device=self.device, dtype=self.dtype)
            self.cache[key] = self.j.score([(a, b)], batch_size=1, kind=kind)[0]
            self.new += 1
            if self.new % 100 == 0:
                self.save()
        return self.cache[key]

    def score(self, a, b, answer_b, prompt):
        q = (self._get("q", a, b) + self._get("q", b, a)) / 2 if prompt in ("q", "min") else None
        an = self._get("a", a, answer_b) if prompt in ("a", "min") else None
        return {"q": q, "a": an, "min": None if q is None or an is None else min(q, an)}[prompt]

    def prefill(self, pairs, batch_size=8):
        """Score, in batches, every (query, cached phrasing, cached answer) a live run could ask about."""
        todo_q = sorted({k for a, b, _ in pairs for k in ((a, b), (b, a)) if f"q\t{k[0]}\t{k[1]}" not in self.cache})
        todo_a = sorted({(a, ans) for a, _, ans in pairs if f"a\t{a}\t{ans}" not in self.cache})
        if not (todo_q or todo_a):
            return
        from safecache.judge import Judge
        print(f"  {self.model}: prefilling {len(todo_q)} question and {len(todo_a)} answer prompts", flush=True)
        self.j = self.j or Judge(self.model, device=self.device, dtype=self.dtype)
        t0 = time.perf_counter()
        for kind, todo in (("q", todo_q), ("a", todo_a)):
            for s in range(0, len(todo), 256):
                chunk = todo[s:s + 256]
                for p, v in zip(chunk, self.j.score(chunk, batch_size=batch_size, kind=kind)):
                    self.cache[f"{kind}\t{p[0]}\t{p[1]}"] = v
                self.new += len(chunk)
                self.save()
                if self.device == "mps":            # release cached GPU memory, or long runs push the Mac into swap
                    import torch
                    torch.mps.empty_cache()
                print(f"    {kind}: {min(s + 256, len(todo))}/{len(todo)} {time.perf_counter() - t0:.0f}s", flush=True)

    def save(self):
        if self.new:
            self.path.write_text(json.dumps(self.cache))


def judged_cache_class(judges, answer_of, own, txt):
    class JudgedCache(Cache):
        def extra_check(self, x, j):
            spec = self.g.get("judge")
            if not spec:
                return True
            model, prompt, thr = spec
            js = judges[model]
            self.judge_calls += 1
            self.overhead_s += (js.ms or {}).get(prompt, 0.0) / 1000
            return js.score(txt[x], txt[j], answer_of[own[j]], prompt) >= thr

        def rule_audit(self, x, j):
            """Rule-based spot check of a judge hit (--rule-kind):
              lonely  the judge is sure (score > rule_hi) but the hit stands alone: at least rule_need of the
                      top rule_top cached candidates by cosine (above the cosine floor) score below rule_lo;
                      missing candidates count as below
              low     the judge is unsure: score < rule_low
              rival   a cached candidate with a different answer in the top k scores >= rule_rival
              low_or_rival  either of the two
            Judging candidates the lookup skipped costs judge time."""
            spec = self.g.get("judge")
            if not spec:
                return False
            model, prompt, _ = spec
            js, a = judges[model], self.a
            sc = lambda k: js.score(txt[x], txt[k], answer_of[own[k]], prompt)
            s_j = sc(j)
            idx = np.flatnonzero(self.alive)
            sims = self.S[x, idx]
            ranked = [idx[r] for r in np.argsort(-sims) if sims[r] >= self.g["t"]]

            def extra(k):                         # a judge call the lookup did not make
                self.judge_calls += 1
                self.overhead_s += (js.ms or {}).get(prompt, 0.0) / 1000
                return sc(k)

            kind = a.rule_kind
            if kind in ("low", "low_or_rival") and s_j < a.rule_low:
                return True
            if kind in ("rival", "low_or_rival"):
                return any(extra(k) >= a.rule_rival for k in ranked[: a.k] if k != j and own[k] != own[j])
            if kind == "lonely":
                if s_j <= a.rule_hi:
                    return False
                top = ranked[: a.rule_top]
                low = a.rule_top - len(top) + sum((s_j if k == j else extra(k)) < a.rule_lo for k in top)
                return low >= a.rule_need
            return False
    return JudgedCache


def bench_streams(d, pattern, seeds):
    index_of = {normalize(t): k for k, t in enumerate(d["txt"])}
    return [np.array([index_of[normalize(q["question"])] for q in read_jsonl(pattern.format(seed=s))]) for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--setups", nargs="*", default=list(SETUPS))
    ap.add_argument("--setups-json", help="extra setups as JSON {name: {t, s, slots, family_auto, judge}}")
    ap.add_argument("--workloads", nargs="*", default=["bench", "zipf"])
    ap.add_argument("--bench-pattern", default="data/processed/bench149_seed{seed}.jsonl")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--queries", type=int, default=5000)
    ap.add_argument("--fractions", type=float, nargs="*", default=[0.10, 0.25, 0.50])
    ap.add_argument("--policy", default="group_gdsf")
    ap.add_argument("--audit", type=float, default=0.02, help="borderline spot-check rate (also run without)")
    ap.add_argument("--prefill", action="store_true",
                    help="score every pair above each judge's cosine floor first (batched), so runs never wait")
    # Part 2 defaults, so scripts.cache_capacity.run behaves the same
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--phases", type=int, default=4)
    ap.add_argument("--shift", type=float, default=0.3)
    ap.add_argument("--cost-median", type=float, default=3.0)
    ap.add_argument("--decay", type=int, default=500)
    ap.add_argument("--window", type=int, default=1000)
    ap.add_argument("--freq-cos", type=float, default=0.85)
    ap.add_argument("--near", type=float, default=0.75)
    ap.add_argument("--min-w", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--audit-margin", type=float, default=0.5)
    ap.add_argument("--audit-mode", default="borderline", choices=["borderline", "random", "rule"],
                    help="rule: spot-check sure-but-lonely judge hits (--rule-*), every time it fires")
    ap.add_argument("--rule-hi", type=float, default=0.9)
    ap.add_argument("--rule-lo", type=float, default=0.5)
    ap.add_argument("--rule-top", type=int, default=3)
    ap.add_argument("--rule-need", type=int, default=2)
    ap.add_argument("--rule-kind", default="lonely", choices=["lonely", "low", "rival", "low_or_rival"])
    ap.add_argument("--rule-low", type=float, default=0.01)
    ap.add_argument("--rule-rival", type=float, default=0.1)
    ap.add_argument("--tag", default="", help="suffix for the spot-check rows in summary.md")
    args = ap.parse_args()

    setups = dict(SETUPS)
    if args.setups_json:
        for name, g in json.loads(Path(args.setups_json).read_text()).items():
            g = {k: (NO if v is None and k in ("t", "s") else v) for k, v in g.items()}
            if g.get("judge"):
                g["judge"] = tuple(g["judge"])
            setups[name] = g
    cfg = load_config(args.config)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = OUT / stamp
    out.mkdir(parents=True, exist_ok=True)
    d = setup(cfg, "cpu", args.k, args.near, args.min_w)
    P = scorer_matrix(d)
    groups = {a: g for g, a in enumerate(sorted(set(d["answer_of"].values())))}
    look = LookalikeCheck(d["S"], d["enc"]["sparse"], [groups[d["answer_of"][q]] for q in d["own"]],
                          near=args.near, min_w=args.min_w)
    judges = {g["judge"][0]: JudgeScores(g["judge"][0], args.device, args.dtype)
              for name, g in setups.items() if name in args.setups and g.get("judge")}
    cls = judged_cache_class(judges, d["answer_of"], d["own"], d["txt"])
    if args.prefill:
        for model, js in judges.items():
            floor = min(g["t"] for n, g in setups.items() if n in args.setups and g.get("judge", [None])[0] == model)
            I, J = np.where(d["S"] >= floor)
            js.prefill([(d["txt"][i], d["txt"][j], d["answer_of"][d["own"][j]]) for i, j in zip(I, J)])
    n_q = len(set(d["own"]))

    rows = []
    for workload in args.workloads:
        if workload == "bench":
            streams = bench_streams(d, args.bench_pattern, args.seeds)
            jobs = [(seed, s, {q: 3.0 for q in set(d["own"])}, None) for seed, s in zip(args.seeds, streams)]
            wargs = argparse.Namespace(**{**vars(args), "warmup": 0})
        else:
            jobs = []
            for seed in args.seeds:
                stream, cost = make_stream(d, args.queries, args.alpha, args.phases, args.shift,
                                           args.cost_median, seed)
                jobs += [(seed, stream, cost, max(1, int(round(f * n_q)))) for f in args.fractions]
            wargs = args
        for (seed, stream, cost, cap), name in itertools.product(jobs, args.setups):
            gate = setups[name]
            policy = "unlimited" if cap is None else args.policy
            for rate in (0.0, 1.0 if args.audit_mode == "rule" else args.audit):
                t0 = time.perf_counter()
                r = run(d, P, look, stream, cost, gate, policy, cap, wargs, seed, rate, args.audit_mode, cls)
                own = d["own"][stream]
                reach = float(np.mean([q in set(own[:k]) for k, q in enumerate(own)])) if cap is None else None
                rows.append({"workload": workload, "setup": name, "seed": seed, "capacity": str(cap or "unlimited"),
                             "policy": policy, "spot_check": rate, "audit_mode": args.audit_mode if rate else "none", "best_possible": reach, **r})
                key = "all" if workload == "bench" else "steady"
                print(f"{workload:5} {name:28} seed {seed} cap {str(cap):>9} spot {rate:<4} correct "
                      f"{r[key + '_correct']:.3f} wrong {r[key + '_wrong']:.3f} saved "
                      f"{r[key + '_saved_s_per_query']:.2f}s judge/q {r['judge_calls_per_query']:.2f} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
        for js in judges.values():
            js.save()

    df = pd.DataFrame(rows)
    lines = [f"# End to end ({stamp})", "",
             "Cells: correct hits (wrong hits) as shares of queries, then RAG seconds saved per query net of "
             "judge time, then judge calls per query. bench = 460-query cold-start streams, unlimited cache, "
             "every metric over all queries. zipf = Part 2 workload after the first "
             f"{args.warmup} queries, policy {args.policy}. Spot checks: {args.audit:.0%} of borderline hits "
             "(scorer setups) or of all semantic hits (setups without the scorer).", ""]
    for workload in args.workloads:
        s = df[df.workload == workload]
        key = "all" if workload == "bench" else "steady"
        m = s.groupby(["setup", "capacity", "spot_check"], sort=False).mean(numeric_only=True).reset_index()
        m["cell"] = [f"{c:.1%} ({w:.1%}) {v:.2f}s j{jc:.2f}" for c, w, v, jc in
                     zip(m[f"{key}_correct"], m[f"{key}_wrong"], m[f"{key}_saved_s_per_query"],
                         m["judge_calls_per_query"])]
        label = f"{args.audit_mode}: {args.rule_kind}" if args.audit_mode == "rule" else args.audit_mode
        m["row"] = m["setup"] + np.where(m.spot_check > 0, f" + spot checks ({label}{args.tag})", "")
        piv = m.pivot(index="row", columns="capacity", values="cell").reindex(list(dict.fromkeys(m["row"])))
        if workload == "bench":
            lines += [f"## bench (best possible {s['best_possible'].mean():.1%})", "", md_table(piv), ""]
        else:
            piv = piv[[c for c in map(str, sorted(int(x) for x in piv.columns))]]
            piv.columns = [f"{c} entries ({int(c) / n_q:.0%})" for c in piv.columns]
            lines += ["## zipf", "", md_table(piv), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({**vars(args), "setups": {k: setups[k] for k in args.setups}},
                                             indent=2, default=str))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
