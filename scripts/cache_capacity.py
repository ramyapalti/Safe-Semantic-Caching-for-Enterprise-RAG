"""Part 2: a cache with limited space. When a question misses and the cache is full, should the new
question be saved, and which entry should make room?

Workload (synthetic, from the existing phrasings): question popularity follows a Zipf law (exponent
--alpha), and at each of --phases boundaries a share --shift of the questions swap popularity ranks,
so what is popular changes over time. Each query picks a question by popularity, then one of its
phrasings uniformly. Word-for-word repeats therefore happen; they are reported separately
(exact_hits) from semantic hits. Each question gets a synthetic RAG cost (log-normal, median
--cost-median seconds), fixed per seed, so cost-aware policies have something to use.

A cache entry is one saved phrasing with its answer (what SafeCache stores). Lookup: exact text
first; otherwise the top-k cached phrasings by cosine walk through the fixed checks from Part 1
(learned scorer, optional slot rules, automatic family check that only sees what is in the cache);
the first accepted candidate is served. On a miss the RAG answer is computed and the policy decides
whether to save it and, if the cache is full, which entry to drop. Hits never insert.

Policies (capacity in entries):
  unlimited    nothing is ever dropped (ceiling)
  random       drop a random entry
  fifo         drop the oldest entry
  lru          drop the least recently used entry
  lfu          drop the entry with the fewest hits; hit counts halve every --decay queries
  gdsf         GreedyDual-Size-Frequency: keep entries with high hits x RAG cost; ages via inflation
  tinylfu      admission filter + LRU: save the newcomer only if recent queries hit its neighbourhood
               (cosine >= --freq-cos within the last --window queries) more often than the LRU victim's
  risk_gdsf    gdsf, with priority divided by (1 + look-alike neighbours in the cache): entries that sit
               next to a different answer cost wrong hits
  group_gdsf   gdsf, with hits counted per answer and split over that answer's cached phrasings, so a
               popular answer can keep several phrasings but not crowd out other answers
  dedup_gdsf   gdsf, and never save a phrasing whose answer is already cached (space over coverage)

Spot checks (--audit-rates, --audit-modes): on a semantic hit, with probability r, also run RAG and
serve the fresh answer. If it differs from the cached answer, the new question is saved as its own
entry, so the automatic family check learns the look-alike exists. A look-alike that always hits the
wrong entry would otherwise never miss, never be saved, and never be learned.
  random       any semantic hit may be checked
  borderline   only hits whose scorer score is in the lower --audit-margin of the accepted range
               (setups without the learned scorer fall back to random)
Spot-checked queries are not hits (RAG ran, nothing was saved in time) and are never wrong.
In this simulation two answers "differ" exactly when they belong to different questions; a real
deployment needs an answer comparison (same sources and same figures, or an LLM check).

  python -m scripts.cache_capacity --config configs/local_149.yaml
Writes results/local/capacity/<timestamp>/: runs.csv, summary.md, run.json.
"""
import argparse
import itertools
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from safecache.config import load_config
from safecache.lookalikes import LookalikeCheck
from safecache.slot_lexicon import SlotChecker
from scripts.warm_ablation import md_table, scorer_matrix, setup

OUT = Path("results/local/capacity")
POLICIES = ["random", "fifo", "lru", "lfu", "gdsf", "tinylfu", "risk_gdsf", "group_gdsf", "dedup_gdsf"]
# fixed checks from Part 1: in-sample thresholds at the 5% cap (results/local/warm, no-judge rows)
GATES = {
    "scorer+slots+family_auto": {"t": 0.50, "s": 0.9677, "slots": True},
    "scorer+family_auto": {"t": 0.50, "s": 0.9834, "slots": False},
}


# ---------------------------------------------------------------- workload
def make_stream(d, n_queries, alpha, phases, shift, cost_median, seed):
    rng = np.random.default_rng(seed)
    qids = sorted(set(d["own"]))
    phr = {q: np.flatnonzero(d["own"] == q) for q in qids}
    m = len(qids)
    weight = 1.0 / np.arange(1, m + 1) ** alpha
    rank = rng.permutation(m)                                  # rank[k] of question qids[k]
    out = []
    per = int(np.ceil(n_queries / phases))
    for p in range(phases):
        if p:
            moved = rng.choice(m, size=int(shift * m), replace=False)
            rank[moved] = rng.permutation(rank[moved])          # these questions swap popularity
        prob = weight[rank] / weight[rank].sum()
        for k in rng.choice(m, size=min(per, n_queries - len(out)), p=prob):
            out.append(int(rng.choice(phr[qids[k]])))
    cost = dict(zip(qids, cost_median * np.exp(rng.normal(0, 0.6, m))))
    return np.array(out), cost


# ---------------------------------------------------------------- cache with a policy
class Cache:
    def __init__(self, d, P, gate, policy, capacity, look, cost, args, seed):
        self.d, self.P, self.g, self.policy, self.cap = d, P, gate, policy, capacity
        self.look, self.cost, self.a = look, cost, args
        self.S = d["S"].copy()
        np.fill_diagonal(self.S, 1.0)
        self.alive = np.zeros(d["n"], bool)
        self.meta = {}                     # entry -> dict(ins, last, freq, Lb = GDSF inflation at last access)
        self.L = 0.0                       # GDSF inflation value
        self.gfreq = {}                    # answer group -> decayed hits (group_gdsf)
        self.recent = deque(maxlen=args.window)
        self.rng = np.random.default_rng(seed)
        self.slots = SlotChecker()
        self.group = look.group
        self.overhead_s = 0.0              # time spent on checks for the current query (judge calls)
        self.judge_calls = 0

    # ---- lookup
    def lookup(self, x):
        if self.alive[x]:
            return x, True
        idx = np.flatnonzero(self.alive)
        if not len(idx):
            return None, False
        sims = self.S[x, idx]
        order = np.argsort(-sims)[: self.a.k]
        txt, sparse = self.d["txt"], self.d["enc"]["sparse"]
        for r in order:
            j = idx[r]
            if sims[r] < self.g["t"] or self.P[x, j] < self.g["s"]:
                continue
            if self.g["slots"] and not self.slots.check(txt[x], txt[j])[0]:
                continue
            if self.g.get("family_auto", True) and not self.look.check(sparse[x], j, alive=self.alive)[0]:
                continue
            if not self.extra_check(x, j):
                continue
            return j, False
        return None, False

    def extra_check(self, x, j):
        """Hook for a last check (scripts/end_to_end.py adds the judge). May add to self.overhead_s."""
        return True

    def rule_audit(self, x, j):
        """Hook for the rule-based spot check (scripts/end_to_end.py, needs judge scores)."""
        return False

    # ---- policy bookkeeping
    def _ent_cost(self, j):
        return self.cost[self.d["own"][j]]

    def _risk(self, j):
        near = self.alive & (self.S[j] >= self.a.near) & (self.group != self.group[j])
        near[j] = False
        return int(near.sum())

    def _value(self, j):
        m = self.meta[j]
        if self.policy == "group_gdsf":
            g = self.group[j]
            n_g = int((self.alive & (self.group == g)).sum())
            return self.gfreq.get(g, 1.0) * self._ent_cost(j) / max(n_g, 1)
        v = m["freq"] * self._ent_cost(j)
        if self.policy == "risk_gdsf":
            v /= 1 + self._risk(j)
        return v

    def _touch(self, j, t, hit):
        m = self.meta[j]
        m["last"] = t
        if hit:
            m["freq"] += 1
            g = self.group[j]
            self.gfreq[g] = self.gfreq.get(g, 0.0) + 1
        m["Lb"] = self.L

    def decay(self):
        for m in self.meta.values():
            m["freq"] *= 0.5
        for g in self.gfreq:
            self.gfreq[g] *= 0.5

    def _neigh_freq(self, x):
        if not self.recent:
            return 0
        return int((self.S[x, list(self.recent)] >= self.a.freq_cos).sum())

    def victim(self):
        keys = list(self.meta)
        p = self.policy
        if p == "random":
            return keys[self.rng.integers(len(keys))]
        if p == "fifo":
            return min(keys, key=lambda j: self.meta[j]["ins"])
        if p in ("lru", "tinylfu"):
            return min(keys, key=lambda j: self.meta[j]["last"])
        if p == "lfu":
            return min(keys, key=lambda j: (self.meta[j]["freq"], self.meta[j]["last"]))
        # GDSF: priority = inflation value at the entry's last access + its current value
        return min(keys, key=lambda j: (self._prio(j), self.meta[j]["last"]))

    def _prio(self, j):
        return self.meta[j]["Lb"] + self._value(j)

    def miss(self, x, t):
        """Returns 'saved', 'saved+evicted', 'refused' or 'dedup'."""
        if self.policy == "dedup_gdsf" and (self.alive & (self.group == self.group[x])).any():
            return "dedup"
        status = "saved"
        if self.cap is not None and len(self.meta) >= self.cap:
            v = self.victim()
            if self.policy == "tinylfu" and self._neigh_freq(x) <= self._neigh_freq(v):
                return "refused"
            if self.policy.endswith("gdsf"):
                self.L = self._prio(v)
            del self.meta[v]
            self.alive[v] = False
            status = "saved+evicted"
        self.alive[x] = True
        self.meta[x] = {"ins": t, "last": t, "freq": 1.0, "Lb": self.L}
        g = self.group[x]
        self.gfreq[g] = self.gfreq.get(g, 0.0) + 1
        return status


def run(d, P, look, stream, cost, gate, policy, capacity, args, seed, audit_rate=0.0, audit_mode="random",
        cache_cls=None):
    c = (cache_cls or Cache)(d, P, gate, policy, capacity, look, cost, args, seed)
    own = d["own"]
    n = len(stream)
    hit_kind = np.zeros(n, np.int8)  # 0 miss, 1 exact hit, 2 semantic correct, 3 semantic wrong, 4 spot-checked
    saved_s = np.zeros(n)
    status = {}
    caught = 0
    arng = np.random.default_rng(seed + 1000)
    if not np.isfinite(gate["s"]) and audit_mode == "borderline":   # no learned scorer: spot-check at random
        audit_mode = "random"
    border = gate["s"] + args.audit_margin * (1 - gate["s"]) if audit_mode == "borderline" else None
    for t, x in enumerate(stream):
        if t and t % args.decay == 0:
            c.decay()
        j, exact = c.lookup(x)
        if j is not None and not exact and audit_rate > 0 and \
                (audit_mode == "random" or (audit_mode == "borderline" and P[x, j] < border) or
                 (audit_mode == "rule" and c.rule_audit(x, j))) and arng.random() < audit_rate:
            hit_kind[t] = 4
            if own[j] != own[x]:              # fresh answer differs: save the question as its own entry
                caught += 1
                s = c.miss(x, t)
                status[s] = status.get(s, 0) + 1
            else:
                c._touch(j, t, hit=True)
        elif j is not None:
            correct = own[j] == own[x]
            hit_kind[t] = 1 if exact else (2 if correct else 3)
            saved_s[t] = cost[own[x]] if correct else 0.0
            c._touch(j, t, hit=True)
        else:
            s = c.miss(x, t)
            status[s] = status.get(s, 0) + 1
        c.recent.append(x)
        saved_s[t] -= c.overhead_s            # net of judge time, paid on hits and misses alike
        c.overhead_s = 0.0
    w = args.warmup
    out = {}
    for name, sl in (("all", slice(None)), ("steady", slice(w, None))):
        h = hit_kind[sl]
        hits = (h > 0).sum()
        out.update({
            f"{name}_correct": round(float(np.isin(h, (1, 2)).mean()), 4),
            f"{name}_wrong": round(float((h == 3).mean()), 4),
            f"{name}_wrong_per_served": round(float((h == 3).sum() / hits), 4) if hits else 0.0,
            f"{name}_exact": round(float((h == 1).mean()), 4),
            f"{name}_semantic_correct": round(float((h == 2).mean()), 4),
            f"{name}_saved_s_per_query": round(float(saved_s[sl].mean()), 3),
        })
        out[f"{name}_spot_checked"] = round(float((h == 4).mean()), 4)
    out["wrong_caught_by_spot_checks"] = caught
    out["judge_calls_per_query"] = round(c.judge_calls / n, 3)
    out.update({f"n_{k}": v for k, v in status.items()})
    out["entries_end"] = int(c.alive.sum())
    out["answers_end"] = int(len(set(look.group[c.alive])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/local_149.yaml")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--queries", type=int, default=5000)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--alpha", type=float, default=1.0, help="Zipf exponent of question popularity")
    ap.add_argument("--phases", type=int, default=4, help="popularity shifts at each phase boundary")
    ap.add_argument("--shift", type=float, default=0.3, help="share of questions that swap ranks per shift")
    ap.add_argument("--cost-median", type=float, default=3.0, help="median synthetic RAG cost (s)")
    ap.add_argument("--fractions", type=float, nargs="*", default=[0.10, 0.25, 0.50],
                    help="capacity as a share of the distinct questions")
    ap.add_argument("--decay", type=int, default=500, help="lfu / gdsf hit counts halve every N queries")
    ap.add_argument("--window", type=int, default=1000, help="tinylfu: recent queries remembered")
    ap.add_argument("--freq-cos", type=float, default=0.85, help="tinylfu: cosine that counts as the same topic")
    ap.add_argument("--near", type=float, default=0.75, help="family check and risk: look-alike cosine")
    ap.add_argument("--min-w", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000, help="steady_* metrics skip these first queries")
    ap.add_argument("--policies", nargs="*", default=POLICIES)
    ap.add_argument("--audit-rates", type=float, nargs="*", default=[0.0])
    ap.add_argument("--audit-modes", nargs="*", default=["random"])
    ap.add_argument("--out", default=str(OUT), help="folder for the <timestamp>/ run folder")
    ap.add_argument("--audit-margin", type=float, default=0.5,
                    help="borderline = scorer score below s + margin x (1 - s)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = Path(args.out) / stamp
    out.mkdir(parents=True, exist_ok=True)
    d = setup(cfg, args.device, args.k, args.near, args.min_w)
    t0 = time.perf_counter()
    P = scorer_matrix(d)
    print(f"scorer matrix in {time.perf_counter() - t0:.0f}s", flush=True)
    groups = {a: g for g, a in enumerate(sorted(set(d["answer_of"].values())))}
    look = LookalikeCheck(d["S"], d["enc"]["sparse"], [groups[d["answer_of"][q]] for q in d["own"]],
                          near=args.near, min_w=args.min_w)
    n_q = len(set(d["own"]))
    caps = [None] + [max(1, int(round(f * n_q))) for f in args.fractions]

    rows = []
    for seed in args.seeds:
        stream, cost = make_stream(d, args.queries, args.alpha, args.phases, args.shift, args.cost_median, seed)
        distinct = len(set(d["own"][stream]))
        for gname, gate in GATES.items():
            for cap in caps:
                audits = [(0.0, "none")] + [(r, m) for r in args.audit_rates if r > 0 for m in args.audit_modes]
                for policy, (rate, mode) in itertools.product(
                        ["unlimited"] if cap is None else args.policies, audits):
                    t0 = time.perf_counter()
                    r = run(d, P, look, stream, cost, gate, policy, cap, args, seed, rate, mode)
                    rows.append({"seed": seed, "gate": gname, "capacity": str(cap or "unlimited"),
                                 "capacity_share": round(cap / n_q, 2) if cap else None, "policy": policy,
                                 "audit_rate": rate, "audit_mode": mode,
                                 "distinct_questions_in_stream": distinct, **r})
                    print(f"seed {seed} {gname:25} cap {str(cap):>9} {policy:11} audit {mode}@{rate:<5} "
                          f"correct {r['steady_correct']:.3f} wrong {r['steady_wrong']:.3f} "
                          f"saved {r['steady_saved_s_per_query']:.2f}s ({time.perf_counter() - t0:.0f}s)", flush=True)
                    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    mean = df.groupby(["gate", "capacity", "policy", "audit_mode", "audit_rate"], sort=False).mean(
        numeric_only=True).reset_index()
    lines = [f"# Cache capacity ({stamp})", "",
             f"{args.queries} queries x {len(args.seeds)} seeds, Zipf alpha {args.alpha}, {args.phases} phases "
             f"({args.shift:.0%} of questions swap ranks at each shift). Steady state = after the first "
             f"{args.warmup} queries. Capacity in entries ({n_q} distinct questions, {d['n']} phrasings).",
             "Cells: correct hits (wrong hits) as shares of queries; then RAG seconds saved per query by "
             "correct hits.", ""]
    for gname in GATES:
        s = mean[mean.gate == gname].copy()
        s["cell"] = [f"{c:.1%} ({w:.1%}) {sv:.2f}s" for c, w, sv in
                     zip(s.steady_correct, s.steady_wrong, s.steady_saved_s_per_query)]
        s["row"] = s["policy"] + np.where(s.audit_mode == "none", "",
                                          " + spot " + s.audit_mode + " " + (100 * s.audit_rate).map("{:g}%".format))
        piv = s.pivot(index="row", columns="capacity", values="cell")
        piv = piv.reindex(list(dict.fromkeys(s["row"])))[[str(c or "unlimited") for c in caps]]
        piv.columns = ["unlimited" if c is None else f"{c} entries ({c / n_q:.0%})" for c in caps]
        lines += [f"## {gname}", "", md_table(piv), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({**vars(args), "gates": GATES, "capacities": caps}, indent=2))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
