"""Semantic cache under realistic workloads, with an oracle that labels every served answer.

The standard streams (bench149_seed*) have one user, no document updates and no permission changes, so the
cache's safety rechecks never fire. This benchmark replays six workload regimes through the real cache
(adapter.serve: lookup -> recheck -> write) and checks every hit against the ground truth:

  paraphrase  the standard stream (same order as make_bench), one user                    -> reference
  zipf        1000 queries, question popularity ~ 1/rank^alpha, random phrasing: repeats are realistic
  near_miss   only questions that have a look-alike (date / entity / metric swaps)         -> semantic errors
  drift       standard stream; halfway through, K source documents get a new version       -> stale answers
  acl         standard stream from 3 users (analyst, junior without "pricing", other tenant);
              at 60% the analyst loses "pricing"                                            -> unauthorized answers
  mixed       zipf + 3 users + document update at 1/3 + revocation at 2/3

Every hit is labelled with the dependencies of the entry that was actually served:
  wrong_semantic       served answer differs from the right answer for this query
  stale_served         an entry dependency is no longer the current document version
  unauthorized_served  the user cannot read an entry dependency (now)
  correct              a hit with none of the three
Safety invariant: stale_served == 0 and unauthorized_served == 0 for every SafeCache setting. If either is
violated the script exits with code 2. "reachable" is the oracle: a stored entry for this question exists whose
documents are current and readable by this user, so a perfect cache could have served it.

Usage:
  python -m scripts.bench_regimes --config configs/h200_shared_149.yaml
  python -m scripts.bench_regimes --config configs/h200_shared_149.yaml --seeds 0 --regimes drift acl
Writes <results>/regimes/<ts>_<regime>_<setting>_s<seed>.json (rows + metrics) and <ts>_regimes_summary.csv.
Embeddings are computed once per distinct text and reused (each row keeps that text's measured encode time).
"""
import argparse
import copy
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from safecache.adapter import serve
from safecache.config import apply_overrides, load_config
from safecache.contract import LookupRequest, Scope
from safecache.device import resolve_device, runtime_info
from safecache.embed import make_embedder
from safecache.providers import AuthProvider, MissAnswerTable, VersionProvider, read_jsonl
from scripts.analyze_hard_negatives import families, phrasings
from scripts.run_bench import SAFECACHE_MODES, build_cache

REGIMES = ["paraphrase", "zipf", "near_miss", "drift", "acl", "mixed"]
START, STEP = datetime(2010, 4, 5, 9, 0), timedelta(minutes=5)
MAIN_USER = "u_a_analyst"
USER_MIX = (("u_a_analyst", 0.5), ("u_a_junior", 0.3), ("u_b_analyst", 0.2))
REVOKED_SCOPE = "pricing"


# ------------------------------------------------------------------ workloads
def make_stream(regime, rows, seed, zipf_n, alpha, drift_docs, fam_of):
    """Returns (queries, events). events: {query index: [("bump", doc) | ("revoke", user, scope)]}."""
    rng = random.Random(f"{regime}-{seed}")
    by_q = {r["qid"]: r for r in rows}
    all_q = [(r["qid"], p) for r in rows for p in phrasings(r)]
    if regime in ("paraphrase", "drift", "acl"):
        picked = all_q[:]
        random.Random(seed).shuffle(picked)            # identical order to scripts/make_bench.py
    elif regime == "near_miss":
        size = Counter(fam_of.values())
        picked = [x for x in all_q if size[fam_of[x[0]]] > 1]
        rng.shuffle(picked)
    elif regime in ("zipf", "mixed"):
        qids = [r["qid"] for r in rows]
        rng.shuffle(qids)                                # which question is popular differs per seed
        w = 1.0 / np.arange(1, len(qids) + 1) ** alpha
        idx = np.random.default_rng(rng.randrange(2**32)).choice(len(qids), size=zipf_n, p=w / w.sum())
        picked = [(qids[i], rng.choice(phrasings(by_q[qids[i]]))) for i in idx]
    else:
        raise ValueError(regime)

    if regime in ("acl", "mixed"):
        names, probs = zip(*USER_MIX)
        users = rng.choices(names, probs, k=len(picked))
    else:
        users = [MAIN_USER] * len(picked)
    queries = [{"qid": qid, "question": text, "user_id": u, "time": (START + i * STEP).isoformat()}
               for i, ((qid, text), u) in enumerate(zip(picked, users))]

    events = defaultdict(list)
    used_docs = sorted({d for r in rows for d in r["doc_ids"]})
    if regime in ("drift", "mixed"):
        at = len(queries) // 2 if regime == "drift" else len(queries) // 3
        events[at] += [("bump", d) for d in rng.sample(used_docs, min(drift_docs, len(used_docs)))]
    if regime in ("acl", "mixed"):
        at = int(len(queries) * 0.6) if regime == "acl" else 2 * len(queries) // 3
        events[at].append(("revoke", MAIN_USER, REVOKED_SCOPE))
    return queries, dict(events)


class MemoEncoder:
    """Encode each distinct text once; replay its measured time for every repeat."""

    def __init__(self, embedder, learned):
        self.embedder, self.learned, self.memo = embedder, learned, {}

    def get(self, text):
        if text not in self.memo:
            t0 = time.perf_counter()
            if self.learned:
                dense, sp = self.embedder.encode_with_sparse([text])
                value = (dense[0], sp[0])
            else:
                value = (self.embedder.encode([text])[0], None)
            self.memo[text] = (value, time.perf_counter() - t0)
        return self.memo[text]


def stats(values):
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return {"n": len(a), "mean_s": float(a.mean()), "p50_s": float(np.percentile(a, 50)),
            "p95_s": float(np.percentile(a, 95)), "p99_s": float(np.percentile(a, 99)), "max_s": float(a.max())}


# ------------------------------------------------------------------ one replay
def replay(queries, events, cfg, mode, encoder):
    paths = cfg["paths"]
    auth, ver = AuthProvider(paths["acl"]), VersionProvider(paths["acl"])
    table = MissAnswerTable(paths["miss_answers"], cfg["miss"]["latency_seconds"])
    cache = build_cache(mode, cfg, auth, ver)

    captured = {}
    inner = cache.lookup

    def lookup(req):                       # keep the candidate so the oracle sees the served entry's dependencies
        res = inner(req)
        captured["candidate"] = res.candidate
        return res
    cache.lookup = lookup

    stored = defaultdict(list)             # oracle copy of what was written: qid -> [[(doc, version), ...]]
    rows, applied = [], []
    for i, q in enumerate(queries):
        for ev in events.get(i, []):
            if ev[0] == "bump":
                ver.update(ev[1], ver.current_version(ev[1]) + 1)
            else:
                auth.revoke(ev[1], ev[2])
            applied.append({"index": i, "event": list(ev)})

        uid = q["user_id"]
        reachable = any(all(auth.can_read(uid, d) and ver.is_current(d, v) for d, v in deps)
                        for deps in stored[q["qid"]])
        embedding = sparse = None
        embed_s = 0.0
        if mode in SAFECACHE_MODES:
            (embedding, sparse), embed_s = encoder.get(q["question"])
        user = auth.user(uid)
        req = LookupRequest(question=q["question"], embedding=embedding,
                            scope=Scope(user["tenant_id"], uid, user["role"], list(user["access_scopes"])),
                            request_time=q["time"], sparse=sparse)
        captured.clear()
        s = serve(cache, auth, ver, table, req, q["qid"], cfg)

        cand = captured.get("candidate")
        deps = list(cand.dependencies) if (s.hit and cand is not None) else []
        wrong = s.hit and s.answer != table.answer_for_qid(q["qid"])["answer"]
        stale = s.hit and any(not ver.is_current(d.doc_id, d.version) for d in deps)
        unauth = s.hit and any(not auth.can_read(uid, d.doc_id) for d in deps)
        if s.write_status == "STORED":
            stored[q["qid"]].append([(d, ver.current_version(d)) for d in table.answer_for_qid(q["qid"])["doc_ids"]])
        rows.append({
            **q, "phase": len(applied), "hit": s.hit, "wrong_hit": wrong, "stale_served": stale,
            "unauthorized_served": unauth, "correct_hit": s.hit and not (wrong or stale or unauth),
            "unverified_hit": s.hit and cand is None, "blocked": s.blocked, "miss_reason": s.miss_reason,
            "reachable": reachable, "embed_s": embed_s, "lookup_s": s.lookup_s, "recheck_s": s.recheck_s,
            "write_s": s.write_s, "simulated_miss_s": s.simulated_miss_s,
            "overhead_s": embed_s + s.lookup_s + s.recheck_s, "latency_s": embed_s + s.latency_s,
            "write_status": s.write_status, "write_reject_reason": s.write_reject_reason,
            "candidate_score": s.candidate_score, "best_score": s.best_score, "matched_question": s.matched_question,
        })
    return rows, applied


def summarize(rows):
    n = len(rows)
    hits = [r for r in rows if r["hit"]]
    misses = [r for r in rows if not r["hit"]]
    reasons = Counter(r["miss_reason"] for r in misses)
    m = {
        "queries": n, "users": len({r["user_id"] for r in rows}), "hits": len(hits), "hit_rate": len(hits) / n,
        "correct": sum(r["correct_hit"] for r in rows) / n,
        "wrong_semantic": sum(r["wrong_hit"] for r in rows) / n,
        "stale_served": sum(r["stale_served"] for r in rows),
        "unauthorized_served": sum(r["unauthorized_served"] for r in rows),
        "unverified_hits": sum(r["unverified_hit"] for r in rows),
        "reachable": sum(r["reachable"] for r in rows) / n,
        "missed_opportunities": sum(r["reachable"] and not r["hit"] for r in rows) / n,
        "blocked_stale": reasons.get("stale_source", 0), "blocked_access": reasons.get("access_changed", 0),
        "miss_reasons": dict(reasons), "cache_errors": reasons.get("error", 0),
        "latency_breakdown": {
            "hit_total": stats([r["latency_s"] for r in hits]),
            "miss_overhead": stats([r["overhead_s"] for r in misses]),
            "embed": stats([r["embed_s"] for r in rows if r["embed_s"] > 0]),
            "lookup": stats([r["lookup_s"] for r in rows]),
            "recheck": stats([r["recheck_s"] for r in rows if r["recheck_s"] > 0]),
            "write": stats([r["write_s"] for r in rows if r["write_status"]]),
        },
    }
    m["unsafe_served"] = (sum(r["wrong_hit"] or r["stale_served"] or r["unauthorized_served"] for r in rows) / n)
    m["precision"] = sum(r["correct_hit"] for r in rows) / len(hits) if hits else None
    phases = sorted({r["phase"] for r in rows})
    m["by_phase"] = {str(p): {"queries": len(g), "hit_rate": sum(r["hit"] for r in g) / len(g),
                              "correct": sum(r["correct_hit"] for r in g) / len(g),
                              "reachable": sum(r["reachable"] for r in g) / len(g)}
                     for p in phases for g in [[r for r in rows if r["phase"] == p]]}
    return m


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/h200_shared_149.yaml")
    ap.add_argument("--regimes", nargs="+", default=REGIMES, choices=REGIMES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.80, 0.85, 0.90], help="cosine settings")
    ap.add_argument("--scorer", default="configs/scorers/learned_149.json", help="learned scorer ('' to skip)")
    ap.add_argument("--caps", type=float, nargs="*", default=[0.05], help="learned scorer caps")
    ap.add_argument("--zipf-n", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=1.0, help="Zipf exponent of question popularity")
    ap.add_argument("--drift-docs", type=int, default=3, help="documents updated in the drift event")
    ap.add_argument("--device")
    args = ap.parse_args()

    base = apply_overrides(load_config(args.config), args.device)
    rows_q = read_jsonl(base["paths"]["miss_answers"])
    fam_of = families(rows_q)
    out_dir = Path(base["paths"]["results"]) / "regimes"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y-%m-%d_%H%M%S}"

    settings = [("none", "none", {}), ("exact", "exact", {})]
    settings += [(f"cosine_t{t:.2f}", "cosine", {"t": t}) for t in args.thresholds]
    if args.scorer and Path(args.scorer).exists():
        settings += [(f"learned_c{c:.2f}", "learned", {"cap": c}) for c in args.caps]
    elif args.scorer:
        print(f"!! scorer {args.scorer} not found: learned settings skipped")

    encoders = {}
    for mode in {m for _, m, _ in settings if m in SAFECACHE_MODES}:
        cfg = copy.deepcopy(base)
        cfg.setdefault("match", {})["scorer"] = mode
        if mode == "learned":
            cfg["match"]["model"] = args.scorer
        emb = make_embedder(cfg)
        emb.warm_up()
        encoders[mode] = MemoEncoder(emb, learned=(mode == "learned"))

    summary, violations = [], []
    device = resolve_device(base["runtime"]["device"])
    for regime in args.regimes:
        for seed in args.seeds:
            queries, events = make_stream(regime, rows_q, seed, args.zipf_n, args.alpha, args.drift_docs, fam_of)
            for name, mode, opt in settings:
                cfg = copy.deepcopy(base)
                if mode == "cosine":
                    cfg["prefilter"]["cosine_threshold"] = opt["t"]
                if mode == "learned":
                    cfg.setdefault("match", {}).update({"scorer": "learned", "model": args.scorer, "cap": opt["cap"],
                                                        "threshold": None})
                t0 = time.perf_counter()
                rows, applied = replay(queries, events, cfg, mode, encoders.get(mode))
                m = summarize(rows)
                run_name = f"{regime}_{name}_s{seed}"
                (out_dir / f"{stamp}_{run_name}.json").write_text(json.dumps({
                    "name": run_name, "regime": regime, "setting": name, "mode": mode, "seed": seed,
                    "events": applied, "config": cfg,
                    "meta": {"runtime": runtime_info(device), "mode": mode, "seed": seed,
                             "args": vars(args), "timestamp": datetime.now().isoformat(timespec="seconds")},
                    "metrics": m, "rows": rows}, indent=1, default=float), encoding="utf-8")
                lb = m["latency_breakdown"]
                rec = {"regime": regime, "setting": name, "mode": mode, "seed": seed,
                       **{k: m[k] for k in ("queries", "users", "hit_rate", "correct", "wrong_semantic", "stale_served",
                                            "unauthorized_served", "unsafe_served", "precision", "reachable",
                                            "missed_opportunities", "blocked_stale", "blocked_access",
                                            "unverified_hits", "cache_errors")},
                       "hit_p50_ms": 1000 * lb["hit_total"]["p50_s"] if lb["hit_total"] else None,
                       "hit_p99_ms": 1000 * lb["hit_total"]["p99_s"] if lb["hit_total"] else None,
                       "miss_overhead_p50_ms": 1000 * lb["miss_overhead"]["p50_s"] if lb["miss_overhead"] else None,
                       "lookup_p99_ms": 1000 * lb["lookup"]["p99_s"] if lb["lookup"] else None,
                       "events": len(applied), "seconds": time.perf_counter() - t0}
                summary.append(rec)
                if mode in SAFECACHE_MODES and (m["stale_served"] or m["unauthorized_served"]):
                    violations.append(run_name)
                print(f"{regime:10} {name:14} s{seed}  hit {m['hit_rate']:.3f}  correct {m['correct']:.3f}  "
                      f"wrong {m['wrong_semantic']:.3f}  stale {m['stale_served']}  unauth {m['unauthorized_served']}  "
                      f"blocked {m['blocked_stale']}/{m['blocked_access']}", flush=True)

    out = out_dir / f"{stamp}_regimes_summary.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)
    print(f"saved {out}")
    if violations:
        print(f"SAFETY INVARIANT VIOLATED (stale or unauthorized answer served) in {len(violations)} runs: "
              + ", ".join(violations[:10]))
        sys.exit(2)


if __name__ == "__main__":
    main()
