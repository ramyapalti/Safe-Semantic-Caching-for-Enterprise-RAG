"""Replay a query stream and save metrics.
Usage: python -m scripts.run_bench --name plain_cosine --mode cosine --threshold 0.85
"""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from safecache.adapter import serve
from safecache.baselines import ExactCache, NoCache
from safecache.cache import SafeCache
from safecache.config import load_config
from safecache.contract import LookupRequest, Scope
from safecache.embed import Embedder
from safecache.providers import AuthProvider, MissAnswerTable, VersionProvider, read_jsonl

MISS_COST_SCENARIOS = [1, 2, 5, 10, 30]


def command_output(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    if not values:
        return None
    a = np.array(values, dtype=float)
    return {
        "n": len(values),
        "mean_s": float(a.mean()),
        "p50_s": float(np.percentile(a, 50)),
        "p95_s": float(np.percentile(a, 95)),
        "max_s": float(a.max()),
    }


def build_cache(mode, cfg, auth, ver):
    if mode == "none":
        return NoCache()
    if mode == "exact":
        return ExactCache(auth, ver)
    return SafeCache(cfg, auth, ver)


def run_stream(name, queries_file, cfg, mode="cosine", embedder=None, seed=None):
    paths = cfg["paths"]
    auth = AuthProvider(paths["acl"])
    ver = VersionProvider(paths["acl"])
    table = MissAnswerTable(paths["miss_answers"], cfg["miss"]["latency_seconds"])
    cache = build_cache(mode, cfg, auth, ver)

    rows = []
    stored_qids = set()
    for q in read_jsonl(queries_file):
        reachable = q["qid"] in stored_qids
        embedding = None
        embed_s = 0.0
        if mode == "cosine":
            t0 = time.perf_counter()
            embedding = embedder.encode([q["question"]])[0]
            embed_s = time.perf_counter() - t0

        user = auth.user(q["user_id"])
        req = LookupRequest(
            question=q["question"],
            embedding=embedding,
            scope=Scope(user["tenant_id"], q["user_id"], user["role"], list(user["access_scopes"])),
            request_time=q["time"],
        )
        s = serve(cache, auth, ver, table, req, q["qid"], cfg)
        expected = table.answer_for_qid(q["qid"])["answer"]
        wrong_hit = s.hit and s.answer != expected

        rows.append({
            **q,
            "hit": s.hit,
            "wrong_hit": wrong_hit,
            "blocked": s.blocked,
            "miss_reason": s.miss_reason,
            "reachable": reachable,
            "embed_s": embed_s,
            "lookup_s": s.lookup_s,
            "recheck_s": s.recheck_s,
            "write_s": s.write_s,
            "simulated_miss_s": s.simulated_miss_s,
            "overhead_s": embed_s + s.lookup_s + s.recheck_s,
            "latency_s": embed_s + s.latency_s,
            "write_status": s.write_status,
            "write_reject_reason": s.write_reject_reason,
            "candidate_score": s.candidate_score,
            "best_score": s.best_score,
            "matched_question": s.matched_question,
        })
        if s.write_status == "STORED":
            stored_qids.add(q["qid"])

    n = len(rows)
    hit_rows = [r for r in rows if r["hit"]]
    miss_rows = [r for r in rows if not r["hit"]]
    hits = len(hit_rows)
    wrong = sum(r["wrong_hit"] for r in rows)
    unique_qids = len({r["qid"] for r in rows})
    all_latency = np.array([r["latency_s"] for r in rows], dtype=float)
    mean_overhead = float(np.mean([r["overhead_s"] for r in rows]))
    hit_rate = hits / n if n else 0.0
    no_cache = cfg["miss"]["latency_seconds"]

    metrics = {
        "queries": n,
        "unique_qids": unique_qids,
        "hits": hits,
        "hit_rate": hit_rate,
        "max_possible_hit_rate": (n - unique_qids) / n if n else 0.0,
        "wrong_hits": wrong,
        "wrong_hits_per_hit": wrong / hits if hits else 0.0,
        "blocked_by_recheck": sum(r["blocked"] for r in rows),
        "missed_opportunities": sum(r["reachable"] and not r["hit"] for r in rows),
        "miss_reasons": dict(Counter(r["miss_reason"] for r in miss_rows)),
        "write_outcomes": dict(Counter(r["write_status"] for r in miss_rows)),
        "latency_p50_s": float(np.percentile(all_latency, 50)),
        "latency_p95_s": float(np.percentile(all_latency, 95)),
        "latency_mean_s": float(all_latency.mean()),
        "no_cache_mean_s": no_cache,
        "saved_per_query_s": no_cache - float(all_latency.mean()),
        "saved_by_miss_cost_s": {
            str(cost): hit_rate * cost - mean_overhead for cost in MISS_COST_SCENARIOS
        },
        "latency_breakdown": {
            "hit_total": stats([r["latency_s"] for r in hit_rows]),
            "miss_total": stats([r["latency_s"] for r in miss_rows]),
            "miss_overhead": stats([r["overhead_s"] for r in miss_rows]),
            "embed": stats([r["embed_s"] for r in rows if r["embed_s"] > 0]),
            "lookup": stats([r["lookup_s"] for r in rows]),
            "recheck": stats([r["recheck_s"] for r in rows if r["recheck_s"] > 0]),
            "write": stats([r["write_s"] for r in rows if r["write_status"] in ("STORED", "REJECTED")]),
        },
    }

    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(command_output(["git", "status", "--porcelain"])),
        "mode": mode,
        "seed": seed,
        "queries_sha256": sha256_file(queries_file),
        "miss_answers_sha256": sha256_file(paths["miss_answers"]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device": str(embedder.model.device) if embedder else None,
    }

    result_dir = Path(paths["results"])
    result_dir.mkdir(parents=True, exist_ok=True)
    out = result_dir / f"{datetime.now():%Y-%m-%d_%H%M%S}_{name}.json"
    out.write_text(json.dumps({
        "name": name,
        "queries_file": str(queries_file),
        "config": cfg,
        "meta": meta,
        "metrics": metrics,
        "rows": rows,
    }, indent=2), encoding="utf-8")
    return metrics, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--queries", default="data/processed/bench.jsonl")
    parser.add_argument("--mode", choices=["none", "exact", "cosine"], default="cosine")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()

    cfg = load_config()
    if args.threshold is not None:
        cfg["prefilter"]["cosine_threshold"] = args.threshold

    embedder = None
    if args.mode == "cosine":
        embedder = Embedder(cfg["embedding"]["model_path"])
        embedder.encode(["warm up"])

    metrics, out = run_stream(args.name, args.queries, cfg, args.mode, embedder)
    print(json.dumps(metrics, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()