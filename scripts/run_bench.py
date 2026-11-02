"""Replay a query stream through the cache and save the results.
Usage: python -m scripts.run_bench --name plain_cosine [--threshold 0.85]"""
import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from safecache.adapter import serve
from safecache.cache import SafeCache
from safecache.config import load_config
from safecache.contract import LookupRequest, Scope
from safecache.embed import Embedder
from safecache.providers import AuthProvider, MissAnswerTable, VersionProvider, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--queries", default="data/processed/bench.jsonl")
    ap.add_argument("--threshold", type=float, help="override prefilter.cosine_threshold")
    args = ap.parse_args()

    cfg = load_config()
    if args.threshold is not None:
        cfg["prefilter"]["cosine_threshold"] = args.threshold
    paths = cfg["paths"]
    auth, ver = AuthProvider(paths["acl"]), VersionProvider(paths["acl"])
    table = MissAnswerTable(paths["miss_answers"], cfg["miss"]["latency_seconds"])
    cache = SafeCache(cfg, auth, ver)
    embedder = Embedder(cfg["embedding"]["model_path"])
    embedder.encode(["warm up"])                 # first call is slow; don't count it

    rows = []
    for q in read_jsonl(args.queries):
        t0 = time.perf_counter()
        emb = embedder.encode([q["question"]])[0]
        embed_s = time.perf_counter() - t0
        u = auth.user(q["user_id"])
        req = LookupRequest(question=q["question"], embedding=emb,
                            scope=Scope(u["tenant_id"], q["user_id"], u["role"], list(u["access_scopes"])),
                            request_time=q["time"])
        s = serve(cache, auth, ver, table, req, q["qid"], cfg)
        expected = table.answer_for_qid(q["qid"])["answer"]
        rows.append({**q, "hit": s.hit, "wrong_hit": s.hit and s.answer != expected,
                     "blocked": s.blocked, "miss_reason": s.miss_reason,
                     "latency_s": embed_s + s.latency_s})

    lat = np.array([r["latency_s"] for r in rows])
    n = len(rows)
    hits = sum(r["hit"] for r in rows)
    wrong = sum(r["wrong_hit"] for r in rows)
    no_cache = cfg["miss"]["latency_seconds"]
    metrics = {
        "queries": n,
        "hits": hits,
        "hit_rate": hits / n,
        "wrong_hits": wrong,
        "wrong_hits_per_hit": wrong / hits if hits else 0.0,
        "blocked_by_recheck": sum(r["blocked"] for r in rows),
        "miss_reasons": dict(Counter(r["miss_reason"] for r in rows if not r["hit"])),
        "latency_p50_s": float(np.percentile(lat, 50)),
        "latency_p95_s": float(np.percentile(lat, 95)),
        "latency_mean_s": float(lat.mean()),
        "no_cache_mean_s": no_cache,
        "saved_per_query_s": no_cache - float(lat.mean()),
    }

    out = Path(paths["results"]) / f"{datetime.now():%Y-%m-%d_%H%M}_{args.name}.json"
    out.write_text(json.dumps({"name": args.name, "queries_file": args.queries, "config": cfg,
                               "metrics": metrics, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()