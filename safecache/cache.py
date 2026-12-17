"""SafeCache. Step 2: lookup always misses. Gates are added one at a time in Steps 3-7."""
import os

import numpy as np

from .contract import Ack, Candidate, LookupResult, TIME_CLASSES, WriteResult
from .device import resolve_device
from .scorer import LearnedScorer
from .store import Store

ALL = "all"   # Step 3: one shared partition. Step 4 replaces this with scope partitions.
SCORERS = ("cosine", "learned")

class SafeCache:
    def __init__(self, cfg, auth, ver, store=None, verifier=None):
        self.cfg, self.auth, self.ver = cfg, auth, ver
        self.verifier = verifier   # optional second check on each cosine candidate (safecache/verify.py); None = cosine only
        s = cfg.get("store", {})
        self.store = store or Store(
            cfg["embedding"]["dims"],
            s.get("db_path", ":memory:"),
            backend=s.get("backend", "faiss_cpu"),
            device=resolve_device(cfg.get("runtime", {}).get("device", "auto")),
            dtype=s.get("dtype", "fp32"),
        )
        # Match decision (config: match). "cosine" is the original single threshold.
        # "learned" scores the top_k candidates with a trained LearnedScorer.
        m = cfg.get("match") or {}
        self.scorer_name = m.get("scorer", "cosine")
        if self.scorer_name not in SCORERS:
            raise ValueError(f"match.scorer must be one of {SCORERS}, got {self.scorer_name!r}")
        self.scorer = self.match_threshold = self.margin = None
        if self.scorer_name == "learned":
            self.scorer = LearnedScorer.load(m["model"])
            t = m.get("threshold")
            self.match_threshold = float(t) if t is not None else self.scorer.threshold_for(m.get("cap", 0.05))
            if self.match_threshold is None:   # Learn then Test could not certify this cap: refuse to start
                raise ValueError(f"scorer {m['model']} has no certified threshold for cap {m.get('cap')}; "
                                 f"available: {self.scorer.thresholds}")
            self.margin = m.get("margin")
    # ---------- lookup ----------
    def lookup(self, req):
        try:
            return self._lookup(req)
        except Exception:
            if os.environ.get("SAFECACHE_RAISE"):
                raise                          # debugging only: show the real error
            return LookupResult(status="MISS", miss_reason="error")   # fail closed: errors never hit

    def _lookup(self, req):
        if self.scorer is not None:
            return self._lookup_learned(req)
        p = self.cfg["prefilter"]
        results = self.store.search(ALL, req.embedding, p["top_k"])
        best_score = results[0][1] if results else None
        rejected = 0
        for entry_id, score in results:
            if score < p["cosine_threshold"]:
                break
            e = self.store.get(entry_id)
            if e["status"] != "live":
                continue
            if self.verifier is not None and not self.verifier.accept(req.question, e["question"], e["answer"])[0]:
                rejected += 1
                continue                               # try the next-best candidate
            return LookupResult(
                "CANDIDATE",
                Candidate(e["answer"], e["dependencies"], e["valid_until"], score, e["question"]),
                best_score=best_score,
            )
        return LookupResult("MISS", miss_reason="judge_reject" if rejected else "no_match", best_score=best_score)

    def _lookup_learned(self, req):
        """Score every live top_k candidate; serve the most likely one if it clears the threshold."""
        if not req.sparse:
            raise ValueError("learned scorer needs req.sparse (BGE-M3 token weights)")   # -> MISS 'error'
        sc = self.scorer
        results = self.store.search(ALL, req.embedding, self.cfg["prefilter"]["top_k"])
        best_score = results[0][1] if results else None
        q = sc.side(req.question, req.embedding, req.sparse)
        cands = []
        for entry_id, cos in results:
            e = self.store.get(entry_id)
            if e["status"] == "live" and e["sparse"] and e["centre_dot"] is not None:
                cands.append((e, cos))
        if not cands:
            return LookupResult("MISS", miss_reason="no_match", best_score=best_score)
        rows = [sc.feature_row(cos, q, sc.side(e["question"], e["centre_dot"], e["sparse"])) for e, cos in cands]
        probs = sc.predict(rows)
        b = int(np.argmax(probs))
        if probs[b] < self.match_threshold:
            return LookupResult("MISS", miss_reason="scorer_reject", best_score=best_score)
        if self.margin is not None:
            rivals = [p for (e, _), p in zip(cands, probs) if e["answer"] != cands[b][0]["answer"]]
            if rivals and probs[b] - max(rivals) < self.margin:
                return LookupResult("MISS", miss_reason="scorer_reject", best_score=best_score)
        e, cos = cands[b]
        return LookupResult(
            "CANDIDATE",
            Candidate(e["answer"], e["dependencies"], e["valid_until"], float(probs[b]), e["question"], cosine=cos),
            best_score=best_score,
        )

    # ---------- write ----------
    def write(self, req):
        try:
            return self._write(req)
        except Exception:
            if os.environ.get("SAFECACHE_RAISE"):
                raise
            return WriteResult(status="REJECTED", reject_reason="error")

    def _write(self, req):
        emb = np.asarray(req.embedding, dtype=np.float32)
        well_formed = (
            emb.shape == (self.cfg["embedding"]["dims"],)
            and abs(np.linalg.norm(emb) - 1.0) < 1e-3
            and req.time_class in TIME_CLASSES
            and len(req.dependencies) > 0
            and (self.scorer is None or bool(req.sparse))   # the learned scorer cannot score an entry without it
        )
        if not well_formed:
            return WriteResult("REJECTED", "invalid_entry")
        if not all(self.ver.is_current(d.doc_id, d.version) for d in req.dependencies):
            return WriteResult("REJECTED", "stale_source")
        if not all(self.auth.scopes_can_read(req.tenant_id, req.access_scopes, d.doc_id)
                   for d in req.dependencies):
            return WriteResult("REJECTED", "access_changed")
        centre_dot = self.scorer.centre_dot(emb) if self.scorer is not None else None
        self.store.add(ALL, req, centre_dot=centre_dot)
        return WriteResult("STORED")

    # ---------- invalidate ----------
    def invalidate(self, event):
        return Ack(applied=False, effective_revision=event.revision, affected_count=0)   # Step 5

# """SafeCache. Step 2: lookup always misses. Gates are added one at a time in Steps 3-7."""
# import numpy as np

# from .contract import Ack, Candidate, LookupResult, TIME_CLASSES, WriteResult
# from .store import Store

# ALL = "all"   # Step 3: one shared partition. Step 4 replaces this with scope partitions.

# class SafeCache:
#     def __init__(self, cfg, auth, ver, store=None):
#        self.cfg, self.auth, self.ver = cfg, auth, ver
#        self.store = store or Store(cfg["embedding"]["dims"],
#                                    cfg.get("store", {}).get("db_path", ":memory:"))
#     # ---------- lookup ----------
#     def lookup(self, req):
#         try:
#             return self._lookup(req)
#         except Exception:
#             return LookupResult(status="MISS", miss_reason="error")   # fail closed: errors never hit

#     def _lookup(self, req):
#         p = self.cfg["prefilter"]
#         results = self.store.search(ALL, req.embedding, p["top_k"])
#         best_score = results[0][1] if results else None
#         for entry_id, score in results:
#             if score < p["cosine_threshold"]:
#                 break
#             e = self.store.get(entry_id)
#             if e["status"] != "live":
#                 continue
#             return LookupResult(
#                 "CANDIDATE",
#                 Candidate(e["answer"], e["dependencies"], e["valid_until"], score, e["question"]),
#                 best_score=best_score,
#             )
#         return LookupResult("MISS", miss_reason="no_match", best_score=best_score)

#     # ---------- write ----------
#     def write(self, req):
#         try:
#             return self._write(req)
#         except Exception:
#             return WriteResult(status="REJECTED", reject_reason="error")

#     def _write(self, req):
#         emb = np.asarray(req.embedding, dtype=np.float32)
#         well_formed = (
#             emb.shape == (self.cfg["embedding"]["dims"],)
#             and abs(np.linalg.norm(emb) - 1.0) < 1e-3
#             and req.time_class in TIME_CLASSES
#             and len(req.dependencies) > 0
#         )
#         if not well_formed:
#             return WriteResult("REJECTED", "invalid_entry")
#         if not all(self.ver.is_current(d.doc_id, d.version) for d in req.dependencies):
#             return WriteResult("REJECTED", "stale_source")
#         if not all(self.auth.scopes_can_read(req.tenant_id, req.access_scopes, d.doc_id)
#                    for d in req.dependencies):
#             return WriteResult("REJECTED", "access_changed")
#         self.store.add(ALL, req)
#         return WriteResult("STORED")

#     # ---------- invalidate ----------
#     def invalidate(self, event):
#         return Ack(applied=False, effective_revision=event.revision, affected_count=0)   # Step 5