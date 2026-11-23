"""SafeCache. Step 2: lookup always misses. Gates are added one at a time in Steps 3-7."""
import os

import numpy as np

from .contract import Ack, Candidate, LookupResult, TIME_CLASSES, WriteResult
from .device import resolve_device
from .store import Store

ALL = "all"   # Step 3: one shared partition. Step 4 replaces this with scope partitions.

class SafeCache:
    def __init__(self, cfg, auth, ver, store=None):
        self.cfg, self.auth, self.ver = cfg, auth, ver
        s = cfg.get("store", {})
        self.store = store or Store(
            cfg["embedding"]["dims"],
            s.get("db_path", ":memory:"),
            backend=s.get("backend", "faiss_cpu"),
            device=resolve_device(cfg.get("runtime", {}).get("device", "auto")),
            dtype=s.get("dtype", "fp32"),
        )
    # ---------- lookup ----------
    def lookup(self, req):
        try:
            return self._lookup(req)
        except Exception:
            if os.environ.get("SAFECACHE_RAISE"):
                raise                          # debugging only: show the real error
            return LookupResult(status="MISS", miss_reason="error")   # fail closed: errors never hit

    # _lookup unchanged

    def _lookup(self, req):
        p = self.cfg["prefilter"]
        results = self.store.search(ALL, req.embedding, p["top_k"])
        best_score = results[0][1] if results else None
        for entry_id, score in results:
            if score < p["cosine_threshold"]:
                break
            e = self.store.get(entry_id)
            if e["status"] != "live":
                continue
            return LookupResult(
                "CANDIDATE",
                Candidate(e["answer"], e["dependencies"], e["valid_until"], score, e["question"]),
                best_score=best_score,
            )
        return LookupResult("MISS", miss_reason="no_match", best_score=best_score)

    # ---------- write ----------
    def write(self, req):
        try:
            return self._write(req)
        except Exception:
            if os.environ.get("SAFECACHE_RAISE"):
                raise
            return WriteResult(status="REJECTED", reject_reason="error")

    # _write and invalidate unchanged

    def _write(self, req):
        emb = np.asarray(req.embedding, dtype=np.float32)
        well_formed = (
            emb.shape == (self.cfg["embedding"]["dims"],)
            and abs(np.linalg.norm(emb) - 1.0) < 1e-3
            and req.time_class in TIME_CLASSES
            and len(req.dependencies) > 0
        )
        if not well_formed:
            return WriteResult("REJECTED", "invalid_entry")
        if not all(self.ver.is_current(d.doc_id, d.version) for d in req.dependencies):
            return WriteResult("REJECTED", "stale_source")
        if not all(self.auth.scopes_can_read(req.tenant_id, req.access_scopes, d.doc_id)
                   for d in req.dependencies):
            return WriteResult("REJECTED", "access_changed")
        self.store.add(ALL, req)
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