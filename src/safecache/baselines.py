"""Comparison caches: no cache and exact text match."""
from .contract import Candidate, LookupResult, WriteResult
from .providers import normalize


class NoCache:
    def lookup(self, req):
        return LookupResult("MISS", miss_reason="bypass")

    def write(self, req):
        return WriteResult("SKIPPED")


class ExactCache:
    def __init__(self, auth, ver):
        self.auth, self.ver = auth, ver
        self.entries = {}

    def lookup(self, req):
        entry = self.entries.get(normalize(req.question))
        if entry is None:
            return LookupResult("MISS", miss_reason="no_match")
        candidate = Candidate(entry.answer, entry.dependencies, None, 1.0, entry.question)
        return LookupResult("CANDIDATE", candidate, best_score=1.0)

    def write(self, req):
        if not all(self.ver.is_current(d.doc_id, d.version) for d in req.dependencies):
            return WriteResult("REJECTED", "stale_source")
        if not all(self.auth.scopes_can_read(req.tenant_id, req.access_scopes, d.doc_id)
                   for d in req.dependencies):
            return WriteResult("REJECTED", "access_changed")
        self.entries[normalize(req.question)] = req
        return WriteResult("STORED")