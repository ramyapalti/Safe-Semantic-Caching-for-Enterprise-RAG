"""Handle one query end to end, the way the real service would, and count its latency."""
import time
from dataclasses import dataclass
from typing import Optional

from .contract import Dependency, WriteRequest


@dataclass
class Served:
    answer: str
    hit: bool
    latency_s: float               # cache check time (+ miss cost if it missed)
    miss_reason: Optional[str]
    blocked: bool = False          # cache offered an answer, final re-check refused it


def recheck(candidate, user_id, auth, ver):
    """Final check with the trusted systems before serving. Returns a miss reason, or None if OK."""
    for d in candidate.dependencies:
        if not auth.can_read(user_id, d.doc_id):
            return "access_changed"
        if not ver.is_current(d.doc_id, d.version):
            return "stale_source"
    return None


def serve(cache, auth, ver, table, req, qid, cfg):
    t0 = time.perf_counter()
    result = cache.lookup(req)
    reason, blocked = result.miss_reason, False
    if result.status == "CANDIDATE":
        reason = recheck(result.candidate, req.scope.user_id, auth, ver)
        if reason is None:
            return Served(result.candidate.answer, True, time.perf_counter() - t0, None)
        blocked = True
    check_time = time.perf_counter() - t0

    # Miss: take the prepared answer instead of running the pipeline, then save it.
    row = table.answer_for_qid(qid)
    deps = [Dependency(d, ver.current_version(d)) for d in row["doc_ids"]]
    cache.write(WriteRequest(
        question=req.question, answer=row["answer"], embedding=req.embedding, dependencies=deps,
        tenant_id=req.scope.tenant_id,
        access_scopes=sorted(auth.access_scopes(req.scope.user_id)),   # trusted scopes, not the request's
        time_class="static",                                           # placeholder until Step 6
    ))
    if cfg["miss"]["real_sleep"]:
        time.sleep(table.miss_latency_seconds())
    return Served(row["answer"], False, check_time + table.miss_latency_seconds(), reason, blocked)