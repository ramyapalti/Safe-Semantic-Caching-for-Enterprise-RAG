"""Handle one query end to end and record timing for each stage."""
import time
from dataclasses import dataclass
from typing import Optional

from .contract import Dependency, WriteRequest


@dataclass
class Served:
    answer: str
    hit: bool
    latency_s: float
    miss_reason: Optional[str]
    blocked: bool = False
    lookup_s: float = 0.0
    recheck_s: float = 0.0
    write_s: float = 0.0
    simulated_miss_s: float = 0.0
    write_status: Optional[str] = None
    write_reject_reason: Optional[str] = None
    candidate_score: Optional[float] = None
    best_score: Optional[float] = None
    matched_question: Optional[str] = None


def recheck(candidate, user_id, auth, ver):
    """Return a miss reason, or None if the candidate can be served."""
    for d in candidate.dependencies:
        if not auth.can_read(user_id, d.doc_id):
            return "access_changed"
        if not ver.is_current(d.doc_id, d.version):
            return "stale_source"
    return None


def serve(cache, auth, ver, table, req, qid, cfg):
    t0 = time.perf_counter()
    result = cache.lookup(req)
    lookup_s = time.perf_counter() - t0

    reason, blocked = result.miss_reason, False
    recheck_s = 0.0
    candidate_score = None
    matched_question = None

    if result.status == "CANDIDATE":
        candidate_score = result.candidate.score
        matched_question = result.candidate.question
        t1 = time.perf_counter()
        reason = recheck(result.candidate, req.scope.user_id, auth, ver)
        recheck_s = time.perf_counter() - t1
        if reason is None:
            return Served(
                answer=result.candidate.answer,
                hit=True,
                latency_s=lookup_s + recheck_s,
                miss_reason=None,
                lookup_s=lookup_s,
                recheck_s=recheck_s,
                candidate_score=candidate_score,
                best_score=result.best_score,
                matched_question=matched_question,
            )
        blocked = True

    row = table.answer_for_qid(qid)
    deps = [Dependency(d, ver.current_version(d)) for d in row["doc_ids"]]
    t2 = time.perf_counter()
    write_result = cache.write(WriteRequest(
        question=req.question,
        answer=row["answer"],
        embedding=req.embedding,
        dependencies=deps,
        tenant_id=req.scope.tenant_id,
        access_scopes=sorted(auth.access_scopes(req.scope.user_id)),
        time_class="static",
        sparse=req.sparse,
    ))
    write_s = time.perf_counter() - t2

    simulated_miss_s = table.miss_latency_seconds()
    if cfg["miss"]["real_sleep"]:
        time.sleep(simulated_miss_s)

    return Served(
        answer=row["answer"],
        hit=False,
        latency_s=lookup_s + recheck_s + simulated_miss_s,
        miss_reason=reason,
        blocked=blocked,
        lookup_s=lookup_s,
        recheck_s=recheck_s,
        write_s=write_s,
        simulated_miss_s=simulated_miss_s,
        write_status=write_result.status,
        write_reject_reason=write_result.reject_reason,
        candidate_score=candidate_score,
        best_score=result.best_score,
        matched_question=matched_question,
    )