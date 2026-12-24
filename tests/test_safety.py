import json

import numpy as np
import pytest

from safecache.adapter import serve
from safecache.cache import SafeCache
from safecache.contract import Dependency, LookupRequest, Scope, WriteRequest
from safecache.providers import AuthProvider, MissAnswerTable, VersionProvider
from safecache.verify import make_verifier

CFG = {"embedding": {"dims": 1024},
       "prefilter": {"cosine_threshold": 0.85, "top_k": 5},
       "miss": {"latency_seconds": 3.0, "real_sleep": False}}
QUESTION = "What was the DAP price on April 1?"

ACL = [
    {"type": "user", "user_id": "u_a", "tenant_id": "A", "role": "analyst", "access_scopes": ["market", "pricing"]},
    {"type": "user", "user_id": "u_a_junior", "tenant_id": "A", "role": "junior", "access_scopes": ["market"]},
    {"type": "user", "user_id": "u_b", "tenant_id": "B", "role": "analyst", "access_scopes": ["market", "pricing"]},
    {"type": "doc", "doc_id": "d1", "tenant_id": "A", "allowed_scopes": ["pricing"], "version": 1},
    {"type": "doc", "doc_id": "d2", "tenant_id": "A", "allowed_scopes": ["market"], "version": 1},
]
ANSWERS = [{"qid": "q1", "question": QUESTION, "answer": "$X/t", "doc_ids": ["d1"]}]


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


@pytest.fixture
def env(tmp_path):
    write_jsonl(tmp_path / "acl.jsonl", ACL)
    write_jsonl(tmp_path / "answers.jsonl", ANSWERS)
    auth = AuthProvider(tmp_path / "acl.jsonl")
    ver = VersionProvider(tmp_path / "acl.jsonl")
    table = MissAnswerTable(tmp_path / "answers.jsonl", CFG["miss"]["latency_seconds"])
    return SafeCache(CFG, auth, ver), auth, ver, table


def unit_vector(seed=0):
    v = np.random.default_rng(seed).standard_normal(1024).astype(np.float32)
    return v / np.linalg.norm(v)


def request(auth, user_id):
    u = auth.user(user_id)
    return LookupRequest(question=QUESTION, embedding=unit_vector(),
                         scope=Scope(u["tenant_id"], user_id, u["role"], list(u["access_scopes"])),
                         request_time="2010-04-01T09:00:00")


def entry(**changes):
    fields = dict(question=QUESTION, answer="$X/t", embedding=unit_vector(),
                  dependencies=[Dependency("d1", 1)], tenant_id="A",
                  access_scopes=["market", "pricing"], time_class="static")
    fields.update(changes)
    return WriteRequest(**fields)


def test_fail_closed(env, monkeypatch):
    """If anything inside lookup crashes, the answer is MISS, never a hit."""
    cache, auth, _, _ = env
    def crash(req):
        raise RuntimeError("judge crashed")
    monkeypatch.setattr(cache, "_lookup", crash)
    r = cache.lookup(request(auth, "u_a"))
    assert (r.status, r.miss_reason) == ("MISS", "error")


def test_miss_path_positive_control(env):
    """On a miss, the user still gets the right answer and the miss cost is counted."""
    cache, auth, ver, table = env
    s = serve(cache, auth, ver, table, request(auth, "u_a"), qid="q1", cfg=CFG)
    assert not s.hit and s.answer == "$X/t" and s.latency_s >= 3.0


def test_write_accepts_valid_entry(env):
    assert env[0].write(entry()).status == "STORED"


def test_write_rejects_outdated_document(env):
    cache, _, ver, _ = env
    ver.update("d1", 2)                       # a newer version of d1 exists
    r = cache.write(entry())                  # entry was built from version 1
    assert (r.status, r.reject_reason) == ("REJECTED", "stale_source")


def test_write_rejects_wrong_scope(env):
    r = env[0].write(entry(access_scopes=["market"]))   # d1 needs 'pricing'
    assert (r.status, r.reject_reason) == ("REJECTED", "access_changed")


def test_write_rejects_malformed_entry(env):
    r = env[0].write(entry(embedding=np.ones(10, dtype=np.float32)))
    assert (r.status, r.reject_reason) == ("REJECTED", "invalid_entry")


def test_fake_permissions(env):
    _, auth, _, _ = env
    assert auth.can_read("u_a", "d1")
    assert not auth.can_read("u_a_junior", "d1")   # junior lacks 'pricing'
    assert not auth.can_read("u_b", "d1")          # other tenant

def test_hit_after_write(env):
    """Same question saved, then asked again -> the cache offers the saved answer."""
    cache, auth, _, _ = env
    cache.write(entry())
    r = cache.lookup(request(auth, "u_a"))
    assert r.status == "CANDIDATE" and r.candidate.answer == "$X/t"


def test_dissimilar_question_misses(env):
    cache, auth, _, _ = env
    cache.write(entry(embedding=unit_vector(seed=1)))   # unrelated vector, cosine ~ 0
    r = cache.lookup(request(auth, "u_a"))
    assert (r.status, r.miss_reason) == ("MISS", "no_match")


def test_recheck_blocks_other_tenant(env):
    """Step 3 has no scope gate, so the cache offers tenant A's answer to tenant B.
    The final re-check must block it. (Step 4 will stop the cache from offering it at all.)"""
    cache, auth, ver, table = env
    cache.write(entry())
    s = serve(cache, auth, ver, table, request(auth, "u_b"), qid="q1", cfg=CFG)
    assert not s.hit and s.blocked and s.miss_reason == "access_changed"

class _Verifier:
    def __init__(self, ok):
        self.ok = ok

    def accept(self, question, cached_question, cached_answer):
        return self.ok, {}


@pytest.mark.parametrize("ok, expected", [(True, ("CANDIDATE", None)), (False, ("MISS", "judge_reject"))])
def test_verifier_gates_candidates(env, ok, expected):
    """The optional verifier (slot rules, judge) runs on each cosine candidate; a rejection ends as a miss."""
    _, auth, ver, _ = env
    cache = SafeCache(CFG, auth, ver, verifier=_Verifier(ok))
    cache.write(entry())
    r = cache.lookup(request(auth, "u_a"))
    assert (r.status, r.miss_reason) == expected


@pytest.mark.parametrize("cached_question, expected", [
    ("What was the price of DAP on April 1?", ("CANDIDATE", None)),        # same date: served
    ("What was the DAP price on April 2?", ("MISS", "judge_reject"))])     # another date: rejected, not an error
def test_slot_rules_work_inside_the_cache(env, cached_question, expected):
    """The real slot rules (not a stand-in) can be plugged into SafeCache."""
    _, auth, ver, _ = env
    cache = SafeCache(CFG, auth, ver, verifier=make_verifier("slots"))
    cache.write(entry(question=cached_question))
    r = cache.lookup(request(auth, "u_a"))
    assert (r.status, r.miss_reason) == expected
