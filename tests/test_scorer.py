import json

import numpy as np
import pytest

from safecache.cache import SafeCache
from safecache.contract import Dependency, LookupRequest, Scope, WriteRequest
from safecache.providers import AuthProvider, VersionProvider
from safecache.scorer import FEATURES, LearnedScorer, centred_cosine, conflict, slot_set, sparse_features

APRIL = "What was the Gulf urea price for April 2010?"
APRIL_PARA = "Gulf urea settled at what level for April 2010?"
MARCH = "What was the Gulf urea price for March 2010?"
NO_MONTH = "What was the Gulf urea price in 2010?"
SPARSE = {11: 0.27, 12: 0.26, 13: 0.21, 14: 0.19}

ACL = [
    {"type": "user", "user_id": "u_a", "tenant_id": "A", "role": "analyst", "access_scopes": ["market", "pricing"]},
    {"type": "doc", "doc_id": "d1", "tenant_id": "A", "allowed_scopes": ["pricing"], "version": 1},
]


def unit_vector(seed=0):
    v = np.random.default_rng(seed).standard_normal(1024).astype(np.float32)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- slot rules
def test_month_conflict_only_when_both_name_a_month():
    vocab = {"what", "was"}
    a, m, none = slot_set(APRIL, vocab), slot_set(MARCH, vocab), slot_set(NO_MONTH, vocab)
    assert conflict(a, m, ("month", "period")) == 1.0
    assert conflict(a, none, ("month", "period")) == 0.0        # a missing detail is not a conflict
    assert conflict(a, a, ("month", "period")) == 0.0


def test_quarter_spellings_match():
    q2 = slot_set("Q2 2010 sulphuric acid contracts", set())
    second = slot_set("second quarter 2010 sulphuric acid contracts", set())
    q1 = slot_set("Q1 2010 sulphuric acid contracts", set())
    assert conflict(q2, second, ("period",)) == 0.0
    assert conflict(q2, q1, ("period",)) == 1.0


def test_sentence_initial_word_is_a_name_only_if_never_seen_lower_case():
    ents = slot_set("Mosaic paid what for Bayovar?", {"what", "paid"})["ent"]
    assert "mosaic" in ents and "bayovar" in ents
    assert "what" not in slot_set("What did Yara pay?", {"what"})["ent"]


# ---------------------------------------------------------------- features
def test_sparse_features():
    raw, wj, um = sparse_features({1: 0.5, 2: 0.2}, {1: 0.4, 3: 0.3})
    assert raw == pytest.approx(0.2)
    assert wj == pytest.approx(0.4 / (0.5 + 0.2 + 0.3))
    assert um == pytest.approx(0.3)


def test_centred_cosine_matches_explicit_centring():
    q, c = unit_vector(1), unit_vector(2)
    m = (0.1 * unit_vector(3)).astype(np.float32)
    qc, cc = q - m, c - m
    explicit = float(qc @ cc / np.linalg.norm(qc) / np.linalg.norm(cc))
    assert centred_cosine(float(q @ c), float(q @ m), float(c @ m), float(m @ m)) == pytest.approx(explicit, abs=1e-5)


# ---------------------------------------------------------------- model file
def toy_model(thresholds=None):
    """Probability rises with cosine and drops hard on a month conflict. Centre at zero, so centred = cosine."""
    coef = {f: 0.0 for f in FEATURES}
    coef.update(dense=10.0, conflict_time=-20.0)
    return {
        "features": FEATURES, "scaler_mean": [0.0] * len(FEATURES), "scaler_scale": [1.0] * len(FEATURES),
        "coef": [coef[f] for f in FEATURES], "intercept": -8.0,
        "centre": [0.0] * 1024, "vocab": ["what", "was", "settled"],
        "thresholds": thresholds if thresholds is not None else {"0.05": 0.5}, "meta": {},
    }


def test_model_round_trip(tmp_path):
    path = tmp_path / "m.json"
    LearnedScorer(toy_model()).save(path)
    sc = LearnedScorer.load(path)
    assert sc.threshold_for(0.05) == 0.5 and sc.threshold_for(0.10) is None
    row = [1.0] + [0.0] * (len(FEATURES) - 1)
    assert sc.predict([row])[0] == pytest.approx(1 / (1 + np.exp(-2.0)))


def test_model_with_other_features_is_refused():
    bad = toy_model()
    bad["features"] = FEATURES[:-1]
    with pytest.raises(ValueError):
        LearnedScorer(bad)


# ---------------------------------------------------------------- SafeCache, learned mode
@pytest.fixture
def learned_cache(tmp_path):
    (tmp_path / "acl.jsonl").write_text("\n".join(json.dumps(r) for r in ACL), encoding="utf-8")
    (tmp_path / "m.json").write_text(json.dumps(toy_model()), encoding="utf-8")
    cfg = {"embedding": {"dims": 1024}, "prefilter": {"cosine_threshold": 0.85, "top_k": 5},
           "match": {"scorer": "learned", "model": str(tmp_path / "m.json"), "cap": 0.05}}
    auth, ver = AuthProvider(tmp_path / "acl.jsonl"), VersionProvider(tmp_path / "acl.jsonl")
    return SafeCache(cfg, auth, ver), cfg, auth, ver


def lookup_req(question, sparse=SPARSE, emb=None):
    return LookupRequest(question=question, embedding=unit_vector() if emb is None else emb,
                         scope=Scope("A", "u_a", "analyst", ["market", "pricing"]),
                         request_time="2010-04-01T09:00:00", sparse=sparse)


def entry(question=APRIL, sparse=SPARSE):
    return WriteRequest(question=question, answer="$X/t", embedding=unit_vector(),
                        dependencies=[Dependency("d1", 1)], tenant_id="A",
                        access_scopes=["market", "pricing"], time_class="static", sparse=sparse)


def test_learned_hit_for_paraphrase(learned_cache):
    cache = learned_cache[0]
    assert cache.write(entry()).status == "STORED"
    r = cache.lookup(lookup_req(APRIL_PARA))
    assert r.status == "CANDIDATE" and r.candidate.answer == "$X/t"
    assert r.candidate.cosine == pytest.approx(1.0, abs=1e-5)
    assert r.candidate.score == pytest.approx(1 / (1 + np.exp(-2.0)), abs=1e-4)


def test_learned_rejects_month_lookalike_even_at_cosine_one(learned_cache):
    cache = learned_cache[0]
    cache.write(entry())
    r = cache.lookup(lookup_req(MARCH))                  # same vector, so plain cosine would serve it
    assert (r.status, r.miss_reason) == ("MISS", "scorer_reject")


def test_learned_fails_closed_without_sparse(learned_cache):
    cache = learned_cache[0]
    cache.write(entry())
    r = cache.lookup(lookup_req(APRIL_PARA, sparse=None))
    assert (r.status, r.miss_reason) == ("MISS", "error")
    w = cache.write(entry(sparse=None))
    assert (w.status, w.reject_reason) == ("REJECTED", "invalid_entry")


def test_learned_refuses_to_start_without_certified_threshold(learned_cache, tmp_path):
    _, cfg, auth, ver = learned_cache
    (tmp_path / "none.json").write_text(json.dumps(toy_model({"0.05": None})), encoding="utf-8")
    cfg = {**cfg, "match": {**cfg["match"], "model": str(tmp_path / "none.json")}}
    with pytest.raises(ValueError):
        SafeCache(cfg, auth, ver)


def test_cosine_mode_unchanged_by_default(tmp_path):
    (tmp_path / "acl.jsonl").write_text("\n".join(json.dumps(r) for r in ACL), encoding="utf-8")
    cfg = {"embedding": {"dims": 1024}, "prefilter": {"cosine_threshold": 0.85, "top_k": 5}}
    cache = SafeCache(cfg, AuthProvider(tmp_path / "acl.jsonl"), VersionProvider(tmp_path / "acl.jsonl"))
    cache.write(entry(sparse=None))                      # cosine mode does not need sparse weights
    r = cache.lookup(lookup_req(MARCH, sparse=None))
    assert r.status == "CANDIDATE"                       # the original behaviour: serves the look-alike
