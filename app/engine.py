"""The demo's engine: one query through SafeCache, step by step, on the public mock data.

Every decision is made by the project's own code, called one stage at a time so each can be shown:
  lookup      safecache.store.Store.search            (the cache's vector index, top-k by cosine)
  threshold   prefilter.cosine_threshold              (the original single-threshold rule)
  slots       safecache.verify.SlotChecker            (month / quarter / product / region / basis ... must agree)
  judge       safecache.judge.Judge P(Yes)            (precomputed by app/precompute_judge.py, looked up here)
  recheck     safecache.adapter.recheck               (can THIS user read every source document? is it current?)
"Plain cosine" is the same lookup with only the threshold: what a naive semantic cache would serve.
"""
import copy
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):   # run from anywhere: `streamlit run app/dashboard.py`
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from safecache.adapter import recheck
from safecache.cache import ALL, SafeCache
from safecache.config import load_config
from safecache.contract import Candidate, Dependency, WriteRequest
from safecache.embed import Embedder
from safecache.providers import AuthProvider, VersionProvider, read_jsonl
from safecache.verify import SlotChecker

CONFIG = ROOT / "configs" / "mock_149.yaml"
JUDGE_FILE = ROOT / "app" / "judge_scores.json"
SMALL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # used when models/bge-m3 is not downloaded
WRITER = "u_a_analyst"                                   # who filled the cache (the benchmark's only user)


@dataclass
class Settings:
    cosine_threshold: float = 0.80
    top_k: int = 5
    use_slots: bool = True
    use_judge: bool = True
    judge_threshold: float = 0.5
    use_recheck: bool = True


@dataclass
class Scenario:
    """What to ask, as whom, and what happens to the world first."""
    question: str
    user_id: str = WRITER
    exclude_qids: set = field(default_factory=set)   # families NOT in the cache (look-alike cases)
    bump_docs: list = field(default_factory=list)    # documents republished as version 2 before asking
    revoke: list = field(default_factory=list)       # (user_id, scope) taken away before asking


def pair_key(a, b):
    return f"{a}\t{b}"


class Engine:
    def __init__(self, config=CONFIG, model_path=None, device="cpu"):
        cfg = load_config(config)
        bge = ROOT / cfg["embedding"]["model_path"]
        if model_path is None:
            model_path = str(bge) if bge.exists() else SMALL_MODEL
        self.model_path = model_path
        self.cfg = copy.deepcopy(cfg)
        self.cfg["runtime"] = {"device": device, "dtype": "fp32"}
        self.cfg["store"] = {"backend": "torch", "dtype": "fp32", "db_path": ":memory:"}
        self.cfg["match"] = {"scorer": "cosine"}
        self.embedder = Embedder(model_path, device=device)
        self.cfg["embedding"] = {"model_path": model_path,
                                 "dims": int(self.embedder.encode(["x"]).shape[1])}
        self.miss_s = float(self.cfg["miss"]["latency_seconds"])

        p = {k: ROOT / v for k, v in self.cfg["paths"].items() if isinstance(v, str) and v.endswith(".jsonl")}
        self.acl_path = p["acl"]
        self.rows = read_jsonl(p["miss_answers"])
        self.by_qid = {r["qid"]: r for r in self.rows}
        self.qid_of = {r["question"]: r["qid"] for r in self.rows}
        for r in self.rows:
            for q in r["paraphrases"]:
                self.qid_of[q] = r["qid"]
        probes_path = Path(p["miss_answers"]).with_name("probes.jsonl")
        self.probes = read_jsonl(probes_path) if probes_path.exists() else []
        self.acl = AuthProvider(self.acl_path)
        self.slots = SlotChecker()
        self.judge = {}
        if JUDGE_FILE.exists():
            j = json.loads(JUDGE_FILE.read_text(encoding="utf-8"))
            if j.get("embedder") == Path(model_path).name:
                self.judge, self.judge_model = j["scores"], j["model"]
        self.judge_model = getattr(self, "judge_model", None)

        # fill the cache: every family's canonical question, answered once by the analyst who can read everything
        auth, ver = AuthProvider(self.acl_path), VersionProvider(self.acl_path)
        self.cache = SafeCache(self.cfg, auth, ver)
        self.qid_of_entry = {}
        embs = self.embedder.encode([r["question"] for r in self.rows])
        for r, e in zip(self.rows, embs):
            self.cache.write(WriteRequest(
                question=r["question"], answer=r["answer"], embedding=e,
                dependencies=[Dependency(d, ver.current_version(d)) for d in r["doc_ids"]],
                tenant_id=auth.user(WRITER)["tenant_id"], access_scopes=sorted(auth.access_scopes(WRITER)),
                time_class="static"))
        self.entries = {}
        for entry_id in range(1, len(self.rows) + 1):
            e = self.cache.store.get(entry_id)
            self.entries[entry_id] = e
            self.qid_of_entry[entry_id] = self.qid_of[e["question"]]
        self._emb = {}

    # ---------------------------------------------------------------- uploaded data
    def with_data(self, items, docs, miss_s=None):
        """A separate engine over uploaded data that shares this engine's embedder (no model reload).

        items: [{"question", "answer", "paraphrases": [...], "doc_ids": [...]}]
        docs:  {doc_id: {"scope": "market" | "pricing", "text": "..."}}   (tenant A, version 1)
        Returns (engine, warm-up seconds, list of write results)."""
        import tempfile
        new = copy.copy(self)
        users = list(self.acl.users.values())
        tenant = self.acl.users[WRITER]["tenant_id"]
        acl_rows = [{"type": "user", **{k: v for k, v in u.items() if k != "type"}} for u in users]
        acl_rows += [{"type": "doc", "doc_id": d, "tenant_id": tenant, "allowed_scopes": [m["scope"]], "version": 1}
                     for d, m in docs.items()]
        f = tempfile.NamedTemporaryFile("w", suffix="_acl.jsonl", delete=False, encoding="utf-8")
        f.write("\n".join(json.dumps(r) for r in acl_rows))
        f.close()
        new.acl_path, new.acl, new.docs_text = f.name, AuthProvider(f.name), {d: m.get("text", "") for d, m in docs.items()}
        new.rows = [dict(r, qid=f"u{i:03d}") for i, r in enumerate(items, 1)]
        new.by_qid = {r["qid"]: r for r in new.rows}
        new.qid_of = {}
        for r in new.rows:
            new.qid_of[r["question"]] = r["qid"]
            for q in r["paraphrases"]:
                new.qid_of.setdefault(q, r["qid"])
        new.probes, new.judge, new.judge_model, new._emb = [], {}, None, {}
        if miss_s is not None:
            new.miss_s = float(miss_s)
        t0 = time.perf_counter()
        results = new._fill()
        return new, time.perf_counter() - t0, results

    def _fill(self):
        """Write every row's question and answer into a fresh cache, as WRITER; remember entry -> family."""
        auth, ver = AuthProvider(self.acl_path), VersionProvider(self.acl_path)
        self.cache = SafeCache(self.cfg, auth, ver)
        self.entries, self.qid_of_entry, results = {}, {}, []
        embs = self.embedder.encode([r["question"] for r in self.rows]) if self.rows else []
        for r, e in zip(self.rows, embs):
            res = self.cache.write(WriteRequest(
                question=r["question"], answer=r["answer"], embedding=e,
                dependencies=[Dependency(d, ver.current_version(d)) for d in r["doc_ids"]],
                tenant_id=auth.user(WRITER)["tenant_id"], access_scopes=sorted(auth.access_scopes(WRITER)),
                time_class="static"))
            results.append(res)
            if res.status == "STORED":
                entry_id = len(self.entries) + 1
                self.entries[entry_id] = self.cache.store.get(entry_id)
                self.qid_of_entry[entry_id] = r["qid"]
        return results

    # ---------------------------------------------------------------- helpers
    def embed(self, text):
        if text not in self._emb:   # remember the vector and how long the first encode took
            t0 = time.perf_counter()
            v = self.embedder.encode([text])[0]
            self._emb[text] = (v, (time.perf_counter() - t0) * 1e3)
        return self._emb[text][0]

    def scope_of(self, doc_id):
        return self.acl.docs[doc_id]["allowed_scopes"]

    def users(self):
        return {u: f"{u}  (tenant {r['tenant_id']}, {r['role']}, scopes: {', '.join(r['access_scopes'])})"
                for u, r in self.acl.users.items()}

    def candidates(self, question, k, exclude=()):
        """Top-k cached entries by cosine, skipping families the scenario leaves out of the cache."""
        hits = self.cache.store.search(ALL, self.embed(question), k + len(exclude))
        return [(i, float(s)) for i, s in hits if self.qid_of_entry[i] not in exclude][:k]

    # ---------------------------------------------------------------- one query
    def run(self, sc: Scenario, st: Settings):
        auth, ver = AuthProvider(self.acl_path), VersionProvider(self.acl_path)
        for u, s in sc.revoke:
            auth.revoke(u, s)
        for d in sc.bump_docs:
            ver.update(d, 2)
        true_qid = self.qid_of.get(sc.question)

        self.embed(sc.question)
        embed_ms = self._emb[sc.question][1]
        t0 = time.perf_counter()
        cands = self.candidates(sc.question, st.top_k, sc.exclude_qids)
        lookup_ms = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()

        rows, chosen, safe_reason = [], None, "no_match"
        for rank, (entry_id, cos) in enumerate(cands, 1):
            e = self.entries[entry_id]
            row = {"rank": rank, "cached question": e["question"], "family": self.qid_of_entry[entry_id],
                   "cosine": round(cos, 3), "threshold": "pass" if cos >= st.cosine_threshold else "below",
                   "slots": "", "judge": "", "decision": ""}
            ok_slots, conflicts = self.slots.check(sc.question, e["question"])
            row["slots"] = "agree" if ok_slots else "conflict: " + "; ".join(conflicts)
            p = self.judge.get(pair_key(sc.question, e["question"]))
            row["judge"] = "not scored" if p is None else f"{p:.3f}"
            if chosen is None:
                if cos < st.cosine_threshold:
                    row["decision"] = "stop: below threshold"
                    rows.append(row)
                    break
                if st.use_slots and not ok_slots:
                    row["decision"] = "rejected by slot rules"
                    safe_reason = "slot_conflict"
                elif st.use_judge and p is not None and p < st.judge_threshold:
                    row["decision"] = "rejected by judge"
                    safe_reason = "judge_reject"
                else:
                    row["decision"] = "accepted"
                    chosen = (entry_id, cos)
            rows.append(row)

        check_ms = (time.perf_counter() - t0) * 1e3
        plain = None
        if cands and cands[0][1] >= st.cosine_threshold:
            plain = cands[0][0]

        recheck_reason, blocked_docs = None, []
        if chosen is not None and st.use_recheck:
            e = self.entries[chosen[0]]
            cand = Candidate(e["answer"], e["dependencies"], e["valid_until"], chosen[1], e["question"])
            t0 = time.perf_counter()
            recheck_reason = recheck(cand, sc.user_id, auth, ver)
            check_ms += (time.perf_counter() - t0) * 1e3
            for d in e["dependencies"]:
                if not auth.can_read(sc.user_id, d.doc_id) or not ver.is_current(d.doc_id, d.version):
                    blocked_docs.append(d.doc_id)

        def outcome(entry_id, reason):
            if entry_id is None or reason:
                return {"verdict": "MISS", "reason": reason or "no_match", "answer": None, "family": None,
                        "correct": None, "saved_s": 0.0}
            fam = self.qid_of_entry[entry_id]
            return {"verdict": "HIT", "reason": None, "answer": self.entries[entry_id]["answer"], "family": fam,
                    "correct": fam == true_qid, "saved_s": self.miss_s}

        safe = outcome(chosen[0] if chosen else None, recheck_reason if chosen else safe_reason)
        if chosen is None and cands and cands[0][1] < st.cosine_threshold:
            safe["reason"] = "no_match"
        naive = outcome(plain, None)   # a naive cache checks neither details nor permissions
        if plain is not None:
            e = self.entries[plain]
            naive["unsafe"] = [d.doc_id for d in e["dependencies"]
                               if not auth.can_read(sc.user_id, d.doc_id) or not ver.is_current(d.doc_id, d.version)]
        user = auth.user(sc.user_id)
        cache_ms = embed_ms + lookup_ms + check_ms   # time the cache itself adds to every query
        safe["latency_s"] = cache_ms / 1e3 + (0.0 if safe["verdict"] == "HIT" else self.miss_s)
        naive["latency_s"] = (embed_ms + lookup_ms) / 1e3 + (0.0 if naive["verdict"] == "HIT" else self.miss_s)
        return {"question": sc.question, "true_family": true_qid, "embed_ms": embed_ms, "lookup_ms": lookup_ms,
                "check_ms": check_ms, "cache_ms": cache_ms, "rows": rows,
                "safe": safe, "naive": naive, "recheck": recheck_reason, "blocked_docs": blocked_docs,
                "user": user, "scenario": sc}

    # ---------------------------------------------------------------- edge cases, found in the data by structure
    def cases(self, st: Settings):
        """Each case: dict(title, what, expect, scenario). Picked so the case really shows its point."""
        out = []
        children = [r for r in self.rows if r.get("hard_negative_of")]

        def first(pred, items):
            return next((x for x in items if pred(x)), None)

        def safe_and_naive(sc):
            r = self.run(sc, st)
            return r["safe"], r["naive"]

        # exact repeat and paraphrase
        r = first(lambda r: len(r["paraphrases"]) >= 2, self.rows)
        out.append(dict(title="Exact repeat", what="The same question again: the easy case.",
                        expect="HIT, correct", scenario=Scenario(r["question"])))
        para = first(lambda x: safe_and_naive(Scenario(x[1]))[0].get("correct"),
                     [(r["qid"], p) for r in self.rows for p in r["paraphrases"]])
        if para:
            out.append(dict(title="Paraphrase", what="Same meaning, different words.",
                            expect="HIT, correct", scenario=Scenario(para[1])))

        # look-alikes: the child's own family is left out of the cache, so its parent is the nearest entry
        used = set()

        def lookalike(pattern, title, what, why, reason=None, avoid=None):
            for c in children:
                con = c.get("contrast", "") or ""
                if c["qid"] in used or not re.search(pattern, con) or (avoid and re.search(avoid, con)):
                    continue
                sc = Scenario(c["question"], exclude_qids={c["qid"]})
                safe, naive = safe_and_naive(sc)
                if naive["verdict"] == "HIT" and naive["family"] == c["hard_negative_of"] and safe["verdict"] == "MISS" \
                        and safe["reason"] != "no_match" and (reason is None or safe["reason"] == reason):
                    used.add(c["qid"])
                    out.append(dict(title=title, what=what + f" ({c['contrast']})",
                                    expect=f"MISS ({why}); plain cosine serves the wrong answer", scenario=sc))
                    return

        MONTH = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
        lookalike(rf"\bQ\d vs Q\d|quarter|nine months|half|year|{MONTH}\b.* vs .*{MONTH}|\b20\d\d vs",
                  "Look-alike: period",
                  "Asks about a different period than the cached question.", "slot rules")
        lookalike(r"CFR|FOB", "Look-alike: price basis", "CFR (delivered) vs FOB (at origin) price.", "slot rules")
        PERIODISH = rf"{MONTH}|\bQ\d|quarter|months|half|year|\b20\d\d|early|late"
        lookalike(r"\w vs \w", "Look-alike: place or product",
                  "Same question about another region, product or company.", "slot rules", "slot_conflict",
                  avoid=PERIODISH)
        lookalike(r".", "Look-alike only the judge catches",
                  "The details the slot rules read agree, but the meaning differs.", "judge", "judge_reject")

        # a probe: asks about a period no document covers
        for p in self.probes:
            sc = Scenario(p["question"])
            safe, naive = safe_and_naive(sc)
            if naive["verdict"] == "HIT" and safe["verdict"] == "MISS":
                out.append(dict(title="Unanswerable probe", what="Asks about a period no report covers.",
                                expect="MISS; plain cosine serves an answer for another period", scenario=sc))
                break

        # permissions and freshness: a paraphrase that hits correctly, then the user or the world changes
        hitting, seen = [], set()
        for r in self.rows:
            for p in r["paraphrases"]:
                if r["qid"] not in seen and safe_and_naive(Scenario(p))[0].get("correct"):
                    hitting.append((r, p))
                    seen.add(r["qid"])
                    break
            if len(hitting) >= 30:
                break
        pricing = [x for x in hitting if all(self.scope_of(d) == ["pricing"] for d in x[0]["doc_ids"])]
        other = [x for x in hitting if x not in pricing[:2]]
        if pricing:
            out.append(dict(title="Permission: junior user",
                            what="The junior analyst has no 'pricing' scope; the answer came from a pricing report.",
                            expect="MISS (access_changed); plain cosine leaks the answer",
                            scenario=Scenario(pricing[0][1], user_id="u_a_junior")))
        if len(pricing) > 1:
            out.append(dict(title="Access revoked", what="The analyst lost the 'pricing' scope after the answer was cached.",
                            expect="MISS (access_changed); plain cosine still serves it",
                            scenario=Scenario(pricing[1][1], revoke=[(WRITER, "pricing")])))
        if other:
            out.append(dict(title="Other tenant", what="A user from tenant B asks; the cached answer is tenant A's.",
                            expect="MISS (access_changed); plain cosine leaks it across tenants",
                            scenario=Scenario(other[0][1], user_id="u_b_analyst")))
        if len(other) > 1:
            r, p = other[1]
            out.append(dict(title="Stale source",
                            what=f"Report {r['doc_ids'][0]} was republished after the answer was cached.",
                            expect="MISS (stale_source); plain cosine serves the old answer",
                            scenario=Scenario(p, bump_docs=[r["doc_ids"][0]])))
        return out


# ---------------------------------------------------------------- uploads: find where each answer came from
_TOK = re.compile(r"\$?\d[\d,.]*%?|[A-Z][A-Za-z\-]{2,}")


def _key_tokens(text):
    """Numbers and capitalised names: the parts of an answer that must appear in its source document."""
    return {t.strip(".,").replace(",", "") for t in _TOK.findall(text)}


def _words(text):
    return {w for w in re.findall(r"[a-z]{4,}", text.lower())}


def link_sources(items, texts, min_score=0.3):
    """For each Q&A, the uploaded document whose text best contains the answer: mostly its numbers and names,
    then the other words of the question and answer as a tie-breaker.
    texts: {doc_id: text}. Returns one list of doc_ids per item (empty when nothing matches well enough)."""
    doc_tok = {d: _key_tokens(t) | {w.strip(".,").replace(",", "") for w in t.split()} for d, t in texts.items()}
    doc_words = {d: _words(t) for d, t in texts.items()}
    out = []
    for it in items:
        keys = _key_tokens(it["answer"]) | _key_tokens(it["question"])
        words = _words(it["question"] + " " + it["answer"])
        if not texts or not (keys or words):
            out.append([])
            continue

        def score(d):
            k = len(keys & doc_tok[d]) / len(keys) if keys else 0.0
            w = len(words & doc_words[d]) / len(words) if words else 0.0
            return 0.7 * k + 0.3 * w

        best = max(texts, key=score)
        out.append([best] if score(best) >= min_score else [])
    return out
