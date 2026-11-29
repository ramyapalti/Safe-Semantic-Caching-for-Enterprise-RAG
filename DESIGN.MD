# SafeCache: Design Doc

## Goal
A semantic cache in front of a RAG pipeline. It serves a saved answer only when the
new question passes four checks (scope, similarity, time, same-question judge).
If any check is unsure, it is a miss. Main result: time saved per query at a fixed
limit on wrong answers.

## Components
| Part | File | Status |
|---|---|---|
| Data extraction | scripts/ingest.py | Step 1 |
| Fake permission / version systems, miss table | safecache/providers.py | Step 2 |
| Cache (lookup / write / invalidate) | safecache/cache.py | Step 2 |
| Embeddings (BGE-M3) | safecache/embed.py | Step 3 |
| Storage (FAISS + SQLite) | safecache/store.py | Step 3 |
| Benchmark runner | scripts/run_bench.py | Step 3 |
| Learned match scorer (replaces one cosine threshold) | safecache/scorer.py, scripts/train_scorer.py | Step 8 |
| BGE-M3 dense + sparse in one pass | safecache/m3.py, safecache/embed.py (M3Embedder) | Step 8 |
| Time classifier | safecache/gates.py | Step 6 |
| Judge | safecache/judge.py | Step 7 |

## Data files
- `docs.jsonl`: one document per line: doc_id, title, file, date, source_path, text.
  doc_ids are assigned in sorted file order, so they stay stable while data/raw is unchanged.
- `miss_answers.jsonl`: question, answer, doc_ids used (Step 1b).
- `acl.jsonl`: fake users, their permissions, document permissions, change events (Step 1b).

## How we measure
- A miss costs `miss.latency_seconds` (config), added to the total; we don't actually wait.
- "Now" is the timestamp on each test query, not the computer clock (corpus is from 2010).
- Every benchmark run saves its config and results to `results/<date>_<name>.json`.

## Decisions log
| Date | Decision | Why |
|---|---|---|
| 2026-11-01 | Saved answers are shared by everyone with the same tenant + permissions | More hits; still safe since permissions are identical |
| 2026-11-01 | Every lookup re-checks the user's permissions with the permission system | A user's access may have been removed since the request was labeled |
| 2026-11-01 | Query timestamps act as "now" | Corpus is from 2010; tests run instantly and repeat the same way |
| 2026-11-01 | Miss cost is a configured number, not real waiting | Same results, far faster benchmark runs |
| 2026-11-01 | Plain auto-numbered row IDs (no SHA-256 keys) | Simpler; nothing needs hashing yet |
| 2026-11-01 | FAISS for vectors, SQLite for everything else | Both are single local files; easy to inspect and change |
| 2026-11-02 | Ingest .txt and .pdf only (90 docs); skip images and 14 old .doc files | Enough text to start; .doc can be converted later |
| 2026-11-02 | Scope by source: paid price reports = pricing, general news = market | Realistic split; title keywords gave only 4 pricing docs |
| 2026-11-02 | Lookup, write and adapter all fail closed: any error -> MISS / REJECTED | Errors must never serve an answer |
| 2026-11-02 | Saved entries use the user's scopes from the permission system, not the request's | The request label may be out of date |
| 2026-11-02 | Every entry is saved as time_class "static" for now | Placeholder until the time classifier (Step 6) |
| 2026-11-02 | Database starts empty each run (in memory); set store.db_path to a file to inspect it | Each benchmark run should be independent |
| 2026-11-02 | Wrong hit = served answer differs from the expected answer for that qid | Simple, automatic, no labeling needed |
| 2026-11-02 | Reported latency includes embedding the question | The real hit path has to embed too |
| 2026-11-29 | Match decision can use a learned scorer (`match.scorer: learned`); cosine stays the default | One cosine threshold cannot separate paraphrases from look-alikes (38 of 40 pairs). A logistic regression on cosine, centred cosine, BGE-M3 sparse weights and month/quarter conflicts serves far more correct hits at the same cap |
| 2026-11-29 | Thresholds are chosen with Learn then Test (delta 0.1) and stored in the scorer file | Picking the threshold whose measured wrong-hit rate equals the cap went over the cap on new questions in about half of the tests |
| 2026-11-29 | SafeCache stays domain-neutral: no corpus words in prompts, features or rules; data paths, streams and seeds come from config; look-alike families come only from `hard_negative_of` in the data; the scorer is retrained per corpus (`scripts/train_scorer.py`); an optional `judge.domain_hint` is the only place for corpus context | The fertilizer corpus is only the data we have. The cache must work in front of any RAG pipeline |
| 2026-11-29 | No ColBERT vectors in the cache | Same accuracy without them; they would add about 85 KB per entry |
| 2026-11-29 | The cache stores each entry's sparse weights and its dot product with the scorer's mean vector | Enough to compute every feature without reading the candidate's vector back |

## Open questions for the mentor
- What miss latency should we use?
- What expiry time for "latest/current" questions?
- Confirm: share saved answers across users with identical permissions?

## Results
(filled in from Step 3 onward)