# SafeCache

SafeCache is a research prototype of a **semantic cache that sits in front of a RAG pipeline**. If a new question means the same thing as one already answered, it reuses the saved answer instead of running the slow pipeline.

The risk is serving a wrong, outdated, or unauthorized answer, so anything uncertain counts as a miss. The project's main goal is to measure **time saved per query at a fixed limit on wrong answers**.

> **Status:** The project is at about Step 3 of its planned build. The RAG pipeline isn't connected yet; a table of prepared answers and a configured latency stand in for it, which makes benchmarks fast and repeatable.

## How a query flows through the system

```mermaid
flowchart TD
    A[Question arrives] --> B[Embed with BGE-M3]
    B --> C{Cache lookup:<br/>similar enough and live?}
    C -- Match --> D{Final re-check:<br/>access and document version}
    C -- No match --> F[Simulated pipeline:<br/>prepared answer]
    D -- Pass --> E[Hit: serve saved answer]
    D -- Fail --> F
    F --> G[Try to save to cache]
    G --> H[Miss: serve answer<br/>and add fixed cost]
```

## How the pipeline works

### 1. Prepare the data

| Script | Input | Output | What it does |
|---|---|---|---|
| `ingest.py` | Files in `data/raw` | `docs.jsonl` | Extracts text from PDF, DOCX, XLSX, and TXT files, and takes each date and title from the folder name. |
| `list_docs.py` | `docs.jsonl` | Printed list | Lists the documents so people can choose which ones to write questions from. |
| `make_acl.py` | `docs.jsonl` | `acl.jsonl` | Creates three fake users and labels each document `pricing` or `market` based on its title. |
| `make_bench.py` | `miss_answers.jsonl` | `bench.jsonl` | Shuffles all questions and paraphrases with a fixed seed, then gives them simulated timestamps 5 minutes apart. |

`miss_answers.jsonl` holds each question's prepared answer, paraphrases, and source documents. It must exist before you run `make_bench.py`, and no script in this README creates it.

### 2. Replay the queries

`run_bench.py` sends each query in `bench.jsonl` through the cache in order. The cache starts empty by default, so early questions tend to miss and later paraphrases can hit their saved answers.

For each query:

1. **Embed:** BGE-M3 turns the question into a 1024-number normalized vector.
2. **Look up:** FAISS finds the closest saved questions. The best live entry at or above the cosine threshold becomes the candidate.
3. **Re-check:** The adapter confirms that the user can still read every source document and that each one is still the same version.
4. **Hit:** If the re-check passes, the saved answer is served.
5. **Miss:** If there is no match or the re-check fails, the adapter gets the prepared answer and tries to save it. The save is rejected if the entry is malformed, a source is stale, or the user's scopes can't read a source.

### 3. Measure the results

Each run saves its config, per-query rows, and these metrics to `results/`:

- **Hit rate:** How often a saved answer was served.
- **Wrong hits:** Hits where the answer text differs from the expected answer for that question ID.
- **Blocked hits and miss reasons:** How often the re-check refused a candidate, and why queries missed.
- **Latency:** The p50, p95, mean, and time saved compared with no cache.

Running with different `--threshold` values shows the main tradeoff: a lower threshold usually means more hits, but also more risk of wrong ones.

## Running it

Run these commands from the project root, with the source files in `data/raw`, `miss_answers.jsonl` in `data/processed`, and settings in `configs/default.yaml`.

```bash
python -m scripts.ingest       # data/raw -> data/processed/docs.jsonl
python -m scripts.list_docs    # optional: list the documents
python -m scripts.make_acl     # creates data/processed/acl.jsonl
python -m scripts.make_bench   # creates data/processed/bench.jsonl

python -m scripts.run_bench --name plain_cosine
python -m scripts.run_bench --name plain_cosine_085 --threshold 0.85
```

Python packages used by the code: `pymupdf`, `python-docx`, `openpyxl`, `numpy`, `faiss`, `sentence-transformers`, and `pyyaml`.

## What each code file does

| File | Purpose |
|---|---|
| `safecache/contract.py` | Defines the inputs and outputs for lookup, write, and invalidate. |
| `safecache/cache.py` | Contains the cache logic. Lookup and write errors become a miss or rejection rather than a served answer. |
| `safecache/store.py` | Stores vectors in FAISS, and answers and document dependencies in SQLite. |
| `safecache/adapter.py` | Handles one query from start to finish, including the re-check and latency count. |
| `safecache/providers.py` | Fakes the permission system, document versions, and RAG pipeline. |
| `safecache/embed.py` | Loads the BGE-M3 model and creates normalized embeddings. |
| `safecache/config.py` | Loads the YAML settings. |

## What is implemented so far

The design calls for four checks: scope, similarity, time, and a same-question judge.

| Feature | Current state |
|---|---|
| Similarity check | Working |
| Permission and version re-check | Working, but outside the four cache checks |
| Scope partitions (Step 4) | Not built; all users share one partition |
| Invalidation (Step 5) | Stub that does nothing |
| Time check (Step 6) | Not built; every entry is saved as `static` and expiry is ignored |
| Same-question judge (Step 7) | Not built |

The benchmark also only uses `u_a_analyst`, who can read everything, so it doesn't test permissions yet.

## Known limitations

- **Unauthorized answers on a miss:** The adapter returns the prepared answer even if the user can't read its sources. The save is rejected, but the user still gets the answer. This needs fixing before multi-user tests in Step 4 can be trusted.
- **Wrong-hit limits:** The metric compares exact text, so two different questions with identical answer text wouldn't count as wrong.
- **Latency limits:** Save time isn't counted, and miss cost is a configured number rather than a real measurement.
- **Repeated blocks:** Without invalidation, a stale entry stays live. It can keep being offered and blocked, while each miss adds a new entry.

## Documentation to update

- The `cache.py` docstring says lookup always misses, but it now does similarity search.
- `DESIGN.MD` says only TXT and PDF files are ingested, but the code also reads DOCX and XLSX.
- `DESIGN.MD` says `acl.jsonl` includes change events, but `make_acl.py` doesn't write any.

## More information

See `DESIGN.MD` for design decisions, open questions, and results. Its results section is still a placeholder, so check `results/` for benchmark output.
