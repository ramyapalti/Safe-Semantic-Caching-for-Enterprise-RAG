# Mock benchmark data (public)

The real benchmark in `data/processed/` is built from paid fertilizer-market reports and e-mails, so it cannot be
published. This folder is a stand-in with the same files, fields, sizes and structure. Every company, tender
buyer, report publisher, person, e-mail address, programme and number in it is invented. Any match with a real
firm is accidental.

It is written by `scripts/make_mock_data.py`. The script needs no input data and no model. The same `--seed`
(default 2010) always gives the same files.

```bash
python -m scripts.make_mock_data                            # rewrites data/mock/ (this README is kept)
python -m scripts.make_mock_data --compare data/processed   # real vs mock statistics (counts only), and fails if
                                                            # any real question, paraphrase or answer opening appears here
```

Use it through `configs/mock.yaml` (53-question set) or `configs/mock_149.yaml` (149-question set), for example
`python -m scripts.run_baselines --config configs/mock_149.yaml --seeds 0`. Results go to `results/mock*/`,
which git ignores. **Numbers measured on this data are not the project's reported results.**

## Files

| File | Same as in `data/processed/` |
|---|---|
| `docs.jsonl` | 90 report e-mails and PDF texts from March 29 to April 4, 2010 (`doc_id, title, file, date, source_path, text`) |
| `miss_answers_149.jsonl` | 149 question families: question, paraphrases, answer, `doc_ids`, `hard_negative_of`, `contrast`, `evidence`, and on the first 15 rows `type`, `time_class`, `source` |
| `miss_answers.jsonl` | the first 53 families, 3 paraphrases each (the older 53-question set) |
| `acl.jsonl` | 3 users in 2 tenants plus one row per document. Scopes come from the title rule in `scripts/make_acl.py` |
| `bench_seed{0..4}.jsonl`, `bench149_seed{0..4}.jsonl` | query streams written by `scripts/make_bench.py` from the two question files |
| `probes.jsonl` | 13 questions that look like a cached family but ask about a period no document covers |
| `test_questions_149.csv` | the 460 phrasings in the layout of `dt/test_questions_149.csv` |

## How it is built

Each family asks about one fact in one of 13 kinds:
- cargo price
- shipment volume
- tender (number of offers or lowest offer)
- quarterly or nine-month earnings
- freight
- quarterly contract price
- weekly price move
- publication date
- plant outage (why)
- annual imports
- plant capacity
- financing
- stocks

A look-alike (`hard_negative_of`) is the same fact with one detail changed: month, product, region, basis
(FOB/CFR), period, quarter or tender attribute. Its `contrast` names the change, for example `FOB vs CFR`.

Each family words its question with up to 4 of the 4 to 7 wordings of its kind, in its own order. The facts are
written into 14 of the 90 documents, as in the real set. The other documents carry unasked facts and market
colour. An unasked fact never contradicts an asked one, and every `evidence` span appears verbatim in a cited
document.

The generic vocabulary the slot rules read (product, region, basis and month names) is kept. Companies are
invented, so the `company` slot of `src/safecache/slot_lexicon.py` (written from the real corpus) does not fire
on this data.

## How close it is to the real data

`python -m scripts.make_mock_data --compare data/processed`:

| | mock | real |
|---|---|---|
| families / phrasings | 149 / 460 | 149 / 460 |
| families with 0/1/2/3 paraphrases | 6/32/54/57 | 6/32/54/57 |
| look-alikes; parents with 1/2/3 look-alikes | 75; 44/14/1 | 75; 44/14/1 |
| with contrast / evidence; citing 2 documents | 78 / 119; 10 | 78 / 119; 10 |
| 53-question set: families / phrasings | 53 / 212 | 53 / 212 |
| documents / cited; e-mail / other | 90 / 14; 58 / 32 | 90 / 14; 58 / 32 |
| document length, median characters | 3,864 | 3,655 |
| ACL users / pricing docs / market docs | 3 / 60 / 30 | 3 / 60 / 30 |
| question / answer words (mean) | 13.3 / 14.3 | 12.4 / 17.1 |
| word overlap: question–paraphrase / parent–look-alike / unrelated | 0.30 / 0.30 / 0.08 | 0.22 / 0.44 / 0.08 |
| probes; stream length (seed 0), 53 / 149 set | 13; 212 / 460 | 13; 212 / 460 |

Behaviour, checked on CPU with a small embedding model (all-MiniLM-L6-v2, not BGE-M3), seed 0. The cosine cache
comes from `run_baselines`; the warm cache comes from `analyze_hard_negatives`.

| | mock | real |
|---|---|---|
| cosine 0.80: hit rate / share of hits that are wrong | 0.65 / 43% | 0.43 / 46% |
| cosine 0.90: hit rate / share of hits that are wrong | 0.30 / 56% | 0.14 / 52% |
| warm cache, cosine 0.80, families without look-alikes: wrong | 0.13 | 0.00 |

What carries over: about half of all cosine hits are wrong, and look-alikes cause most of them.

What does not:
- Template paraphrases sit closer together than human-written ones, so hit rates are higher.
- A few unrelated questions of the same kind are confused with each other, which does not happen in the real
  data.

## Scripts that still read `data/processed/` directly

These follow the config:
- `run_baselines` and `eval_scorers` take their streams from `paths.streams`.
- `run_bench` and `end_to_end` take them from flags (`--queries`, `--bench-pattern`).

These still name the real files in code, so they ignore the mock configs:
- `scripts/cold_cache.py` (the `bench149` streams)
- `scripts/eval_probes.py` (`probes.jsonl`)
- `scripts/check_questions.py`
- `scripts/experiments.py` (its default streams)
- `h200/config.yaml`

Point them at `data/mock/` before running them on this data.
