# SafeCache dashboard: demo script (about 8 minutes)

The dashboard runs SafeCache's own code (`src/safecache`) on the public mock data. A plain cosine cache always runs
beside it, so every screen shows what a naive cache would have done.

## Before you start
- Start the app: `streamlit run app/dashboard.py`, then open http://localhost:8501. Loading takes about 20 s.
- Optional: run `python app/precompute_judge.py` once and restart the app, so the **LLM judge** toggle is enabled.
- Keep `app/demo_upload/DEMO_QUESTIONS.md` open to copy questions from.
- Colours mean the same thing everywhere:
  - **green**: a correct reuse, or a check that passed;
  - **red**: a wrong or unsafe answer, or the check that stopped the query;
  - **blue**: a safe miss, where the question goes to RAG;
  - **grey**: a check that was switched off or never reached.

## 1. Understand the problem (📖 How it works, ~1 min)
| Do | Say |
|---|---|
| Point at the banner | "A RAG answer costs about 3 s. A semantic cache reuses old answers to similar questions, but similar is not the same." |
| Point at the 6-step flow | "Steps 1–3 are what every semantic cache does. Steps 4–6 are what SafeCache adds: slot rules, an LLM judge, and a permission and freshness recheck at serve time." |
| Point at the three panels | "Every reuse must pass three questions: is it the same question, is this user allowed to see it, and is it still true?" |

## 2. See the traps (🧪 Edge cases, ~3 min)
Each **Run ▶** opens the Playground with that case loaded. Run these in order and come back between them.

| Card | Expect | Say |
|---|---|---|
| 🔁 Exact repeat → 🗣️ Paraphrase | both caches HIT, ~3 s saved | "The cache is useful: different wording, same answer." |
| 🔀 Look-alike: period | plain cosine gives a **WRONG ANSWER** (red); SafeCache misses with `slot_conflict` | "March 31 vs February 28. The vectors are almost the same, the answers are not." |
| 🔀 Look-alike: place or product | same pattern (ammonia vs urea) | "Cosine cannot see one changed word." |
| ❓ Unanswerable probe | plain cosine answers about another period | "No report covers June, yet the plain cache answers anyway." |
| 👤 Permission: junior user | plain cosine is **UNSAFE**: it leaks a pricing answer; SafeCache misses with `access_changed` | "Without a recheck, the cache becomes a data leak." |
| 🏢 Other tenant / 🚫 Access revoked | `access_changed` | "Permissions are checked when the answer is served, not only when it was stored." |
| 📰 Stale source | `stale_source` | "The report was republished, so the cached answer may be out of date." |

## 3. Look inside one decision (🔍 Playground, ~2 min)
Use the case that is loaded (for example the period look-alike).
1. **Verdict cards**: SafeCache is on the left and the plain cache on the right. Each card shows the answer and its latency.
2. **The 6 step cards** (two rows of three): read them in order, 1 to 6. The red card names the check that stopped the query and why, for example `month: jan vs mar`.
3. **Candidates table**: the green row is the question's own family, the only correct answer to reuse. Point out that the wrong candidate has a high cosine score.
4. **Turn a check off**: in the sidebar, switch off **Slot rules**. The same look-alike now gets a wrong HIT from SafeCache too. Switch it back on.
5. **Change the threshold**: move the cosine threshold from 0.80 to 0.70 and ask a paraphrase. You get more hits; the plain cache also makes more mistakes.
6. **Change the world**: open **🌍 Change the world before asking**, republish the report shown in the caption, and the query misses with `stale_source`.

## 4. Try it on your own data (📤 Your data, ~2 min)
1. Upload `app/demo_upload/qa.csv`, which holds only `question,answer`, and `app/demo_upload/docs.zip`, which holds 10 reports.
2. Press **🔥 Warm up**. Say: "We upload only data. SafeCache works out which report each answer came from, who may read that report, and its version."
3. Open **👀 See what is in the cache**: the source report and the scope for each answer.
4. Ask questions from `DEMO_QUESTIONS.md`:
   - a **paraphrase** (rows 1–13): HIT in tens of ms, against ~3 s without a cache;
   - a **look-alike** (rows 14–21): MISS with `slot_conflict`, while the plain cache would serve the wrong number;
   - row 22 asked as `u_a_junior`, or row 24 as `u_b_analyst`: MISS with `access_changed`.
5. Scroll to **3. This session on your data**: hit rate, average latency of hits vs misses, and total time saved, with a latency chart for each query.

## Closing line
"SafeCache keeps the speed of a semantic cache, with hits in milliseconds instead of seconds, while refusing reuse when the
question, the user's access or the source report doesn't match. Every decision on screen came from the project's own
cache code."

## If something goes wrong
- **The LLM judge toggle is grey**: no judge scores have been computed. Run `python app/precompute_judge.py` and restart the app.
- **A paraphrase misses on your own data**: the small CPU embedder (MiniLM) scored it below 0.80. Lower the threshold to show the trade-off.
- **The first query is slow**: it includes loading the model. Later queries take milliseconds.
