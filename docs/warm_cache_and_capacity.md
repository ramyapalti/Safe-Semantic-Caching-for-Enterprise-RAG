# Checks before a cache hit, cache space and end-to-end results

All numbers in this note come from the 149-question set (460 phrasings, 74 look-alike families). The runs were done on 2026-12-12 on an Apple M5 laptop. A look-alike is a question that reads almost the same as another question but has a different answer, e.g., the same price in March and in April. The code is on the branch `warm-cache-ablation`.

## Summary

- A Qwen3-4B judge is the strongest check we have. On a stream where the cache starts empty, starship204's setup (slot rules plus the 4B judge) gets 55.4% correct hits at 3.6% wrong hits. The best possible is 67.6%. Today's cosine threshold of 0.87, with the slot rules, gets 22.4%.
- Most of that gain comes from the judge and not from the slot rules. The 4B judge with no slot rules gets 51.7% correct, but at 5.7% wrong. The slot rules were written for this corpus, so the judge alone is the number to expect on a new corpus.
- The judge thresholds that the tests pick are tiny, about 1e-8. A threshold that small depends on very small probabilities, which can change with the number format or the GPU. A larger threshold of 0.0115 gives 43.8% correct at 2.5% wrong.
- On the laptop, one 4B judge call takes about 0.8 seconds. With a RAG cost of 3 seconds, most of the time saved by the extra hits is spent on judge calls. We need to measure the judge on a GPU before we choose it.
- When the cache is full, the best policy in our tests keeps entries with many recent hits and a high RAG cost, and counts hits per answer rather than per phrasing. We call it group-aware GDSF below. At every cache size it had the most correct hits or close to the most, and among the fewest wrong hits.
- The cache should save every miss, including a second phrasing of an answer it already holds. Refusing the extra phrasings cost 7 to 14 points of correct hits.
- We found a blind spot in any check that learns look-alikes from the cache. A look-alike that always gets the wrong cached answer never misses, so it is never saved, so the check never learns about it. Running RAG again on 2% of the hits, and saving the question when the answers differ, removes most of the problem. In our test, wrong hits fell from 4.3% to 1.7%.

## How we measured

We used two kinds of test.

- Warm cache. Every phrasing is a query, and every other phrasing is already in the cache. This is the setup in starship204's `scripts/diagnostic.py`. It shows how well a check can separate the right cached question from a look-alike. The best possible is 98.7%.
- Live stream. The cache starts empty and fills as queries arrive. We used two workloads. The first is the 460-query streams, where each phrasing is asked once (best possible 67.6%). The second is 5,000 queries where some questions are much more popular than others and the popular questions change three times during the stream.

Correct and wrong are shares of all queries. The thresholds for each setup were chosen so that wrong hits stay under a limit, usually 5%. In the warm cache we chose them on four fifths of the look-alike families and tested them on the other fifth, five times over. This is cross-validation, and the families in the test part are never used to choose the thresholds. We used the same split as starship204, and our code gives his numbers exactly (40.4% for cosine plus slot rules, and 87.6% at 4.8% wrong with the 4B judge).

The checks we combined are these.

- Cosine. The cache takes the five closest cached phrasings with a cosine above a floor.
- Learned scorer. A small logistic regression. Its features are the cosine and the words the two questions share. We trained it again inside each split, so it never saw the test families.
- Slot rules. starship204's list of months, periods, products, companies and places. If two questions name different values for the same slot, the candidate is rejected. The list was written by reading this corpus.
- Family check, oracle. It rejects every declared look-alike using the labels in the data. A real cache does not have these labels, so this is only an upper bound.
- Family check, automatic. It needs no labels. It finds cached entries with close questions and different answers, finds the words that separate them, and rejects a candidate when the new question uses the other entry's words. The code is in `safecache/lookalikes.py`.
- Judge. A Qwen3 model answers Yes or No. We read the probability of Yes. Prompt q compares the two questions in both orders. Prompt a asks whether the cached answer answers the new question. Prompt min takes the lower of the two, so both must say yes. This is starship204's judge-min.

## Part 1. Which checks to use (warm cache)

Cross-validated correct hits at a 5% wrong-hit limit. Wrong hits are in brackets. Each judge column uses that model's best prompt.

| Checks before the judge | No judge | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
|---|---|---|---|---|
| none | 7.4% (5.0%) | 42.6% | 70.2% | 83.7% (5.9%) |
| slot rules | 40.9% (5.0%) | 54.1% | 80.2% | 87.6% (4.8%) |
| automatic family check | 11.5% (5.4%) | 43.7% | 69.8% | 82.6% (5.9%) |
| slot rules, automatic family check and scorer | 59.8% (5.4%) | 67.0% | 81.5% | 86.1% (5.2%) |
| oracle family check | 91.1% (5.2%) | 91.1% | 91.3% | 94.3% (1.3%) |

What this shows:

- Look-alikes cause almost all of the wrong hits. With a perfect family check, plain cosine reaches 91.1% with no judge.
- The 4B judge is close to that. The 1.7B judge is 7 to 14 points behind it, and the 0.6B judge is weak.
- For the 4B judge, prompt min is better than prompt q (83.7% against 79.3%). Prompt a alone is weaker for every model.
- With a 4B judge, the scorer and the automatic family check add little. They help a cheaper setup. With no judge, the scorer and the automatic family check raise slot rules from 40.9% to 59.8%.
- Several judge setups go over the limit when tested this way, e.g., 5.9% wrong at a 5% limit.

Time per candidate on the laptop, with one pair at a time, is about 95 ms for 0.6B (prompt q), 313 ms for 1.7B (prompt min) and 809 ms for 4B (prompt min). Prompt min needs three model passes. A query asks the judge about 1 to 1.7 times.

## Part 2. End to end on a live stream

We replayed the 460-query streams (3 seeds) with each setup. The RAG cost is 3 seconds per miss. Time saved is per query, after subtracting the judge time measured on the laptop.

| Setup | Correct | Wrong | Wrong among served answers | Time saved per query | Judge calls per query |
|---|---|---|---|---|---|
| Cosine 0.87 and slot rules (today, from starship204's run) | 22.4% | 3.6% | 13.9% | | 0 |
| Slot rules and 4B judge (starship204) | 55.4% | 3.6% | 6.1% | 0.86 s | 0.99 |
| 4B judge only | 51.7% | 5.7% | 10.0% | 0.66 s | 1.11 |
| 4B judge only, threshold 0.0115 | 43.8% | 2.5% | 5.5% | 0.17 s | 1.41 |
| Automatic family check and 4B judge | 49.3% | 6.0% | 10.9% | 0.22 s | 1.56 |
| Slot rules, automatic family check and 1.7B judge | 43.3% | 5.2% | 10.8% | 1.00 s | 0.97 |
| Automatic family check and 1.7B judge | 37.8% | 3.6% | 8.7% | 0.81 s | 1.03 |
| Scorer, slot rules and automatic family check | 30.4% | 4.4% | 12.7% | 0.91 s | 0 |
| Scorer and automatic family check | 19.9% | 3.7% | 15.6% | 0.60 s | 0 |

Our simulator gives starship204's number exactly (55.4%), so the two pipelines measure the same thing.

What this shows:

- All setups score lower here than in the warm cache. The thresholds were chosen in the warm cache, where every paraphrase is already saved. A cache that starts empty has fewer paraphrases to match.
- The setups without a judge lose the most. Scorer, slot rules and automatic family check drop from 59.8% to 30.4%.
- On the laptop, the setups without a judge save as much time as the 4B setups, because each 4B call costs 0.8 seconds. On a GPU the judge would cost much less. Ramya measured about 24 to 45 ms per pass for a 3B model on an L4.

## Part 3. A cache with limited space

The cache holds 15, 37 or 74 entries, which is 10%, 25% or 50% of the questions. An entry is one saved phrasing and its answer. We used the 5,000-query workload and measured after the first 1,000 queries. The checks are scorer, slot rules and automatic family check. Each question has its own RAG cost, drawn at random around 3 seconds. The GDSF policies use this cost.

| Policy | 15 entries | 37 entries | 74 entries |
|---|---|---|---|
| No limit | 95.9% (1.9%) | | |
| Random or first in, first out | 28.9% (0.6%) | 45.4% (1.1%) | 60.8% (1.6%) |
| Least recently used | 33.0% (0.5%) | 51.5% (1.3%) | 65.8% (1.6%) |
| Fewest hits | 41.2% (0.2%) | 55.3% (2.5%) | 68.6% (2.6%) |
| Hits times cost (GDSF) | 39.8% (1.0%) | 55.2% (1.2%) | 67.3% (1.9%) |
| Save only if the new question is asked more often (TinyLFU) | 42.4% (0.8%) | 54.9% (1.7%) | 66.8% (1.8%) |
| Group-aware GDSF | 42.3% (0.5%) | 55.8% (0.9%) | 68.2% (1.5%) |
| GDSF, never save a second phrasing | 35.0% (1.2%) | 45.3% (1.2%) | 53.8% (2.7%) |

GDSF means GreedyDual-Size-Frequency. It drops the entry with the lowest value of hits times RAG cost, and older hits count less over time. Group-aware GDSF counts the hits of all phrasings with the same answer together and splits them over those phrasings.

The 5,000 queries come from only 460 phrasings, so many queries repeat a phrasing word for word. To check this, we generated 626 new paraphrases with Qwen3-4B on the laptop and kept only those with the same numbers, months, periods and names as the original. With 1,086 phrasings, word-for-word repeats fall from about 60% to 70% of hits to about 25% to 40%. The order of the policies stays the same. Group-aware GDSF is still among the policies with the fewest wrong hits.

With the 4B judge and group-aware GDSF, starship204's setup gets 49.9%, 65.3% and 78.6% correct at the three sizes. The 4B judge alone gets 49.0%, 64.0% and 77.3%.

### The blind spot and spot checks

In one stream, the setup without slot rules served "Sabic April 2010 ammonia shipments" the cached March answer about 360 times. The wrong-hit rate was 11% even with no space limit. The April question always hit the March entry, so it never missed and was never saved. The automatic family check only knows look-alikes that are in the cache, so it never learned about April. The scorer also let the pair through with a score of 0.984 against a threshold of 0.983. The slot rules catch it because the months differ.

A spot check fixes this. For a small share of hits, the cache also runs RAG and serves the new answer. If the new answer differs from the cached one, the cache saves the new question as its own entry. With spot checks on 2% of hits whose scorer score is near the threshold, wrong hits with no space limit fell from 4.3% to 1.7%, and correct hits rose from 92.9% to 95.4%. In the other setups, spot checks cost about one point of correct hits or less. In the setup with slot rules, the automatic family check and the 1.7B judge, they cut wrong hits from 4.0% to 2.4% at 37 entries. In a real cache, "the answers differ" needs its own check, e.g., the same sources and the same figures.

## Limits of these results

- All numbers come from one corpus of 149 questions about fertilizer markets in 2010.
- The RAG cost is simulated.
- The generated paraphrases passed automatic checks only. Nobody has reviewed them yet. The review file is `data/generated/miss_answers_149_paraphrase_review.csv`.
- The judge times were measured on a laptop. They are not the times on a GPU.
- The slot rules are written for this corpus and do not carry over to another one.

## Questions for the team

1. Should the wrong-hit limit count wrong hits among all queries, or among served answers? starship204's setup is 3.6% wrong among all queries and 6.1% among served answers.
2. Which judge threshold should we use? The 1e-8 threshold gets the most hits, and 0.0115 is safer.
3. Can someone with GPU access measure the 4B judge (prompt min) one pair at a time on an L4 or the H200?
4. Can someone review a sample of the generated paraphrases?

## How to run it again

```bash
python -m scripts.warm_ablation --config configs/local_149.yaml          # Part 1
python -m scripts.cache_capacity --config configs/local_149.yaml          # Part 3
python -m scripts.end_to_end --prefill                                     # Part 2 and judge setups in Part 3
python -m scripts.generate_paraphrases --n 5                               # extra paraphrases
python -m scripts.cache_capacity --config configs/local_149_aug.yaml      # Part 3 with them
```

Results are written to `results/local/warm`, `results/local/capacity` and `results/local/end_to_end`. These folders are not in git.
