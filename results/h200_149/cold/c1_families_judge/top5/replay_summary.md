# Part 3 replay on cpu (top5)

Cells: correct hits (wrong hits) as shares of queries, judge calls per query, share of queries spot-checked. bench = 460-query streams, empty cache, no size limit, all queries. zipf = 5,000 queries after the first 1,000, group-aware GDSF. Judge scores from this GPU (hf-none-bf16); thresholds chosen on the laptop. Judge ms per candidate: {'q': 25.22, 'a': 24.922, 'min': 50.279}.

## bench

|  | unlimited |
| --- | --- |
| cosine@0.87 + none | 18.4% (13.3%) j0.00 spot 0.0% saved 0.55s |
| cosine+slots@0.87 + none | 22.4% (3.6%) j0.00 spot 0.0% saved 0.67s |
| scorer+family_auto + none | 19.9% (3.7%) j0.00 spot 0.0% saved 0.60s |
| scorer+slots+family_auto + none | 30.4% (4.4%) j0.00 spot 0.0% saved 0.91s |
| baseline + none | 52.0% (5.7%) j1.11 spot 0.0% saved 1.50s |
| judge4B@2% + none | 43.7% (2.6%) j1.41 spot 0.0% saved 1.24s |
| ours + none | 55.5% (3.7%) j0.99 spot 0.0% saved 1.62s |

## zipf

|  | 15 entries (10%) | 37 entries (25%) | 74 entries (50%) |
| --- | --- | --- | --- |
| cosine@0.87 + none | 40.4% (1.4%) j0.00 spot 0.0% saved 1.79s | 50.9% (4.1%) j0.00 spot 0.0% saved 2.22s | 62.0% (6.5%) j0.00 spot 0.0% saved 2.65s |
| cosine+slots@0.87 + none | 40.4% (0.8%) j0.00 spot 0.0% saved 1.79s | 52.4% (1.6%) j0.00 spot 0.0% saved 2.27s | 64.8% (2.1%) j0.00 spot 0.0% saved 2.74s |
| scorer+family_auto + none | 38.0% (0.3%) j0.00 spot 0.0% saved 1.72s | 52.7% (0.8%) j0.00 spot 0.0% saved 2.28s | 65.2% (1.2%) j0.00 spot 0.0% saved 2.75s |
| scorer+slots+family_auto + none | 42.3% (0.5%) j0.00 spot 0.0% saved 1.87s | 55.8% (0.9%) j0.00 spot 0.0% saved 2.39s | 68.2% (1.5%) j0.00 spot 0.0% saved 2.85s |
| baseline + none | 49.2% (0.6%) j0.39 spot 0.0% saved 2.11s | 64.2% (1.4%) j0.55 spot 0.0% saved 2.68s | 77.7% (2.4%) j0.67 spot 0.0% saved 3.15s |
| judge4B@2% + none | 45.8% (0.3%) j0.37 spot 0.0% saved 1.99s | 61.1% (0.6%) j0.55 spot 0.0% saved 2.55s | 73.8% (1.1%) j0.67 spot 0.0% saved 3.01s |
| ours + none | 50.0% (0.5%) j0.41 spot 0.0% saved 2.14s | 65.2% (1.0%) j0.55 spot 0.0% saved 2.72s | 78.5% (1.7%) j0.64 spot 0.0% saved 3.19s |
