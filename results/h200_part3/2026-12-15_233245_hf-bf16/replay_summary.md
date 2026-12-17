# Part 3 replay on NVIDIA H200 (2026-12-15_233245_hf-bf16)

Cells: correct hits (wrong hits) as shares of queries, judge calls per query, share of queries spot-checked. bench = 460-query streams, empty cache, no size limit, all queries. zipf = 5,000 queries after the first 1,000, group-aware GDSF. Judge scores from this GPU (hf-none-bf16); thresholds chosen on the laptop. Judge ms per candidate: {'q': 25.22, 'a': 24.922, 'min': 50.279}.

## bench

|  | unlimited |
| --- | --- |
| baseline + none | 52.0% (5.7%) j1.11 spot 0.0% saved 1.50s |
| baseline + random 2% | 50.8% (5.5%) j1.11 spot 1.4% saved 1.47s |
| baseline + sure but alone | 30.5% (5.2%) j1.41 spot 22.0% saved 0.84s |
| baseline + judge unsure | 40.7% (2.3%) j1.11 spot 15.5% saved 1.17s |
| ours + none | 55.5% (3.7%) j0.99 spot 0.0% saved 1.62s |
| ours + random 2% | 54.4% (3.5%) j0.99 spot 1.4% saved 1.58s |
| ours + sure but alone | 32.4% (3.5%) j1.40 spot 23.3% saved 0.90s |
| ours + judge unsure | 42.8% (1.2%) j0.99 spot 15.7% saved 1.24s |

## zipf

|  | 15 entries (10%) | 37 entries (25%) | 74 entries (50%) |
| --- | --- | --- | --- |
| baseline + none | 49.2% (0.6%) j0.39 spot 0.0% saved 2.11s | 64.2% (1.4%) j0.55 spot 0.0% saved 2.68s | 77.7% (2.4%) j0.67 spot 0.0% saved 3.15s |
| baseline + random 2% | 48.7% (0.6%) j0.39 spot 0.6% saved 2.09s | 63.5% (1.4%) j0.55 spot 0.7% saved 2.65s | 76.7% (2.4%) j0.67 spot 0.9% saved 3.12s |
| baseline + sure but alone | 35.2% (0.6%) j0.41 spot 14.0% saved 1.46s | 46.3% (1.4%) j0.64 spot 18.0% saved 1.90s | 57.0% (2.1%) j0.85 spot 20.8% saved 2.29s |
| baseline + judge unsure | 43.5% (0.2%) j0.39 spot 6.1% saved 1.90s | 57.6% (0.4%) j0.56 spot 7.6% saved 2.42s | 69.9% (1.0%) j0.68 spot 9.0% saved 2.85s |
| ours + none | 50.0% (0.5%) j0.41 spot 0.0% saved 2.14s | 65.2% (1.0%) j0.55 spot 0.0% saved 2.72s | 78.5% (1.7%) j0.64 spot 0.0% saved 3.19s |
| ours + random 2% | 49.3% (0.5%) j0.41 spot 0.6% saved 2.11s | 64.5% (0.9%) j0.55 spot 0.8% saved 2.69s | 77.8% (1.3%) j0.64 spot 1.0% saved 3.15s |
| ours + sure but alone | 35.2% (0.5%) j0.49 spot 14.8% saved 1.45s | 46.7% (0.9%) j0.72 spot 18.7% saved 1.90s | 57.2% (1.6%) j0.91 spot 21.5% saved 2.28s |
| ours + judge unsure | 44.1% (0.0%) j0.41 spot 6.3% saved 1.92s | 57.8% (0.1%) j0.56 spot 8.3% saved 2.44s | 69.8% (0.4%) j0.65 spot 9.7% saved 2.85s |
