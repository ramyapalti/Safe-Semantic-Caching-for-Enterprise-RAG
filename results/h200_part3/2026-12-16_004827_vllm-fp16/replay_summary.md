# Part 3 replay on NVIDIA H200 (2026-12-16_004827_vllm-fp16)

Cells: correct hits (wrong hits) as shares of queries, judge calls per query, share of queries spot-checked. bench = 460-query streams, empty cache, no size limit, all queries. zipf = 5,000 queries after the first 1,000, group-aware GDSF. Judge scores from this GPU (vllm-none-fp16); thresholds chosen on the laptop. Judge ms per candidate: {'q': 14.768, 'a': 7.995, 'min': 22.762}.

## bench

|  | unlimited |
| --- | --- |
| baseline + none | 51.8% (5.6%) j1.11 spot 0.0% saved 1.53s |
| baseline + random 2% | 50.4% (5.6%) j1.11 spot 1.4% saved 1.49s |
| baseline + sure but alone | 30.4% (5.1%) j1.41 spot 22.0% saved 0.88s |
| baseline + judge unsure | 41.0% (2.2%) j1.11 spot 15.0% saved 1.21s |
| ours + none | 55.4% (3.7%) j0.99 spot 0.0% saved 1.64s |
| ours + random 2% | 54.1% (3.6%) j0.99 spot 1.4% saved 1.60s |
| ours + sure but alone | 32.4% (3.5%) j1.39 spot 23.2% saved 0.94s |
| ours + judge unsure | 43.1% (1.1%) j0.99 spot 15.4% saved 1.27s |

## zipf

|  | 15 entries (10%) | 37 entries (25%) | 74 entries (50%) |
| --- | --- | --- | --- |
| baseline + none | 49.0% (0.6%) j0.39 spot 0.0% saved 2.12s | 64.0% (1.3%) j0.54 spot 0.0% saved 2.68s | 77.3% (2.4%) j0.66 spot 0.0% saved 3.16s |
| baseline + random 2% | 48.4% (0.6%) j0.39 spot 0.6% saved 2.09s | 63.3% (1.3%) j0.54 spot 0.7% saved 2.65s | 76.6% (2.2%) j0.66 spot 0.9% saved 3.13s |
| baseline + sure but alone | 34.9% (0.6%) j0.41 spot 14.0% saved 1.47s | 46.5% (1.3%) j0.64 spot 17.6% saved 1.92s | 57.2% (2.0%) j0.84 spot 20.4% saved 2.32s |
| baseline + judge unsure | 43.6% (0.2%) j0.39 spot 5.8% saved 1.91s | 58.1% (0.4%) j0.55 spot 6.9% saved 2.44s | 70.3% (1.0%) j0.67 spot 8.3% saved 2.88s |
| ours + none | 49.9% (0.5%) j0.41 spot 0.0% saved 2.15s | 65.3% (0.9%) j0.55 spot 0.0% saved 2.74s | 78.7% (1.6%) j0.64 spot 0.0% saved 3.21s |
| ours + random 2% | 49.3% (0.5%) j0.41 spot 0.6% saved 2.13s | 64.5% (0.9%) j0.55 spot 0.8% saved 2.70s | 77.8% (1.4%) j0.64 spot 1.0% saved 3.18s |
| ours + sure but alone | 35.2% (0.5%) j0.49 spot 14.7% saved 1.47s | 47.0% (0.9%) j0.72 spot 18.4% saved 1.93s | 57.6% (1.4%) j0.90 spot 21.2% saved 2.32s |
| ours + judge unsure | 44.1% (0.0%) j0.41 spot 6.3% saved 1.93s | 57.9% (0.1%) j0.56 spot 8.3% saved 2.46s | 69.9% (0.5%) j0.65 spot 9.6% saved 2.87s |
