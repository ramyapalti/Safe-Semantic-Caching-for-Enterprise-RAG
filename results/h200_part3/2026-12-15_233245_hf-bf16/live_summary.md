# Part 3 live latency (2026-12-15_233245_hf-bf16, NVIDIA H200)

SafeCache time per query, measured on this GPU, one query at a time. RAG is not included: a miss and a spot-checked query also pay the deployment's RAG time. exact = word-for-word repeat (text lookup, no model).

|  | queries | semantic hit p50 ms | semantic hit p95 ms | miss overhead p50 ms | miss overhead p95 ms | embed p50 ms | search p50 ms | judge ms / query | judge calls / query | spot-checked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bench / baseline / none / unlimited | 1380 | 58.1 | 111.9 | 8.2 | 252.7 | 7.1 | 0.19 | 56.8 | 1.11 | 0.0% |
| bench / baseline / sure but alone / unlimited | 1380 | 61.1 | 164.7 | 8.2 | 248.5 | 7.1 | 0.19 | 70.1 | 1.37 | 21.7% |
| bench / baseline / judge unsure / unlimited | 1380 | 57.1 | 110.1 | 8.0 | 246.1 | 6.9 | 0.18 | 55.5 | 1.11 | 14.7% |
| bench / ours / none / unlimited | 1380 | 56.9 | 105.6 | 7.6 | 160.3 | 6.9 | 0.18 | 49.6 | 0.99 | 0.0% |
| bench / ours / sure but alone / unlimited | 1380 | 61.3 | 166.7 | 8.1 | 160.0 | 7.1 | 0.19 | 70.4 | 1.38 | 22.8% |
| bench / ours / judge unsure / unlimited | 1380 | 57.9 | 108.1 | 8.0 | 163.0 | 7.0 | 0.19 | 50.7 | 0.99 | 15.7% |
| zipf / baseline / none / 15 | 2000 | 57.0 | 70.5 | 7.2 | 58.1 | 6.9 | 0.18 | 20.4 | 0.41 | 0.0% |
| zipf / baseline / sure but alone / 15 | 2000 | 57.1 | 106.3 | 7.2 | 58.0 | 6.9 | 0.18 | 21.5 | 0.43 | 10.5% |
| zipf / baseline / judge unsure / 15 | 2000 | 57.1 | 71.0 | 7.2 | 58.1 | 7.0 | 0.18 | 19.7 | 0.39 | 3.5% |
| zipf / ours / none / 15 | 2000 | 57.0 | 60.5 | 7.2 | 58.0 | 6.9 | 0.18 | 19.2 | 0.38 | 0.0% |
| zipf / ours / sure but alone / 15 | 2000 | 57.7 | 109.8 | 7.3 | 58.5 | 7.0 | 0.18 | 21.6 | 0.43 | 11.4% |
| zipf / ours / judge unsure / 15 | 2000 | 57.5 | 63.5 | 7.2 | 58.4 | 7.0 | 0.18 | 19.6 | 0.39 | 4.3% |
| zipf / baseline / none / 37 | 2000 | 58.2 | 71.9 | 7.4 | 108.7 | 7.1 | 0.19 | 28.2 | 0.55 | 0.0% |
| zipf / baseline / sure but alone / 37 | 2000 | 57.1 | 105.5 | 7.3 | 107.5 | 6.9 | 0.18 | 28.7 | 0.57 | 10.2% |
| zipf / baseline / judge unsure / 37 | 2000 | 57.5 | 70.9 | 7.3 | 108.2 | 7.0 | 0.18 | 28.0 | 0.55 | 5.2% |
| zipf / ours / none / 37 | 2000 | 57.4 | 69.1 | 7.4 | 109.8 | 7.0 | 0.19 | 28.6 | 0.56 | 0.0% |
| zipf / ours / sure but alone / 37 | 2000 | 58.8 | 158.8 | 7.5 | 110.4 | 7.1 | 0.19 | 34.8 | 0.68 | 12.8% |
| zipf / ours / judge unsure / 37 | 2000 | 57.7 | 69.6 | 7.4 | 108.9 | 7.0 | 0.18 | 28.4 | 0.56 | 5.8% |
| zipf / baseline / none / 74 | 2000 | 58.0 | 107.6 | 7.7 | 171.6 | 7.1 | 0.19 | 36.4 | 0.72 | 0.0% |
| zipf / baseline / sure but alone / 74 | 2000 | 57.9 | 159.6 | 7.6 | 205.8 | 7.0 | 0.19 | 43.9 | 0.87 | 13.7% |
| zipf / baseline / judge unsure / 74 | 2000 | 57.5 | 107.3 | 7.8 | 204.0 | 7.0 | 0.18 | 36.1 | 0.72 | 7.3% |
| zipf / ours / none / 74 | 2000 | 57.0 | 71.9 | 7.8 | 156.9 | 7.0 | 0.18 | 33.7 | 0.67 | 0.0% |
| zipf / ours / sure but alone / 74 | 2000 | 58.4 | 161.0 | 8.0 | 155.0 | 7.0 | 0.19 | 44.6 | 0.88 | 13.8% |
| zipf / ours / judge unsure / 74 | 2000 | 57.5 | 74.4 | 7.9 | 157.4 | 7.1 | 0.19 | 33.9 | 0.67 | 7.6% |

## Accuracy in the live runs (judge scored one query at a time)

## bench

|  | unlimited |
| --- | --- |
| baseline + none | 51.4% (5.6%) j1.11 spot 0.0% |
| baseline + sure but alone | 30.3% (5.1%) j1.41 spot 21.7% |
| baseline + judge unsure | 40.9% (2.3%) j1.11 spot 14.7% |
| ours + none | 55.4% (3.7%) j0.99 spot 0.0% |
| ours + sure but alone | 32.8% (3.5%) j1.39 spot 22.8% |
| ours + judge unsure | 42.8% (1.2%) j0.99 spot 15.7% |

## zipf

|  | 15 entries (10%) | 37 entries (25%) | 74 entries (50%) |
| --- | --- | --- | --- |
| baseline + none | 42.4% (2.7%) j0.41 spot 0.0% | 54.4% (6.9%) j0.55 spot 0.0% | 71.2% (5.6%) j0.71 spot 0.0% |
| baseline + sure but alone | 33.0% (1.6%) j0.43 spot 10.8% | 45.2% (6.1%) j0.58 spot 9.9% | 58.8% (3.2%) j0.88 spot 13.6% |
| baseline + judge unsure | 41.1% (0.5%) j0.39 spot 4.1% | 52.3% (3.9%) j0.55 spot 4.8% | 63.8% (4.7%) j0.72 spot 7.5% |
| ours + none | 46.2% (0.4%) j0.38 spot 0.0% | 61.3% (0.9%) j0.56 spot 0.0% | 75.5% (2.2%) j0.67 spot 0.0% |
| ours + sure but alone | 34.3% (0.4%) j0.43 spot 11.9% | 48.1% (0.9%) j0.68 spot 13.2% | 61.9% (1.8%) j0.89 spot 13.8% |
| ours + judge unsure | 41.7% (0.0%) j0.39 spot 5.1% | 57.2% (0.1%) j0.56 spot 4.9% | 68.5% (0.5%) j0.67 spot 7.4% |
