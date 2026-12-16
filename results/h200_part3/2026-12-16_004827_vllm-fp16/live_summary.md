# Part 3 live latency (2026-12-16_004827_vllm-fp16, NVIDIA H200)

SafeCache time per query, measured on this GPU, one query at a time. RAG is not included: a miss and a spot-checked query also pay the deployment's RAG time. exact = word-for-word repeat (text lookup, no model).

|  | queries | semantic hit p50 ms | semantic hit p95 ms | miss overhead p50 ms | miss overhead p95 ms | embed p50 ms | search p50 ms | judge ms / query | judge calls / query | spot-checked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bench / baseline / none / unlimited | 1380 | 29.2 | 52.7 | 7.7 | 113.5 | 6.5 | 0.17 | 25.0 | 1.11 | 0.0% |
| bench / baseline / sure but alone / unlimited | 1380 | 31.2 | 76.9 | 7.7 | 114.6 | 6.5 | 0.17 | 31.2 | 1.38 | 22.0% |
| bench / baseline / judge unsure / unlimited | 1380 | 29.6 | 54.0 | 7.7 | 116.0 | 6.7 | 0.17 | 25.2 | 1.11 | 15.1% |
| bench / ours / none / unlimited | 1380 | 29.2 | 50.9 | 7.8 | 76.0 | 6.6 | 0.17 | 22.3 | 0.99 | 0.0% |
| bench / ours / sure but alone / unlimited | 1380 | 32.0 | 76.4 | 7.7 | 73.5 | 6.5 | 0.17 | 30.9 | 1.39 | 23.2% |
| bench / ours / judge unsure / unlimited | 1380 | 28.9 | 50.3 | 7.4 | 74.0 | 6.5 | 0.17 | 22.2 | 0.99 | 15.4% |
| zipf / baseline / none / 15 | 2000 | 28.7 | 36.3 | 6.8 | 30.0 | 6.5 | 0.17 | 9.2 | 0.41 | 0.0% |
| zipf / baseline / sure but alone / 15 | 2000 | 28.9 | 50.9 | 6.7 | 30.0 | 6.5 | 0.17 | 9.6 | 0.43 | 10.5% |
| zipf / baseline / judge unsure / 15 | 2000 | 29.3 | 37.1 | 6.8 | 30.5 | 6.5 | 0.17 | 8.9 | 0.39 | 3.4% |
| zipf / ours / none / 15 | 2000 | 28.7 | 34.2 | 6.7 | 30.0 | 6.4 | 0.17 | 8.7 | 0.38 | 0.0% |
| zipf / ours / sure but alone / 15 | 2000 | 28.9 | 51.5 | 6.6 | 29.7 | 6.4 | 0.16 | 9.7 | 0.43 | 11.4% |
| zipf / ours / judge unsure / 15 | 2000 | 28.6 | 33.9 | 6.7 | 29.6 | 6.4 | 0.17 | 8.7 | 0.38 | 4.3% |
| zipf / baseline / none / 37 | 2000 | 28.8 | 36.7 | 6.9 | 51.5 | 6.5 | 0.17 | 12.5 | 0.55 | 0.0% |
| zipf / baseline / sure but alone / 37 | 2000 | 29.1 | 51.0 | 6.8 | 53.2 | 6.5 | 0.17 | 13.0 | 0.58 | 10.2% |
| zipf / baseline / judge unsure / 37 | 2000 | 28.9 | 35.7 | 6.8 | 51.4 | 6.4 | 0.16 | 12.3 | 0.55 | 5.0% |
| zipf / ours / none / 37 | 2000 | 29.0 | 34.4 | 6.8 | 51.9 | 6.5 | 0.17 | 12.5 | 0.56 | 0.0% |
| zipf / ours / sure but alone / 37 | 2000 | 29.2 | 73.3 | 6.7 | 51.7 | 6.4 | 0.17 | 15.0 | 0.68 | 12.8% |
| zipf / ours / judge unsure / 37 | 2000 | 28.6 | 33.2 | 6.9 | 50.7 | 6.5 | 0.17 | 12.4 | 0.56 | 5.7% |
| zipf / baseline / none / 74 | 2000 | 28.8 | 50.4 | 7.3 | 79.2 | 6.5 | 0.16 | 16.0 | 0.71 | 0.0% |
| zipf / baseline / sure but alone / 74 | 2000 | 29.3 | 73.8 | 7.3 | 94.6 | 6.5 | 0.17 | 19.4 | 0.86 | 13.8% |
| zipf / baseline / judge unsure / 74 | 2000 | 28.9 | 50.4 | 7.3 | 93.3 | 6.5 | 0.17 | 16.0 | 0.72 | 7.3% |
| zipf / ours / none / 74 | 2000 | 29.1 | 39.7 | 7.6 | 73.1 | 6.6 | 0.17 | 15.0 | 0.67 | 0.0% |
| zipf / ours / sure but alone / 74 | 2000 | 30.0 | 76.1 | 7.5 | 72.6 | 6.6 | 0.17 | 20.2 | 0.89 | 14.1% |
| zipf / ours / judge unsure / 74 | 2000 | 29.3 | 41.1 | 7.9 | 74.3 | 6.6 | 0.17 | 15.3 | 0.67 | 7.6% |

## Accuracy in the live runs (judge scored one query at a time)

## bench

|  | unlimited |
| --- | --- |
| baseline + none | 51.8% (5.6%) j1.11 spot 0.0% |
| baseline + sure but alone | 30.4% (5.1%) j1.41 spot 22.0% |
| baseline + judge unsure | 40.9% (2.2%) j1.11 spot 15.1% |
| ours + none | 55.4% (3.6%) j0.99 spot 0.0% |
| ours + sure but alone | 32.5% (3.4%) j1.40 spot 23.2% |
| ours + judge unsure | 43.0% (1.1%) j0.99 spot 15.4% |

## zipf

|  | 15 entries (10%) | 37 entries (25%) | 74 entries (50%) |
| --- | --- | --- | --- |
| baseline + none | 42.1% (2.7%) j0.41 spot 0.0% | 54.1% (6.8%) j0.55 spot 0.0% | 70.9% (5.6%) j0.71 spot 0.0% |
| baseline + sure but alone | 32.7% (1.6%) j0.43 spot 10.8% | 44.9% (5.9%) j0.58 spot 9.9% | 58.6% (3.2%) j0.88 spot 13.8% |
| baseline + judge unsure | 40.9% (0.5%) j0.39 spot 3.9% | 52.2% (3.9%) j0.55 spot 4.4% | 63.8% (4.8%) j0.72 spot 7.3% |
| ours + none | 46.2% (0.4%) j0.38 spot 0.0% | 61.3% (0.9%) j0.56 spot 0.0% | 75.7% (2.0%) j0.67 spot 0.0% |
| ours + sure but alone | 34.3% (0.4%) j0.43 spot 11.9% | 48.0% (0.9%) j0.68 spot 13.2% | 61.6% (1.7%) j0.90 spot 14.2% |
| ours + judge unsure | 41.7% (0.1%) j0.39 spot 5.1% | 57.2% (0.1%) j0.56 spot 4.9% | 68.4% (0.5%) j0.67 spot 7.4% |
