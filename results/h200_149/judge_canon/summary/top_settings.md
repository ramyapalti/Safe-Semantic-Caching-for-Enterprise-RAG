Held-out, cosine+slots scorer + judge (best setting picked per cap on training families, from blend and band). GPU: NVIDIA H200. TTFT = batch-1 judge call p50; added/query = judge calls per query x TTFT (sequential calls).

| cap | model rank | rank | model | judge setting | policy picked | correct % | wrong % | judge calls/query | TTFT ms | batch-5 ms | added ms/query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2% | 1 | 1 | Qwen3-8B | vLLM fp8 | blend | 86.5 | 1.9 | 2.46 | 9 | 17 | 23 |
| 2% | 1 | 2 | Qwen3-8B | HF fp16 | blend | 85.9 | 1.9 | 2.46 | 21 | 65 | 52 |
| 2% | 1 | 3 | Qwen3-8B | HF int8 | blend | 84.2 | 1.9 | 2.46 | 120 | 165 | 296 |
| 2% | 2 | 1 | Qwen3-4B | HF nf4 | blend | 75.9 | 1.9 | 2.46 | 40 | 74 | 100 |
| 2% | 2 | 2 | Qwen3-4B | vLLM fp8 | blend | 75.9 | 1.9 | 2.46 | 8 | 16 | 20 |
| 2% | 2 | 3 | Qwen3-4B | HF fp16 | blend | 75.6 | 1.9 | 2.46 | 21 | 56 | 51 |
| 5% | 1 | 1 | Qwen3-8B | vLLM fp8 | blend | 89.7 | 5.1 | 2.46 | 9 | 17 | 23 |
| 5% | 1 | 2 | Qwen3-8B | HF fp16 | blend | 88.7 | 5.8 | 2.46 | 21 | 65 | 52 |
| 5% | 1 | 3 | Qwen3-8B | HF int8 | blend | 88.7 | 5.8 | 2.46 | 120 | 165 | 296 |
| 5% | 2 | 1 | Qwen3-4B | HF fp16 | blend | 83.3 | 4.5 | 2.46 | 21 | 56 | 51 |
| 5% | 2 | 2 | Qwen3-4B | HF int8 | blend | 83.3 | 5.1 | 2.46 | 125 | 165 | 308 |
| 5% | 2 | 3 | Qwen3-4B | vLLM fp16 | blend | 83.3 | 4.5 | 2.46 | 7 | 16 | 18 |

## Analysis (generated)

- **2% cap, model #1 (Qwen3-8B):** best is vLLM fp8 at 86.5% correct; the top 3 settings span 2.3 points = 7.0 of 311 queries. Fastest of them: vLLM fp8 at TTFT 9 ms (86.5% correct), 1.0x faster than the most accurate.
- **2% cap, model #2 (Qwen3-4B):** best is HF nf4 at 75.9% correct; the top 3 settings span 0.3 points = 1.0 of 311 queries (within noise). Fastest of them: vLLM fp8 at TTFT 8 ms (75.9% correct), 5.1x faster than the most accurate.
- **5% cap, model #1 (Qwen3-8B):** best is vLLM fp8 at 89.7% correct; the top 3 settings span 1.0 points = 3.0 of 311 queries (within noise). Fastest of them: vLLM fp8 at TTFT 9 ms (89.7% correct), 1.0x faster than the most accurate. Held-out wrong rate is above the cap for: vLLM fp8 (5.1%), HF fp16 (5.8%), HF int8 (5.8%).
- **5% cap, model #2 (Qwen3-4B):** best is HF fp16 at 83.3% correct; the top 3 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM fp16 at TTFT 7 ms (83.3% correct), 2.8x faster than the most accurate. Held-out wrong rate is above the cap for: HF int8 (5.1%).

Differences below about 3 points (about 9 queries of 311) are within noise; read the rankings as groups. Latency is from the run files on NVIDIA H200 and is not comparable across GPUs.
