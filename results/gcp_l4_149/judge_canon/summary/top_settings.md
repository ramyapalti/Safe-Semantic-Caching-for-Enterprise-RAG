Held-out, cosine+slots scorer + judge (best setting picked per cap on training families, from blend and band). GPU: NVIDIA L4. TTFT = batch-1 judge call p50; added/query = judge calls per query x TTFT (sequential calls).

| cap | model rank | rank | model | judge setting | policy picked | correct % | wrong % | judge calls/query | TTFT ms | batch-5 ms | added ms/query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2% | 1 | 1 | Qwen3-4B | HF nf4 | blend | 75.9 | 1.9 | 2.46 | 117 | 243 | 289 |
| 2% | 1 | 2 | Qwen3-4B | HF fp16 | blend | 75.6 | 1.9 | 2.46 | 63 | 229 | 154 |
| 2% | 1 | 3 | Qwen3-4B | HF int8 | blend | 75.6 | 2.9 | 2.46 | 256 | 297 | 631 |
| 2% | 2 | 1 | Qwen2.5-3B-Instruct | HF int8 | blend | 61.7 | 2.3 | 2.46 | 238 | 285 | 587 |
| 2% | 2 | 2 | Qwen2.5-3B-Instruct | vLLM fp16 | blend | 60.1 | 2.3 | 2.46 | 35 | 73 | 86 |
| 2% | 2 | 3 | Qwen2.5-3B-Instruct | vLLM fp8 | blend | 60.1 | 2.3 | 2.46 | 24 | 51 | 59 |
| 5% | 1 | 1 | Qwen3-4B | HF int8 | blend | 83.6 | 6.1 | 2.46 | 256 | 297 | 631 |
| 5% | 1 | 2 | Qwen3-4B | HF fp16 | blend | 83.3 | 4.5 | 2.46 | 63 | 229 | 154 |
| 5% | 1 | 3 | Qwen3-4B | vLLM fp16 | blend | 83.3 | 4.5 | 2.46 | 51 | 93 | 126 |
| 5% | 2 | 1 | Qwen2.5-3B-Instruct | HF fp16 | blend | 80.1 | 4.8 | 2.46 | 48 | 161 | 118 |
| 5% | 2 | 2 | Qwen2.5-3B-Instruct | vLLM fp16 | blend | 80.1 | 4.8 | 2.46 | 35 | 73 | 86 |
| 5% | 2 | 3 | Qwen2.5-3B-Instruct | HF int8 | blend | 79.7 | 4.8 | 2.46 | 238 | 285 | 587 |

## Analysis (generated)

- **2% cap, model #1 (Qwen3-4B):** best is HF nf4 at 75.9% correct; the top 3 settings span 0.3 points = 1.0 of 311 queries (within noise). Fastest of them: HF fp16 at TTFT 63 ms (75.6% correct), 1.9x faster than the most accurate. Held-out wrong rate is above the cap for: HF int8 (2.9%).
- **2% cap, model #2 (Qwen2.5-3B-Instruct):** best is HF int8 at 61.7% correct; the top 3 settings span 1.6 points = 5.0 of 311 queries. Fastest of them: vLLM fp8 at TTFT 24 ms (60.1% correct), 9.9x faster than the most accurate. Held-out wrong rate is above the cap for: HF int8 (2.3%), vLLM fp16 (2.3%), vLLM fp8 (2.3%).
- **5% cap, model #1 (Qwen3-4B):** best is HF int8 at 83.6% correct; the top 3 settings span 0.3 points = 1.0 of 311 queries (within noise). Fastest of them: vLLM fp16 at TTFT 51 ms (83.3% correct), 5.0x faster than the most accurate. Held-out wrong rate is above the cap for: HF int8 (6.1%).
- **5% cap, model #2 (Qwen2.5-3B-Instruct):** best is HF fp16 at 80.1% correct; the top 3 settings span 0.3 points = 1.0 of 311 queries (within noise). Fastest of them: vLLM fp16 at TTFT 35 ms (80.1% correct), 1.4x faster than the most accurate.

Differences below about 3 points (about 9 queries of 311) are within noise; read the rankings as groups. Latency is from the run files on NVIDIA L4 and is not comparable across GPUs.
