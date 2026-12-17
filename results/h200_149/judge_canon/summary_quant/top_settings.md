Held-out, cosine+slots scorer + judge (best setting picked per cap on training families, from blend and band). GPU: NVIDIA H200. TTFT = batch-1 judge call p50; added/query = judge calls per query x TTFT (sequential calls).

| cap | model rank | rank | model | judge setting | policy picked | correct % | wrong % | judge calls/query | TTFT ms | batch-5 ms | added ms/query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2% | 1 | 1 | Qwen3-8B-AWQ | vLLM AWQ | blend | 84.6 | 1.6 | 2.46 | 12 | 19 | 29 |
| 2% | 2 | 1 | Qwen2.5-3B-Instruct-GPTQ-Int8 | vLLM GPTQ | blend | 60.5 | 2.3 | 2.46 | 7 | 16 | 18 |
| 5% | 1 | 1 | Qwen3-8B-AWQ | vLLM AWQ | blend | 88.4 | 5.1 | 2.46 | 12 | 19 | 29 |
| 5% | 2 | 1 | Qwen2.5-3B-Instruct-GPTQ-Int8 | vLLM GPTQ | blend | 80.1 | 4.8 | 2.46 | 7 | 16 | 18 |

## Analysis (generated)

- **2% cap, model #1 (Qwen3-8B-AWQ):** best is vLLM AWQ at 84.6% correct; the top 1 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM AWQ at TTFT 12 ms (84.6% correct), 1.0x faster than the most accurate.
- **2% cap, model #2 (Qwen2.5-3B-Instruct-GPTQ-Int8):** best is vLLM GPTQ at 60.5% correct; the top 1 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM GPTQ at TTFT 7 ms (60.5% correct), 1.0x faster than the most accurate. Held-out wrong rate is above the cap for: vLLM GPTQ (2.3%).
- **5% cap, model #1 (Qwen3-8B-AWQ):** best is vLLM AWQ at 88.4% correct; the top 1 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM AWQ at TTFT 12 ms (88.4% correct), 1.0x faster than the most accurate. Held-out wrong rate is above the cap for: vLLM AWQ (5.1%).
- **5% cap, model #2 (Qwen2.5-3B-Instruct-GPTQ-Int8):** best is vLLM GPTQ at 80.1% correct; the top 1 settings span 0.0 points = 0.0 of 311 queries (within noise). Fastest of them: vLLM GPTQ at TTFT 7 ms (80.1% correct), 1.0x faster than the most accurate.

Differences below about 3 points (about 9 queries of 311) are within noise; read the rankings as groups. Latency is from the run files on NVIDIA H200 and is not comparable across GPUs.
