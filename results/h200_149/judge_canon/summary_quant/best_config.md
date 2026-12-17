Picked on all 311 queries (in-sample, optimistic); held-out = picked on other look-alike families. Scorer cosine+slots. correct/wrong = % of all queries.

| model | judge | cap | policy | picked settings | correct % (in-sample) | wrong % | judge calls/query | correct % (held-out) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct-AWQ | vllm-awq-fp16 | 2% | blend | a=0.4, thr=0.50 | 53.4 | 1.9 | 2.46 | 53.7 |
| Qwen2.5-3B-Instruct-AWQ | vllm-awq-fp16 | 2% | band | lo=0.73, hi=0.84, tau=0.05, K=3 | 52.7 | 1.9 | 0.50 | 52.1 |
| Qwen2.5-3B-Instruct-AWQ | vllm-awq-fp16 | 5% | blend | a=0.6, thr=0.31 | 72.3 | 4.8 | 2.46 | 73.0 |
| Qwen2.5-3B-Instruct-AWQ | vllm-awq-fp16 | 5% | band | lo=0.73, hi=0.78, tau=0.05, K=1 | 70.4 | 4.8 | 0.14 | 70.4 |
| Qwen2.5-3B-Instruct-GPTQ-Int4 | vllm-gptq-fp16 | 2% | blend | a=0.1, thr=0.76 | 48.6 | 1.9 | 2.46 | 49.8 |
| Qwen2.5-3B-Instruct-GPTQ-Int4 | vllm-gptq-fp16 | 2% | band | lo=0.75, hi=0.84, tau=0.05, K=1 | 49.8 | 1.9 | 0.34 | 49.5 |
| Qwen2.5-3B-Instruct-GPTQ-Int4 | vllm-gptq-fp16 | 5% | blend | a=0.1, thr=0.71 | 65.9 | 3.2 | 2.46 | 68.5 |
| Qwen2.5-3B-Instruct-GPTQ-Int4 | vllm-gptq-fp16 | 5% | band | lo=0.75, hi=0.78, tau=0.05, K=1 | 68.8 | 4.8 | 0.10 | 68.8 |
| Qwen2.5-3B-Instruct-GPTQ-Int8 | vllm-gptq-fp16 | 2% | blend | a=0.75, thr=0.21 | 58.8 | 1.9 | 2.46 | 61.7 |
| Qwen2.5-3B-Instruct-GPTQ-Int8 | vllm-gptq-fp16 | 2% | band | lo=0.73, hi=0.84, tau=0.30, K=1 | 55.0 | 1.9 | 0.39 | 54.3 |
| Qwen2.5-3B-Instruct-GPTQ-Int8 | vllm-gptq-fp16 | 5% | blend | a=0.6, thr=0.29 | 80.7 | 4.5 | 2.46 | 79.4 |
| Qwen2.5-3B-Instruct-GPTQ-Int8 | vllm-gptq-fp16 | 5% | band | lo=0.73, hi=0.78, tau=0.05, K=1 | 71.1 | 4.8 | 0.14 | 71.4 |
| Qwen3-4B-AWQ | vllm-awq-fp16 | 2% | blend | a=0.4, thr=0.50 | 63.0 | 1.9 | 2.46 | 58.8 |
| Qwen3-4B-AWQ | vllm-awq-fp16 | 2% | band | lo=0.66, hi=0.88, tau=0.05, K=3 | 54.7 | 1.9 | 0.95 | 55.6 |
| Qwen3-4B-AWQ | vllm-awq-fp16 | 5% | blend | a=0.25, thr=0.57 | 78.8 | 4.5 | 2.46 | 77.8 |
| Qwen3-4B-AWQ | vllm-awq-fp16 | 5% | band | lo=0.66, hi=0.78, tau=0.05, K=3 | 73.3 | 4.8 | 0.29 | 73.6 |
| Qwen3-8B-AWQ | vllm-awq-fp16 | 2% | blend | a=0.75, thr=0.19 | 83.9 | 1.9 | 2.46 | 83.6 |
| Qwen3-8B-AWQ | vllm-awq-fp16 | 2% | band | lo=0.52, hi=0.91, tau=0.05, K=3 | 77.5 | 1.6 | 1.60 | 77.2 |
| Qwen3-8B-AWQ | vllm-awq-fp16 | 5% | blend | a=0.4, thr=0.39 | 89.4 | 4.8 | 2.46 | 88.4 |
| Qwen3-8B-AWQ | vllm-awq-fp16 | 5% | band | lo=0.52, hi=0.79, tau=0.05, K=3 | 80.4 | 3.2 | 0.56 | 80.1 |
