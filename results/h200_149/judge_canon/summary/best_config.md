Picked on all 311 queries (in-sample, optimistic); held-out = picked on other look-alike families. Scorer cosine+slots. correct/wrong = % of all queries.

| model | judge | cap | policy | picked settings | correct % (in-sample) | wrong % | judge calls/query | correct % (held-out) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | hf-none-fp16 | 2% | blend | a=0.1, thr=0.84 | 47.9 | 1.9 | 2.46 | 47.6 |
| Qwen3-0.6B | hf-none-fp16 | 2% | band | lo=0.83, hi=0.88, tau=0.84, K=1 | 47.3 | 1.9 | 0.19 | 48.6 |
| Qwen3-0.6B | hf-none-fp16 | 5% | blend | a=0.1, thr=0.79 | 66.6 | 4.5 | 2.46 | 68.5 |
| Qwen3-0.6B | hf-none-fp16 | 5% | band | lo=0.52, hi=0.79, tau=0.89, K=3 | 72.3 | 4.8 | 0.56 | 73.3 |
| Qwen3-0.6B | hf-int8-fp16 | 2% | blend | a=0.1, thr=0.84 | 50.2 | 1.9 | 2.46 | 49.2 |
| Qwen3-0.6B | hf-int8-fp16 | 2% | band | lo=0.80, hi=0.91, tau=0.89, K=1 | 54.3 | 1.9 | 0.43 | 55.0 |
| Qwen3-0.6B | hf-int8-fp16 | 5% | blend | a=0.1, thr=0.79 | 68.5 | 4.5 | 2.46 | 70.4 |
| Qwen3-0.6B | hf-int8-fp16 | 5% | band | lo=0.76, hi=0.80, tau=0.05, K=3 | 72.7 | 4.8 | 0.16 | 72.3 |
| Qwen3-0.6B | hf-nf4-fp16 | 2% | blend | a=0.1, thr=0.82 | 55.3 | 1.9 | 2.46 | 51.8 |
| Qwen3-0.6B | hf-nf4-fp16 | 2% | band | lo=0.80, hi=0.91, tau=0.89, K=1 | 53.7 | 1.9 | 0.43 | 52.4 |
| Qwen3-0.6B | hf-nf4-fp16 | 5% | blend | a=0.6, thr=0.86 | 70.4 | 4.8 | 2.46 | 70.4 |
| Qwen3-0.6B | hf-nf4-fp16 | 5% | band | lo=0.52, hi=0.79, tau=0.94, K=1 | 71.1 | 4.2 | 0.29 | 70.1 |
| Qwen3-0.6B | vllm-none-fp16 | 2% | blend | a=0.1, thr=0.84 | 47.9 | 1.9 | 2.46 | 47.9 |
| Qwen3-0.6B | vllm-none-fp16 | 2% | band | lo=0.83, hi=0.88, tau=0.84, K=1 | 47.3 | 1.9 | 0.19 | 48.6 |
| Qwen3-0.6B | vllm-none-fp16 | 5% | blend | a=0.5, thr=0.82 | 67.5 | 4.8 | 2.46 | 71.1 |
| Qwen3-0.6B | vllm-none-fp16 | 5% | band | lo=0.52, hi=0.79, tau=0.89, K=3 | 72.3 | 4.8 | 0.56 | 73.0 |
| Qwen3-0.6B | vllm-fp8-fp16 | 2% | blend | a=0.1, thr=0.82 | 52.1 | 1.9 | 2.46 | 50.8 |
| Qwen3-0.6B | vllm-fp8-fp16 | 2% | band | lo=0.80, hi=0.91, tau=0.74, K=1 | 56.6 | 1.9 | 0.43 | 57.6 |
| Qwen3-0.6B | vllm-fp8-fp16 | 5% | blend | a=0.25, thr=0.77 | 73.6 | 4.8 | 2.46 | 72.3 |
| Qwen3-0.6B | vllm-fp8-fp16 | 5% | band | lo=0.76, hi=0.84, tau=0.05, K=3 | 72.7 | 4.8 | 0.33 | 71.4 |
| Qwen3-1.7B | hf-none-fp16 | 2% | blend | a=0.1, thr=0.73 | 62.7 | 1.9 | 2.46 | 59.2 |
| Qwen3-1.7B | hf-none-fp16 | 2% | band | lo=0.52, hi=0.85, tau=0.05, K=1 | 53.4 | 1.9 | 0.53 | 51.4 |
| Qwen3-1.7B | hf-none-fp16 | 5% | blend | a=0.1, thr=0.68 | 77.8 | 4.8 | 2.46 | 76.5 |
| Qwen3-1.7B | hf-none-fp16 | 5% | band | lo=0.52, hi=0.78, tau=0.05, K=1 | 72.7 | 4.8 | 0.24 | 72.7 |
| Qwen3-1.7B | hf-int8-fp16 | 2% | blend | a=0.4, thr=0.50 | 55.6 | 1.9 | 2.46 | 51.4 |
| Qwen3-1.7B | hf-int8-fp16 | 2% | band | lo=0.52, hi=0.85, tau=0.05, K=1 | 51.8 | 1.9 | 0.53 | 51.4 |
| Qwen3-1.7B | hf-int8-fp16 | 5% | blend | a=0.1, thr=0.69 | 72.3 | 4.8 | 2.46 | 73.3 |
| Qwen3-1.7B | hf-int8-fp16 | 5% | band | lo=0.52, hi=0.78, tau=0.05, K=1 | 71.4 | 4.8 | 0.24 | 71.4 |
| Qwen3-1.7B | hf-nf4-fp16 | 2% | blend | a=0.25, thr=0.66 | 51.8 | 1.9 | 2.46 | 52.7 |
| Qwen3-1.7B | hf-nf4-fp16 | 2% | band | lo=0.66, hi=0.85, tau=0.84, K=1 | 52.1 | 1.9 | 0.48 | 53.7 |
| Qwen3-1.7B | hf-nf4-fp16 | 5% | blend | a=0.25, thr=0.57 | 78.8 | 4.8 | 2.46 | 78.1 |
| Qwen3-1.7B | hf-nf4-fp16 | 5% | band | lo=0.52, hi=0.79, tau=0.05, K=3 | 72.7 | 3.9 | 0.56 | 72.7 |
| Qwen3-1.7B | vllm-none-fp16 | 2% | blend | a=0.1, thr=0.73 | 62.7 | 1.9 | 2.46 | 59.5 |
| Qwen3-1.7B | vllm-none-fp16 | 2% | band | lo=0.52, hi=0.85, tau=0.05, K=1 | 53.4 | 1.9 | 0.53 | 51.4 |
| Qwen3-1.7B | vllm-none-fp16 | 5% | blend | a=0.1, thr=0.68 | 77.8 | 4.8 | 2.46 | 76.8 |
| Qwen3-1.7B | vllm-none-fp16 | 5% | band | lo=0.52, hi=0.78, tau=0.05, K=1 | 72.7 | 4.8 | 0.24 | 72.7 |
| Qwen3-1.7B | vllm-fp8-fp16 | 2% | blend | a=0.4, thr=0.50 | 53.1 | 1.9 | 2.46 | 51.8 |
| Qwen3-1.7B | vllm-fp8-fp16 | 2% | band | lo=0.52, hi=0.85, tau=0.05, K=1 | 49.5 | 1.9 | 0.53 | 50.8 |
| Qwen3-1.7B | vllm-fp8-fp16 | 5% | blend | a=0.5, thr=0.39 | 71.7 | 4.5 | 2.46 | 71.7 |
| Qwen3-1.7B | vllm-fp8-fp16 | 5% | band | lo=0.52, hi=0.78, tau=0.05, K=1 | 71.1 | 4.8 | 0.24 | 71.1 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | 2% | blend | a=0.75, thr=0.21 | 58.8 | 1.9 | 2.46 | 61.1 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | 2% | band | lo=0.73, hi=0.85, tau=0.05, K=1 | 54.7 | 1.9 | 0.43 | 54.0 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | 5% | blend | a=0.6, thr=0.29 | 80.7 | 4.5 | 2.46 | 79.7 |
| Qwen2.5-3B-Instruct | hf-none-fp16 | 5% | band | lo=0.73, hi=0.78, tau=0.05, K=1 | 71.1 | 4.8 | 0.14 | 71.4 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | 2% | blend | a=0.1, thr=0.74 | 57.6 | 1.9 | 2.46 | 58.8 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | 2% | band | lo=0.73, hi=0.85, tau=0.10, K=1 | 53.7 | 1.9 | 0.43 | 52.7 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | 5% | blend | a=0.6, thr=0.29 | 80.4 | 4.8 | 2.46 | 78.1 |
| Qwen2.5-3B-Instruct | hf-int8-fp16 | 5% | band | lo=0.73, hi=0.78, tau=0.05, K=1 | 71.1 | 4.8 | 0.14 | 71.4 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | 2% | blend | a=0.25, thr=0.63 | 55.6 | 1.9 | 2.46 | 59.5 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | 2% | band | lo=0.80, hi=0.84, tau=0.45, K=1 | 49.8 | 1.9 | 0.14 | 51.8 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | 5% | blend | a=0.25, thr=0.55 | 80.4 | 4.8 | 2.46 | 79.4 |
| Qwen2.5-3B-Instruct | hf-nf4-fp16 | 5% | band | lo=0.73, hi=0.78, tau=0.05, K=1 | 71.1 | 4.8 | 0.14 | 71.4 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | 2% | blend | a=0.75, thr=0.21 | 58.8 | 1.9 | 2.46 | 61.1 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | 2% | band | lo=0.73, hi=0.85, tau=0.05, K=1 | 54.7 | 1.9 | 0.43 | 54.0 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | 5% | blend | a=0.6, thr=0.29 | 80.7 | 4.5 | 2.46 | 79.7 |
| Qwen2.5-3B-Instruct | vllm-none-fp16 | 5% | band | lo=0.73, hi=0.78, tau=0.05, K=1 | 71.1 | 4.8 | 0.14 | 71.4 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 2% | blend | a=0.25, thr=0.61 | 60.5 | 1.9 | 2.46 | 62.4 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 2% | band | lo=0.73, hi=0.84, tau=0.20, K=1 | 54.7 | 1.9 | 0.39 | 55.0 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 5% | blend | a=0.25, thr=0.55 | 80.7 | 4.5 | 2.46 | 79.7 |
| Qwen2.5-3B-Instruct | vllm-fp8-fp16 | 5% | band | lo=0.73, hi=0.78, tau=0.05, K=1 | 71.1 | 4.8 | 0.14 | 71.4 |
| Qwen3-4B | hf-none-fp16 | 2% | blend | a=0.1, thr=0.71 | 74.0 | 1.6 | 2.46 | 73.3 |
| Qwen3-4B | hf-none-fp16 | 2% | band | lo=0.52, hi=0.88, tau=0.05, K=3 | 61.4 | 1.9 | 1.30 | 60.5 |
| Qwen3-4B | hf-none-fp16 | 5% | blend | a=0.4, thr=0.44 | 82.6 | 4.8 | 2.46 | 83.3 |
| Qwen3-4B | hf-none-fp16 | 5% | band | lo=0.52, hi=0.78, tau=0.05, K=3 | 74.0 | 4.8 | 0.45 | 74.0 |
| Qwen3-4B | hf-int8-fp16 | 2% | blend | a=0.25, thr=0.60 | 73.3 | 1.9 | 2.46 | 72.0 |
| Qwen3-4B | hf-int8-fp16 | 2% | band | lo=0.66, hi=0.91, tau=0.05, K=3 | 59.8 | 1.3 | 1.22 | 60.1 |
| Qwen3-4B | hf-int8-fp16 | 5% | blend | a=0.4, thr=0.44 | 82.3 | 4.8 | 2.46 | 83.3 |
| Qwen3-4B | hf-int8-fp16 | 5% | band | lo=0.66, hi=0.78, tau=0.05, K=3 | 73.6 | 4.8 | 0.29 | 74.0 |
| Qwen3-4B | hf-nf4-fp16 | 2% | blend | a=0.25, thr=0.60 | 73.6 | 1.6 | 2.46 | 72.7 |
| Qwen3-4B | hf-nf4-fp16 | 2% | band | lo=0.52, hi=0.91, tau=0.05, K=3 | 58.8 | 1.6 | 1.60 | 60.1 |
| Qwen3-4B | hf-nf4-fp16 | 5% | blend | a=0.6, thr=0.29 | 82.6 | 4.2 | 2.46 | 83.3 |
| Qwen3-4B | hf-nf4-fp16 | 5% | band | lo=0.52, hi=0.78, tau=0.05, K=1 | 74.6 | 4.8 | 0.24 | 74.9 |
| Qwen3-4B | vllm-none-fp16 | 2% | blend | a=0.1, thr=0.71 | 74.0 | 1.6 | 2.46 | 73.3 |
| Qwen3-4B | vllm-none-fp16 | 2% | band | lo=0.52, hi=0.88, tau=0.05, K=3 | 61.4 | 1.9 | 1.30 | 60.5 |
| Qwen3-4B | vllm-none-fp16 | 5% | blend | a=0.4, thr=0.44 | 82.6 | 4.8 | 2.46 | 83.3 |
| Qwen3-4B | vllm-none-fp16 | 5% | band | lo=0.52, hi=0.78, tau=0.05, K=3 | 74.0 | 4.8 | 0.45 | 74.0 |
| Qwen3-4B | vllm-fp8-fp16 | 2% | blend | a=0.1, thr=0.71 | 74.0 | 1.6 | 2.46 | 73.3 |
| Qwen3-4B | vllm-fp8-fp16 | 2% | band | lo=0.52, hi=0.91, tau=0.05, K=3 | 59.5 | 1.0 | 1.60 | 60.1 |
| Qwen3-4B | vllm-fp8-fp16 | 5% | blend | a=0.4, thr=0.44 | 82.6 | 4.8 | 2.46 | 83.0 |
| Qwen3-4B | vllm-fp8-fp16 | 5% | band | lo=0.52, hi=0.78, tau=0.05, K=3 | 74.0 | 4.8 | 0.45 | 74.0 |
| Qwen3-8B | hf-none-fp16 | 2% | blend | a=0.4, thr=0.45 | 85.2 | 1.6 | 2.46 | 84.9 |
| Qwen3-8B | hf-none-fp16 | 2% | band | lo=0.52, hi=0.85, tau=0.05, K=3 | 75.2 | 1.9 | 1.06 | 74.9 |
| Qwen3-8B | hf-none-fp16 | 5% | blend | a=0.5, thr=0.32 | 89.4 | 4.8 | 2.46 | 88.7 |
| Qwen3-8B | hf-none-fp16 | 5% | band | lo=0.52, hi=0.79, tau=0.05, K=3 | 78.8 | 3.2 | 0.56 | 79.1 |
| Qwen3-8B | hf-int8-fp16 | 2% | blend | a=0.4, thr=0.45 | 83.6 | 1.9 | 2.46 | 83.6 |
| Qwen3-8B | hf-int8-fp16 | 2% | band | lo=0.52, hi=0.85, tau=0.05, K=3 | 72.3 | 1.9 | 1.06 | 71.4 |
| Qwen3-8B | hf-int8-fp16 | 5% | blend | a=0.9, thr=0.07 | 89.4 | 3.5 | 2.46 | 88.4 |
| Qwen3-8B | hf-int8-fp16 | 5% | band | lo=0.52, hi=0.79, tau=0.05, K=3 | 76.8 | 3.2 | 0.56 | 76.8 |
| Qwen3-8B | hf-nf4-fp16 | 2% | blend | a=0.4, thr=0.45 | 83.6 | 1.9 | 2.46 | 83.0 |
| Qwen3-8B | hf-nf4-fp16 | 2% | band | lo=0.52, hi=0.85, tau=0.05, K=3 | 73.6 | 1.9 | 1.06 | 73.0 |
| Qwen3-8B | hf-nf4-fp16 | 5% | blend | a=0.6, thr=0.26 | 89.1 | 4.8 | 2.46 | 88.1 |
| Qwen3-8B | hf-nf4-fp16 | 5% | band | lo=0.52, hi=0.79, tau=0.05, K=3 | 78.5 | 3.2 | 0.56 | 78.5 |
| Qwen3-8B | vllm-fp8-fp16 | 2% | blend | a=0.4, thr=0.45 | 85.9 | 1.6 | 2.46 | 86.2 |
| Qwen3-8B | vllm-fp8-fp16 | 2% | band | lo=0.52, hi=0.88, tau=0.05, K=3 | 76.8 | 1.6 | 1.30 | 76.5 |
| Qwen3-8B | vllm-fp8-fp16 | 5% | blend | a=0.25, thr=0.48 | 89.7 | 4.5 | 2.46 | 89.7 |
| Qwen3-8B | vllm-fp8-fp16 | 5% | band | lo=0.52, hi=0.79, tau=0.05, K=3 | 80.1 | 3.2 | 0.56 | 80.4 |
