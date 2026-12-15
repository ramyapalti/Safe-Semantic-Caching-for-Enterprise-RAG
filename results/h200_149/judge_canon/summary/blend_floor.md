| judge | model | a | policy | 1% cap correct (wrong) | 2% cap correct (wrong) | 5% cap correct (wrong) |
|---|---|---|---|---|---|---|
| vllm-none-fp16 | Qwen3-1.7B | 0.25 | blend, no floor | 42.8 (1.3) | 56.6 (2.3) | 74.6 (4.8) |
| vllm-none-fp16 | Qwen3-1.7B | 0.25 | blend + floor (picked) | 42.8 (1.3) | 56.6 (2.3) | 74.6 (4.8) |
| vllm-none-fp16 | Qwen3-1.7B | 0.5 | blend, no floor | 30.5 (1.0) | 47.6 (2.3) | 71.4 (4.2) |
| vllm-none-fp16 | Qwen3-1.7B | 0.5 | blend + floor (picked) | 30.5 (1.0) | 47.6 (2.3) | 71.4 (4.2) |
| vllm-none-fp16 | Qwen3-1.7B | picked | blend, no floor | 42.8 (1.3) | 59.5 (2.6) | 76.8 (4.8) |
| vllm-none-fp16 | Qwen3-1.7B | picked | blend + floor (picked) | 42.8 (1.3) | 59.5 (2.6) | 76.8 (4.8) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | 0.25 | blend, no floor | 43.1 (1.0) | 55.0 (2.3) | 78.8 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | 0.25 | blend + floor (picked) | 43.1 (1.0) | 55.0 (2.3) | 78.8 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | 0.5 | blend, no floor | 47.6 (1.3) | 62.1 (2.3) | 77.8 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | 0.5 | blend + floor (picked) | 47.6 (1.3) | 62.1 (2.3) | 77.8 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | picked | blend, no floor | 51.1 (1.3) | 61.1 (2.3) | 79.7 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | picked | blend + floor (picked) | 51.1 (1.3) | 61.1 (2.3) | 79.7 (4.5) |
| vllm-none-fp16 | Qwen3-4B | 0.25 | blend, no floor | 55.3 (1.3) | 73.6 (1.6) | 83.3 (4.5) |
| vllm-none-fp16 | Qwen3-4B | 0.25 | blend + floor (picked) | 55.3 (1.3) | 73.6 (1.6) | 83.3 (4.5) |
| vllm-none-fp16 | Qwen3-4B | 0.5 | blend, no floor | 54.7 (1.3) | 71.1 (1.6) | 82.0 (4.5) |
| vllm-none-fp16 | Qwen3-4B | 0.5 | blend + floor (picked) | 54.7 (1.3) | 71.1 (1.6) | 82.0 (4.5) |
| vllm-none-fp16 | Qwen3-4B | picked | blend, no floor | 56.9 (1.3) | 73.3 (1.6) | 83.3 (4.5) |
| vllm-none-fp16 | Qwen3-4B | picked | blend + floor (picked) | 56.9 (1.3) | 73.3 (1.6) | 83.3 (4.5) |
| vllm-fp8-fp16 | Qwen3-1.7B | 0.25 | blend, no floor | 27.7 (1.3) | 48.6 (2.3) | 71.1 (4.8) |
| vllm-fp8-fp16 | Qwen3-1.7B | 0.25 | blend + floor (picked) | 27.7 (1.3) | 48.6 (2.3) | 71.1 (4.8) |
| vllm-fp8-fp16 | Qwen3-1.7B | 0.5 | blend, no floor | 25.7 (1.0) | 50.5 (2.3) | 69.5 (4.2) |
| vllm-fp8-fp16 | Qwen3-1.7B | 0.5 | blend + floor (picked) | 25.7 (1.0) | 50.5 (2.3) | 69.5 (4.2) |
| vllm-fp8-fp16 | Qwen3-1.7B | picked | blend, no floor | 33.1 (1.3) | 51.8 (2.3) | 71.7 (4.8) |
| vllm-fp8-fp16 | Qwen3-1.7B | picked | blend + floor (picked) | 33.1 (1.3) | 51.8 (2.3) | 71.7 (4.8) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | 0.25 | blend, no floor | 47.6 (1.0) | 58.2 (1.9) | 79.7 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | 0.25 | blend + floor (picked) | 47.6 (1.0) | 58.2 (1.9) | 79.7 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | 0.5 | blend, no floor | 47.6 (1.3) | 61.7 (2.3) | 77.8 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | 0.5 | blend + floor (picked) | 47.6 (1.3) | 61.7 (2.3) | 77.8 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | picked | blend, no floor | 48.9 (1.3) | 62.4 (2.3) | 79.7 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | picked | blend + floor (picked) | 48.9 (1.3) | 62.4 (2.3) | 79.7 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | 0.25 | blend, no floor | 50.5 (1.6) | 73.6 (1.6) | 83.3 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | 0.25 | blend + floor (picked) | 50.5 (1.6) | 73.6 (1.6) | 83.3 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | 0.5 | blend, no floor | 48.9 (1.6) | 70.7 (1.6) | 82.0 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | 0.5 | blend + floor (picked) | 48.9 (1.6) | 70.7 (1.6) | 82.0 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | picked | blend, no floor | 53.7 (1.6) | 73.3 (1.6) | 83.0 (5.5) |
| vllm-fp8-fp16 | Qwen3-4B | picked | blend + floor (picked) | 53.7 (1.6) | 73.3 (1.6) | 83.0 (5.5) |
| vllm-fp8-fp16 | Qwen3-8B | 0.25 | blend, no floor | 82.6 (1.3) | 86.5 (1.9) | 89.4 (5.1) |
| vllm-fp8-fp16 | Qwen3-8B | 0.25 | blend + floor (picked) | 82.6 (1.3) | 86.5 (1.9) | 89.4 (5.1) |
| vllm-fp8-fp16 | Qwen3-8B | 0.5 | blend, no floor | 83.0 (1.0) | 84.9 (1.6) | 89.4 (5.1) |
| vllm-fp8-fp16 | Qwen3-8B | 0.5 | blend + floor (picked) | 83.0 (1.0) | 84.9 (1.6) | 89.4 (5.1) |
| vllm-fp8-fp16 | Qwen3-8B | picked | blend, no floor | 82.6 (1.3) | 86.2 (1.9) | 89.7 (5.1) |
| vllm-fp8-fp16 | Qwen3-8B | picked | blend + floor (picked) | 82.6 (1.3) | 86.2 (1.9) | 89.7 (5.1) |
