| judge | model | a | policy | 1% cap correct (wrong) | 2% cap correct (wrong) | 5% cap correct (wrong) |
|---|---|---|---|---|---|---|
| vllm-none-fp16 | Qwen3-1.7B | 0.25 | blend, no floor | 42.8 (1.3) | 56.6 (2.3) | 74.6 (4.8) |
| vllm-none-fp16 | Qwen3-1.7B | 0.25 | blend + floor (picked) | 42.8 (1.3) | 56.6 (2.3) | 74.6 (4.8) |
| vllm-none-fp16 | Qwen3-1.7B | 0.5 | blend, no floor | 30.5 (1.0) | 47.6 (2.3) | 71.4 (4.2) |
| vllm-none-fp16 | Qwen3-1.7B | 0.5 | blend + floor (picked) | 30.5 (1.0) | 47.6 (2.3) | 71.4 (4.2) |
| vllm-none-fp16 | Qwen3-1.7B | picked | blend, no floor | 42.8 (1.3) | 59.5 (2.6) | 77.2 (4.8) |
| vllm-none-fp16 | Qwen3-1.7B | picked | blend + floor (picked) | 42.8 (1.3) | 59.5 (2.6) | 77.2 (4.8) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | 0.25 | blend, no floor | 43.1 (1.0) | 55.0 (2.3) | 78.5 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | 0.25 | blend + floor (picked) | 43.1 (1.0) | 55.0 (2.3) | 78.5 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | 0.5 | blend, no floor | 47.3 (1.3) | 62.1 (2.3) | 77.8 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | 0.5 | blend + floor (picked) | 47.3 (1.3) | 62.1 (2.3) | 77.8 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | picked | blend, no floor | 50.8 (1.3) | 61.7 (2.3) | 79.7 (4.5) |
| vllm-none-fp16 | Qwen2.5-3B-Instruct | picked | blend + floor (picked) | 50.8 (1.3) | 61.7 (2.3) | 79.7 (4.5) |
| vllm-none-fp16 | Qwen3-4B | 0.25 | blend, no floor | 55.6 (1.3) | 73.6 (1.6) | 83.3 (4.5) |
| vllm-none-fp16 | Qwen3-4B | 0.25 | blend + floor (picked) | 55.6 (1.3) | 73.6 (1.6) | 83.3 (4.5) |
| vllm-none-fp16 | Qwen3-4B | 0.5 | blend, no floor | 54.3 (1.3) | 71.1 (1.6) | 82.0 (4.5) |
| vllm-none-fp16 | Qwen3-4B | 0.5 | blend + floor (picked) | 54.3 (1.3) | 71.1 (1.6) | 82.0 (4.5) |
| vllm-none-fp16 | Qwen3-4B | picked | blend, no floor | 56.9 (1.3) | 73.3 (1.6) | 83.3 (4.5) |
| vllm-none-fp16 | Qwen3-4B | picked | blend + floor (picked) | 56.9 (1.3) | 73.3 (1.6) | 83.3 (4.5) |
| vllm-fp8-fp16 | Qwen3-1.7B | 0.25 | blend, no floor | 29.6 (1.3) | 50.8 (2.3) | 71.4 (4.8) |
| vllm-fp8-fp16 | Qwen3-1.7B | 0.25 | blend + floor (picked) | 29.6 (1.3) | 50.8 (2.3) | 71.4 (4.8) |
| vllm-fp8-fp16 | Qwen3-1.7B | 0.5 | blend, no floor | 21.5 (1.6) | 43.7 (2.3) | 69.5 (4.5) |
| vllm-fp8-fp16 | Qwen3-1.7B | 0.5 | blend + floor (picked) | 21.5 (1.6) | 43.7 (2.3) | 69.5 (4.5) |
| vllm-fp8-fp16 | Qwen3-1.7B | picked | blend, no floor | 34.4 (1.3) | 57.2 (2.3) | 71.7 (5.1) |
| vllm-fp8-fp16 | Qwen3-1.7B | picked | blend + floor (picked) | 34.4 (1.3) | 57.2 (2.3) | 71.7 (5.1) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | 0.25 | blend, no floor | 44.1 (1.0) | 54.7 (2.3) | 78.8 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | 0.25 | blend + floor (picked) | 44.1 (1.0) | 54.7 (2.3) | 78.8 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | 0.5 | blend, no floor | 45.0 (1.0) | 55.0 (2.3) | 77.2 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | 0.5 | blend + floor (picked) | 45.0 (1.0) | 55.0 (2.3) | 77.2 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | picked | blend, no floor | 49.5 (1.6) | 60.1 (2.6) | 78.5 (4.5) |
| vllm-fp8-fp16 | Qwen2.5-3B-Instruct | picked | blend + floor (picked) | 49.5 (1.6) | 60.1 (2.6) | 78.5 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | 0.25 | blend, no floor | 51.8 (1.3) | 72.7 (1.9) | 81.7 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | 0.25 | blend + floor (picked) | 53.4 (1.3) | 72.7 (1.9) | 81.7 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | 0.5 | blend, no floor | 54.3 (1.3) | 71.1 (1.6) | 82.3 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | 0.5 | blend + floor (picked) | 54.3 (1.3) | 71.1 (1.6) | 82.3 (4.5) |
| vllm-fp8-fp16 | Qwen3-4B | picked | blend, no floor | 55.3 (1.6) | 72.7 (1.9) | 83.0 (5.8) |
| vllm-fp8-fp16 | Qwen3-4B | picked | blend + floor (picked) | 55.0 (1.6) | 72.7 (1.9) | 83.0 (5.8) |
