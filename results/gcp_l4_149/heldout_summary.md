# Held-out judge results (policy chosen on half the families, scored on the other half)

200 random splits of 74 families. test_correct / test_wrong / judge_rate in % of test queries; lo95-hi95 = 5th to 95th percentile over splits; within_cap = share of splits whose test wrong-hit rate stayed under the cap (in %); delta_vs_ref = test_correct minus the fp16 reference on the same splits (percentage points) with its 5th-95th percentile; p_better = share of splits where it beat the reference.

| model                 | tag            |   cap |   test_correct |   lo95 |   hi95 |   test_wrong |   within_cap |   judge_rate |   delta_vs_ref |   delta_lo |   delta_hi |   p_better |
|:----------------------|:---------------|------:|---------------:|-------:|-------:|-------------:|-------------:|-------------:|---------------:|-----------:|-----------:|-----------:|
| -                     | scorer alone   |  0.01 |            2.5 |    0   |   11.3 |          1   |         53   |          0   |          nan   |      nan   |      nan   |     nan    |
| -                     | scorer alone   |  0.02 |            6.7 |    0.8 |   16.8 |          1.9 |         61   |          0   |          nan   |      nan   |      nan   |     nan    |
| -                     | scorer alone   |  0.05 |           16.6 |    8.3 |   25.7 |          4.1 |         76   |          0   |          nan   |      nan   |      nan   |     nan    |
| Qwen2.5-1.5B-Instruct | hf-none-fp16   |  0.01 |           15.2 |    9.4 |   21.7 |          1   |         48   |         75.3 |            0   |        0   |        0   |       0    |
| Qwen2.5-1.5B-Instruct | hf-none-fp16   |  0.02 |           21.3 |   13.7 |   29.1 |          2.1 |         44   |         75.2 |            0   |        0   |        0   |       0    |
| Qwen2.5-1.5B-Instruct | hf-none-fp16   |  0.05 |           31.6 |   25.6 |   37   |          5.2 |         44.5 |         70.1 |            0   |        0   |        0   |       0    |
| Qwen2.5-1.5B-Instruct | hf-int8-fp16   |  0.01 |           16.4 |   10.3 |   21.9 |          0.9 |         52.5 |         75.1 |            1.2 |       -3.2 |        5.9 |       0.88 |
| Qwen2.5-1.5B-Instruct | hf-int8-fp16   |  0.02 |           20.9 |   14.8 |   27.7 |          1.9 |         55   |         75.7 |           -0.5 |       -3.8 |        2.7 |       0.55 |
| Qwen2.5-1.5B-Instruct | hf-int8-fp16   |  0.05 |           29.8 |   24.3 |   37.2 |          5.4 |         50.5 |         70.2 |           -1.8 |       -5.2 |        1.7 |       0.2  |
| Qwen2.5-1.5B-Instruct | hf-nf4-fp16    |  0.01 |            9.3 |    6.4 |   16.7 |          0.6 |         94   |         76.1 |           -5.9 |      -10.4 |       -1.4 |       0.02 |
| Qwen2.5-1.5B-Instruct | hf-nf4-fp16    |  0.02 |           15.3 |    6.5 |   22.5 |          1.9 |         45.5 |         74.6 |           -6   |      -12.1 |        1.6 |       0.11 |
| Qwen2.5-1.5B-Instruct | hf-nf4-fp16    |  0.05 |           27.1 |   20.3 |   32.2 |          5.1 |         53.5 |         72.6 |           -4.5 |       -8.5 |        0   |       0.04 |
| Qwen2.5-1.5B-Instruct | vllm-fp8-fp16  |  0.01 |           13.3 |    8.4 |   18.5 |          0.9 |         51   |         74   |           -1.9 |       -6.8 |        3   |       0.12 |
| Qwen2.5-1.5B-Instruct | vllm-fp8-fp16  |  0.02 |           18   |   11.7 |   26.2 |          2   |         57.5 |         74.1 |           -3.4 |       -7.5 |        0.1 |       0.06 |
| Qwen2.5-1.5B-Instruct | vllm-fp8-fp16  |  0.05 |           28.8 |   23   |   35.4 |          5.2 |         47   |         71.3 |           -2.8 |       -6.7 |        0.6 |       0.09 |
| Qwen2.5-1.5B-Instruct | vllm-none-fp16 |  0.01 |           15.3 |    9.5 |   22   |          1.1 |         48   |         75.1 |            0.1 |       -0.3 |        0.3 |       0.26 |
| Qwen2.5-1.5B-Instruct | vllm-none-fp16 |  0.02 |           21.7 |   14.1 |   29.1 |          2.1 |         44   |         75.4 |            0.4 |       -0.3 |        3.8 |       0.4  |
| Qwen2.5-1.5B-Instruct | vllm-none-fp16 |  0.05 |           31.6 |   25.7 |   37   |          5.2 |         44.5 |         70.2 |           -0   |       -0.2 |        0.1 |       0.14 |
| Qwen3-0.6B            | hf-none-fp16   |  0.01 |            0   |    0   |    0   |          0   |        100   |          0   |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-none-fp16   |  0.02 |            0.6 |    0   |    0   |          0.2 |         97.5 |          1.8 |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-none-fp16   |  0.05 |           16.2 |    0   |   29   |          4.3 |         51   |         50.5 |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-int8-fp16   |  0.01 |            0   |    0   |    0   |          0   |        100   |          0   |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-int8-fp16   |  0.02 |            0   |    0   |    0   |          0   |        100   |          0   |           -0.6 |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-int8-fp16   |  0.05 |            0   |    0   |    0   |          0   |        100   |          0   |          -16.2 |      -29   |        0   |       0    |
| Qwen3-0.6B            | hf-nf4-fp16    |  0.01 |            0   |    0   |    0   |          0   |        100   |          0   |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-nf4-fp16    |  0.02 |            0   |    0   |    0   |          0   |        100   |          0   |           -0.6 |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-nf4-fp16    |  0.05 |            0   |    0   |    0   |          0   |        100   |          0   |          -16.2 |      -29   |        0   |       0    |
| Qwen3-0.6B            | vllm-fp8-fp16  |  0.01 |            0   |    0   |    0   |          0   |        100   |          0   |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | vllm-fp8-fp16  |  0.02 |            0.5 |    0   |    0   |          0.2 |         97   |          2   |           -0.1 |        0   |        0   |       0.02 |
| Qwen3-0.6B            | vllm-fp8-fp16  |  0.05 |           15.7 |    0   |   26.6 |          4.7 |         56   |         59.8 |           -0.5 |       -6.6 |       16   |       0.18 |
| Qwen3-0.6B            | vllm-none-fp16 |  0.01 |            0   |    0   |    0   |          0   |        100   |          0   |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | vllm-none-fp16 |  0.02 |            0.4 |    0   |    0   |          0.1 |         98   |          1.5 |           -0.1 |        0   |        0   |       0    |
| Qwen3-0.6B            | vllm-none-fp16 |  0.05 |           16.5 |    0   |   28.9 |          4.4 |         51.5 |         53.8 |            0.2 |       -1.3 |        1   |       0.12 |
| Qwen2.5-3B-Instruct   | hf-none-fp16   |  0.01 |           21.3 |   16.9 |   24.9 |          0.9 |         69   |         77.1 |            0   |        0   |        0   |       0    |
| Qwen2.5-3B-Instruct   | hf-none-fp16   |  0.02 |           22.5 |   18.7 |   29.2 |          1.3 |         91   |         75.8 |            0   |        0   |        0   |       0    |
| Qwen2.5-3B-Instruct   | hf-none-fp16   |  0.05 |           27.4 |   22.2 |   31.7 |          3.5 |         87   |         61.4 |            0   |        0   |        0   |       0    |
| Qwen2.5-3B-Instruct   | hf-int8-fp16   |  0.01 |           22.4 |   17.7 |   26.9 |          1   |         55   |         75.3 |            1.1 |       -2.2 |        3.4 |       0.73 |
| Qwen2.5-3B-Instruct   | hf-int8-fp16   |  0.02 |           24.5 |   21.1 |   29.2 |          1.3 |         92.5 |         79.8 |            2   |        0.3 |        3.4 |       0.97 |
| Qwen2.5-3B-Instruct   | hf-int8-fp16   |  0.05 |           28.7 |   23.8 |   33.1 |          3.6 |         83   |         65   |            1.2 |       -0.7 |        2.7 |       0.9  |
| Qwen2.5-3B-Instruct   | hf-nf4-fp16    |  0.01 |           22.2 |   15.9 |   27.6 |          1.1 |         46   |         76.6 |            0.9 |       -2.9 |        4   |       0.66 |
| Qwen2.5-3B-Instruct   | hf-nf4-fp16    |  0.02 |           25.2 |   21.3 |   29.4 |          1.6 |         86   |         77.7 |            2.7 |        0.7 |        4.2 |       0.95 |
| Qwen2.5-3B-Instruct   | hf-nf4-fp16    |  0.05 |           28.9 |   23.9 |   33.7 |          3.9 |         74   |         64.2 |            1.4 |       -1.3 |        3.5 |       0.9  |
| Qwen2.5-3B-Instruct   | vllm-fp8-fp16  |  0.01 |           22.3 |   18.5 |   25.7 |          0.8 |         83.5 |         79.7 |            1   |       -0.3 |        3.1 |       0.84 |
| Qwen2.5-3B-Instruct   | vllm-fp8-fp16  |  0.02 |           23   |   19.1 |   28.7 |          1.2 |         91   |         78   |            0.5 |       -0.5 |        1.4 |       0.79 |
| Qwen2.5-3B-Instruct   | vllm-fp8-fp16  |  0.05 |           27.4 |   22.3 |   31.7 |          3.4 |         89   |         63.8 |           -0.1 |       -1.1 |        1   |       0.43 |
| Qwen2.5-3B-Instruct   | vllm-none-fp16 |  0.01 |           21.2 |   16.9 |   24.8 |          0.9 |         69   |         77.2 |           -0.1 |       -0.2 |        0   |       0    |
| Qwen2.5-3B-Instruct   | vllm-none-fp16 |  0.02 |           22.4 |   18.6 |   29.2 |          1.3 |         91   |         75.8 |           -0.1 |       -0.2 |        0   |       0    |
| Qwen2.5-3B-Instruct   | vllm-none-fp16 |  0.05 |           27.4 |   22.1 |   31.7 |          3.5 |         87   |         61.4 |           -0.1 |       -0.2 |        0   |       0    |
