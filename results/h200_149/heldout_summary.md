# Held-out judge results (policy chosen on half the families, scored on the other half)

200 random splits of 74 families. test_correct / test_wrong / judge_rate in % of test queries; lo95-hi95 = 5th to 95th percentile over splits; within_cap = share of splits whose test wrong-hit rate stayed under the cap (in %); delta_vs_ref = test_correct minus the fp16 reference on the same splits (percentage points) with its 5th-95th percentile; p_better = share of splits where it beat the reference.

| model                 | tag            |   cap |   test_correct |   lo95 |   hi95 |   test_wrong |   within_cap |   judge_rate |   delta_vs_ref |   delta_lo |   delta_hi |   p_better |
|:----------------------|:---------------|------:|---------------:|-------:|-------:|-------------:|-------------:|-------------:|---------------:|-----------:|-----------:|-----------:|
| -                     | scorer alone   |  0.01 |            2.5 |    0   |   11.3 |          1   |         53   |          0   |          nan   |      nan   |      nan   |     nan    |
| -                     | scorer alone   |  0.02 |            6.7 |    0.8 |   16.8 |          1.9 |         61   |          0   |          nan   |      nan   |      nan   |     nan    |
| -                     | scorer alone   |  0.05 |           16.6 |    8.3 |   25.7 |          4.1 |         76   |          0   |          nan   |      nan   |      nan   |     nan    |
| Qwen2.5-1.5B-Instruct | hf-none-fp16   |  0.01 |           15.1 |    9.5 |   21.7 |          1   |         48   |         75.3 |            0   |        0   |        0   |       0    |
| Qwen2.5-1.5B-Instruct | hf-none-fp16   |  0.02 |           21.4 |   13.6 |   29.1 |          2.1 |         43   |         74.9 |            0   |        0   |        0   |       0    |
| Qwen2.5-1.5B-Instruct | hf-none-fp16   |  0.05 |           31.6 |   25.6 |   37.1 |          5.2 |         44.5 |         70   |            0   |        0   |        0   |       0    |
| Qwen2.5-1.5B-Instruct | hf-int8-fp16   |  0.01 |           14.5 |    7.6 |   20.4 |          1   |         61.5 |         73.4 |           -0.6 |       -4.1 |        2.1 |       0.54 |
| Qwen2.5-1.5B-Instruct | hf-int8-fp16   |  0.02 |           19.1 |   13.9 |   27.1 |          1.9 |         73   |         75.7 |           -2.3 |       -8.7 |        1.4 |       0.4  |
| Qwen2.5-1.5B-Instruct | hf-int8-fp16   |  0.05 |           31   |   26.7 |   36.5 |          5   |         59.5 |         74.2 |           -0.5 |       -4.2 |        2.7 |       0.4  |
| Qwen2.5-1.5B-Instruct | hf-nf4-fp16    |  0.01 |            9.2 |    6.3 |   16.8 |          0.6 |         94   |         76   |           -5.9 |      -10.4 |       -1.6 |       0.03 |
| Qwen2.5-1.5B-Instruct | hf-nf4-fp16    |  0.02 |           15.2 |    6.5 |   22.5 |          1.9 |         45.5 |         74.8 |           -6.2 |      -13.4 |        1.7 |       0.1  |
| Qwen2.5-1.5B-Instruct | hf-nf4-fp16    |  0.05 |           27.2 |   20.3 |   32.3 |          5   |         59   |         73.4 |           -4.4 |       -8.4 |        0.1 |       0.06 |
| Qwen2.5-1.5B-Instruct | vllm-fp8-fp16  |  0.01 |           13.5 |    6.9 |   25.6 |          1.1 |         52.5 |         71.5 |           -1.6 |       -8.1 |        7.4 |       0.27 |
| Qwen2.5-1.5B-Instruct | vllm-fp8-fp16  |  0.02 |           21.9 |   12.4 |   28   |          2   |         50.5 |         74.4 |            0.5 |       -4.2 |        7.3 |       0.52 |
| Qwen2.5-1.5B-Instruct | vllm-fp8-fp16  |  0.05 |           30.6 |   25.1 |   35   |          5.1 |         46   |         72.7 |           -1   |       -3.7 |        2.7 |       0.28 |
| Qwen2.5-1.5B-Instruct | vllm-none-fp16 |  0.01 |           15   |    9.5 |   21.5 |          1   |         48   |         75.3 |           -0.1 |       -0.3 |        0   |       0    |
| Qwen2.5-1.5B-Instruct | vllm-none-fp16 |  0.02 |           21.4 |   13.6 |   29.1 |          2.1 |         44.5 |         74.6 |           -0   |       -0.4 |        0   |       0.03 |
| Qwen2.5-1.5B-Instruct | vllm-none-fp16 |  0.05 |           31.6 |   25.7 |   36.7 |          5.2 |         48   |         70.8 |           -0   |       -0.5 |        1.3 |       0.21 |
| Qwen2.5-3B-Instruct   | hf-none-fp16   |  0.01 |           21.4 |   17.2 |   24.9 |          0.9 |         69   |         77.1 |            0   |        0   |        0   |       0    |
| Qwen2.5-3B-Instruct   | hf-none-fp16   |  0.02 |           22.5 |   18.7 |   29.2 |          1.3 |         91   |         75.8 |            0   |        0   |        0   |       0    |
| Qwen2.5-3B-Instruct   | hf-none-fp16   |  0.05 |           27.4 |   22.1 |   31.7 |          3.5 |         87   |         61.4 |            0   |        0   |        0   |       0    |
| Qwen2.5-3B-Instruct   | hf-int8-fp16   |  0.01 |           21.6 |   15.6 |   26.8 |          1.1 |         58.5 |         74.8 |            0.2 |       -4.8 |        3.7 |       0.62 |
| Qwen2.5-3B-Instruct   | hf-int8-fp16   |  0.02 |           24.5 |   20.9 |   28.7 |          1.5 |         93.5 |         79.6 |            2   |        0.1 |        3.6 |       0.95 |
| Qwen2.5-3B-Instruct   | hf-int8-fp16   |  0.05 |           28.3 |   22.8 |   32.8 |          3.8 |         75   |         65.2 |            0.9 |       -1.2 |        2.4 |       0.86 |
| Qwen2.5-3B-Instruct   | hf-nf4-fp16    |  0.01 |           22.2 |   16   |   27.6 |          1.1 |         46   |         76.6 |            0.9 |       -2.9 |        4   |       0.64 |
| Qwen2.5-3B-Instruct   | hf-nf4-fp16    |  0.02 |           25.2 |   21.3 |   29.4 |          1.6 |         86   |         77.7 |            2.7 |        0.7 |        4.2 |       0.95 |
| Qwen2.5-3B-Instruct   | hf-nf4-fp16    |  0.05 |           28.9 |   23.9 |   33.7 |          3.9 |         74   |         64.1 |            1.4 |       -1.3 |        3.5 |       0.9  |
| Qwen2.5-3B-Instruct   | vllm-fp8-fp16  |  0.01 |           20.8 |   15.1 |   25.4 |          0.8 |         69.5 |         78.9 |           -0.6 |       -4.3 |        1.2 |       0.5  |
| Qwen2.5-3B-Instruct   | vllm-fp8-fp16  |  0.02 |           22.5 |   18.6 |   27.5 |          1.2 |         94   |         79.4 |            0   |       -0.7 |        0.9 |       0.58 |
| Qwen2.5-3B-Instruct   | vllm-fp8-fp16  |  0.05 |           27   |   21   |   31.5 |          3.5 |         87   |         64.6 |           -0.5 |       -2.3 |        0.4 |       0.14 |
| Qwen2.5-3B-Instruct   | vllm-none-fp16 |  0.01 |           21.3 |   17.2 |   24.9 |          0.9 |         69   |         77.1 |           -0   |       -0.1 |        0   |       0    |
| Qwen2.5-3B-Instruct   | vllm-none-fp16 |  0.02 |           22.5 |   18.7 |   29.2 |          1.3 |         91   |         75.8 |           -0   |        0   |        0   |       0    |
| Qwen2.5-3B-Instruct   | vllm-none-fp16 |  0.05 |           27.4 |   22.2 |   31.7 |          3.5 |         87   |         61.4 |            0   |        0   |        0   |       0.01 |
| Qwen3-0.6B            | hf-none-fp16   |  0.01 |            0   |    0   |    0   |          0   |        100   |          0   |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-none-fp16   |  0.02 |            0.3 |    0   |    0   |          0.1 |         98.5 |          1.1 |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-none-fp16   |  0.05 |           15.5 |    0   |   28.6 |          4.1 |         52.5 |         49.4 |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-int8-fp16   |  0.01 |            0   |    0   |    0   |          0   |        100   |          0   |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-int8-fp16   |  0.02 |            0   |    0   |    0   |          0   |        100   |          0   |           -0.3 |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-int8-fp16   |  0.05 |            0   |    0   |    0   |          0   |        100   |          0   |          -15.5 |      -28.6 |        0   |       0    |
| Qwen3-0.6B            | hf-nf4-fp16    |  0.01 |            0   |    0   |    0   |          0   |        100   |          0   |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-nf4-fp16    |  0.02 |            0   |    0   |    0   |          0   |        100   |          0   |           -0.3 |        0   |        0   |       0    |
| Qwen3-0.6B            | hf-nf4-fp16    |  0.05 |            0   |    0   |    0   |          0   |        100   |          0   |          -15.5 |      -28.6 |        0   |       0    |
| Qwen3-0.6B            | vllm-fp8-fp16  |  0.01 |            0.4 |    0   |    0   |          0.1 |         96   |          2.7 |            0.4 |        0   |        0   |       0.04 |
| Qwen3-0.6B            | vllm-fp8-fp16  |  0.02 |            5.1 |    0   |   11.6 |          1.4 |         51   |         34.9 |            4.8 |        0   |       11.6 |       0.48 |
| Qwen3-0.6B            | vllm-fp8-fp16  |  0.05 |           16   |    9   |   25.7 |          4.4 |         55.5 |         67.1 |            0.5 |      -11.7 |       23.5 |       0.49 |
| Qwen3-0.6B            | vllm-none-fp16 |  0.01 |            0   |    0   |    0   |          0   |        100   |          0   |            0   |        0   |        0   |       0    |
| Qwen3-0.6B            | vllm-none-fp16 |  0.02 |            0.4 |    0   |    0   |          0.1 |         98   |          1.5 |            0.1 |        0   |        0   |       0    |
| Qwen3-0.6B            | vllm-none-fp16 |  0.05 |           15.9 |    0   |   28.7 |          4.3 |         50.5 |         51.3 |            0.5 |       -1.1 |        6.3 |       0.09 |
