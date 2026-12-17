# Diagnostic runs (warm cache, cosine + slots + judge)

| model    | setup        | verifier   |   correct_at_cap |   cv_correct |   cv_wrong |   auroc |   upper_bound |
|:---------|:-------------|:-----------|-----------------:|-------------:|-----------:|--------:|--------------:|
| -        | cosine       | -          |            0.07  |      nan     |    nan     | nan     |         0.987 |
| -        | cosine+slots | -          |            0.404 |      nan     |    nan     | nan     |         0.987 |
| Qwen3-4B | hf-int8      | judge      |            0.876 |        0.87  |      0.056 |   0.942 |         0.987 |
| Qwen3-4B | hf-int8      | judge_a    |            0.82  |        0.815 |      0.056 |   0.923 |         0.987 |
| Qwen3-4B | hf-int8      | judge_min  |            0.878 |        0.867 |      0.059 |   0.954 |         0.987 |
| Qwen3-4B | hf-nf4       | judge      |            0.852 |        0.844 |      0.054 |   0.94  |         0.987 |
| Qwen3-4B | hf-nf4       | judge_a    |            0.811 |        0.804 |      0.056 |   0.93  |         0.987 |
| Qwen3-4B | hf-nf4       | judge_min  |            0.861 |        0.839 |      0.054 |   0.95  |         0.987 |
| Qwen3-4B | hf-none      | judge      |            0.867 |        0.854 |      0.054 |   0.944 |         0.987 |
| Qwen3-4B | hf-none      | judge_a    |            0.835 |        0.828 |      0.056 |   0.925 |         0.987 |
| Qwen3-4B | hf-none      | judge_min  |            0.883 |        0.878 |      0.046 |   0.956 |         0.987 |
| Qwen3-4B | vllm-fp8     | judge      |            0.867 |        0.861 |      0.054 |   0.941 |         0.987 |
| Qwen3-4B | vllm-fp8     | judge_a    |            0.837 |        0.82  |      0.052 |   0.919 |         0.987 |
| Qwen3-4B | vllm-fp8     | judge_min  |            0.876 |        0.874 |      0.052 |   0.952 |         0.987 |
| Qwen3-4B | vllm-none    | judge      |            0.867 |        0.846 |      0.054 |   0.944 |         0.987 |
| Qwen3-4B | vllm-none    | judge_a    |            0.835 |        0.828 |      0.056 |   0.932 |         0.987 |
| Qwen3-4B | vllm-none    | judge_min  |            0.883 |        0.876 |      0.048 |   0.956 |         0.987 |
