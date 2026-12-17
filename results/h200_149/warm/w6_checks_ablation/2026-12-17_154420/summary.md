# Warm-cache ablation (2026-12-17_154420)

460 queries, cap = wrong hits / all queries, cosine floor for the judge 0.6, top-5. Upper bound 98.7%. Cells: cross-validated correct (wrong), thresholds chosen on 4/5 of the families.

## Cap 1%

|  | none |
| --- | --- |
| none | 1.3% (0.9%) |
| none + scorer | 5.2% (1.3%) |
| slots | 20.9% (0.9%) |
| slots + scorer | 20.4% (1.3%) |
| fam_oracle | 63.5% (1.1%) |
| fam_oracle + scorer | 77.4% (1.3%) |
| fam_auto | 2.4% (1.7%) |
| fam_auto + scorer | 8.7% (1.1%) |
| slots+fam_oracle | 63.7% (1.3%) |
| slots+fam_oracle + scorer | 77.0% (1.3%) |
| slots+fam_auto | 20.6% (0.9%) |
| slots+fam_auto + scorer | 25.9% (1.7%) |

## Cap 2%

|  | none |
| --- | --- |
| none | 2.4% (2.2%) |
| none + scorer | 17.2% (4.6%) |
| slots | 24.6% (2.2%) |
| slots + scorer | 30.6% (2.2%) |
| fam_oracle | 80.7% (2.2%) |
| fam_oracle + scorer | 83.3% (2.6%) |
| fam_auto | 3.5% (1.7%) |
| fam_auto + scorer | 22.8% (4.6%) |
| slots+fam_oracle | 80.7% (2.2%) |
| slots+fam_oracle + scorer | 83.9% (1.5%) |
| slots+fam_auto | 23.9% (2.0%) |
| slots+fam_auto + scorer | 38.7% (2.0%) |

## Cap 5%

|  | none |
| --- | --- |
| none | 7.4% (5.0%) |
| none + scorer | 26.7% (5.0%) |
| slots | 40.9% (5.0%) |
| slots + scorer | 53.5% (5.4%) |
| fam_oracle | 91.1% (5.2%) |
| fam_oracle + scorer | 90.9% (5.9%) |
| fam_auto | 11.5% (5.4%) |
| fam_auto + scorer | 37.0% (4.8%) |
| slots+fam_oracle | 90.6% (5.0%) |
| slots+fam_oracle + scorer | 91.5% (4.8%) |
| slots+fam_auto | 49.8% (5.0%) |
| slots+fam_auto + scorer | 59.8% (5.4%) |
