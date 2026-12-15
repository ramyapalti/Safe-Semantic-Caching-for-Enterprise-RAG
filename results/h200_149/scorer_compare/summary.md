# Scorer comparison (configs/_run_h200_149.yaml)

Stream ceiling 67.6%, warm ceiling 98.7%. Cells: correct % / wrong %, shares of all queries. Held-out = threshold chosen on other families.

## stream, held-out

| scorer | cap 1% | cap 2% | cap 5% |
|---|---|---|---|
| cosine | 1.9 / 1.3 | 3.4 / 2.2 | 8.1 / 5.5 |
| cosine+slots | 13.5 / 1.7 | 15.7 / 2.8 | 25.0 / 5.5 |
| learned | 3.5 / 1.6 | 9.7 / 2.7 | 20.3 / 5.4 |
| learned+slots | 10.0 / 1.4 | 19.8 / 2.6 | 33.0 / 5.0 |

## stream, in-sample

| scorer | cap 1% | cap 2% | cap 5% |
|---|---|---|---|
| cosine | 1.1 / 0.7 | 3.0 / 1.7 | 7.9 / 4.9 |
| cosine+slots | 12.5 / 0.8 | 13.7 / 1.7 | 25.8 / 5.0 |
| learned | 1.7 / 0.9 | 9.2 / 1.8 | 21.5 / 5.0 |
| learned+slots | 9.9 / 1.0 | 20.1 / 1.9 | 33.0 / 4.8 |

## warm, held-out

| scorer | cap 1% | cap 2% | cap 5% |
|---|---|---|---|
| cosine | 1.3 / 0.9 | 2.4 / 2.2 | 7.6 / 5.4 |
| cosine+slots | 22.4 / 0.9 | 24.6 / 2.2 | 42.0 / 5.2 |
| learned | 4.6 / 1.5 | 15.0 / 2.8 | 35.0 / 4.8 |
| learned+slots | 11.7 / 1.1 | 24.8 / 2.0 | 54.3 / 5.2 |

## warm, in-sample

| scorer | cap 1% | cap 2% | cap 5% |
|---|---|---|---|
| cosine | 2.2 / 0.9 | 2.8 / 1.7 | 8.3 / 4.8 |
| cosine+slots | 23.7 / 0.9 | 25.7 / 2.0 | 42.8 / 5.0 |
| learned | 1.5 / 0.9 | 7.4 / 1.5 | 36.3 / 5.0 |
| learned+slots | 7.8 / 0.9 | 27.2 / 2.0 | 53.5 / 5.0 |
