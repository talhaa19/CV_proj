# AdaMM Evaluation Summary

Checkpoint SHA-256: `735e807c3339084d5a8b4cbf4b53efe1cc0c4c03b127093fba61782bd0d7cb5d`
Validation patients: 8 (never the held-out test set)

| Condition | n present modalities | NET Dice | ED Dice | ET Dice | mean latency (s) |
|---|---|---|---|---|---|
| missing_T1Gd_T2_FLAIR | 1.0 | 0.000 | 0.030 | 0.000 | 27.52 |
| missing_T1_T2_FLAIR | 1.0 | 0.000 | 0.070 | 0.117 | 27.70 |
| missing_T2_FLAIR | 2.0 | 0.000 | 0.105 | 0.118 | 28.13 |
| missing_T1_T1Gd_FLAIR | 1.0 | 0.000 | 0.163 | 0.000 | 29.53 |
| missing_T1Gd_FLAIR | 2.0 | 0.000 | 0.182 | 0.000 | 30.12 |
| missing_T1_FLAIR | 2.0 | 0.000 | 0.174 | 0.149 | 29.88 |
| missing_FLAIR | 3.0 | 0.000 | 0.189 | 0.188 | 30.07 |
| missing_T1_T1Gd_T2 | 1.0 | 0.000 | 0.265 | 0.000 | 29.29 |
| missing_T1Gd_T2 | 2.0 | 0.000 | 0.291 | 0.000 | 30.33 |
| missing_T1_T2 | 2.0 | 0.000 | 0.263 | 0.215 | 29.04 |
| missing_T2 | 3.0 | 0.000 | 0.251 | 0.220 | 28.64 |
| missing_T1_T1Gd | 2.0 | 0.000 | 0.265 | 0.000 | 30.86 |
| missing_T1Gd | 3.0 | 0.000 | 0.261 | 0.000 | 29.65 |
| missing_T1 | 3.0 | 0.000 | 0.283 | 0.207 | 30.01 |
| complete | 4.0 | 0.000 | 0.269 | 0.212 | 30.31 |
