| Set / parses | Method | Median error (m) | ≤100 m | ≤150 m | ≤500 m |
|---|---|---|---|---|---|
| challenge/gold | Unwan fusion | 116.9 | 0.47 | 0.57 | 0.83 |
| challenge/gold | district centre | 1772.5 | 0.01 | 0.01 | 0.05 |
| challenge/gold | best landmark | 296.8 | 0.09 | 0.18 | 0.65 |
| challenge/crf | Unwan fusion | 137.1 | 0.43 | 0.54 | 0.81 |
| challenge/crf | district centre | 1794.3 | 0.01 | 0.01 | 0.05 |
| challenge/crf | best landmark | 310.5 | 0.08 | 0.16 | 0.62 |
| challenge/bilstm_crf | Unwan fusion | 121.2 | 0.46 | 0.57 | 0.84 |
| challenge/bilstm_crf | district centre | 1772.5 | 0.01 | 0.01 | 0.05 |
| challenge/bilstm_crf | best landmark | 308.3 | 0.09 | 0.18 | 0.63 |
| test/gold | Unwan fusion | 257.6 | 0.28 | 0.35 | 0.64 |
| test/gold | district centre | 2243.0 | 0.00 | 0.01 | 0.04 |
| test/gold | best landmark | 339.2 | 0.10 | 0.16 | 0.54 |
| test/crf | Unwan fusion | 264.1 | 0.28 | 0.35 | 0.64 |
| test/crf | district centre | 2251.6 | 0.00 | 0.01 | 0.04 |
| test/crf | best landmark | 340.8 | 0.10 | 0.16 | 0.54 |
| test/bilstm_crf | Unwan fusion | 265.5 | 0.28 | 0.35 | 0.64 |
| test/bilstm_crf | district centre | 2275.7 | 0.00 | 0.01 | 0.04 |
| test/bilstm_crf | best landmark | 342.0 | 0.10 | 0.16 | 0.54 |

| Set | ECE | truth inside 80% radius | asked | ≤150 m: before → 1 question → 2 questions |
|---|---|---|---|---|
| challenge/crf | 0.097 | 0.86 | 67% | 0.54 → 0.61 → 0.62 |
| test/crf | 0.033 | 0.86 | 75% | 0.35 → 0.39 → 0.42 |
