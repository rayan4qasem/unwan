| Set / parses | Method | Median error (m) | ≤100 m | ≤150 m | ≤500 m |
|---|---|---|---|---|---|
| challenge/gold | Unwan fusion | 112.2 | 0.48 | 0.58 | 0.86 |
| challenge/gold | district centre | 1772.5 | 0.01 | 0.01 | 0.05 |
| challenge/gold | best landmark | 294.5 | 0.09 | 0.18 | 0.68 |
| challenge/crf | Unwan fusion | 136.0 | 0.42 | 0.54 | 0.82 |
| challenge/crf | district centre | 1802.7 | 0.01 | 0.01 | 0.04 |
| challenge/crf | best landmark | 303.8 | 0.09 | 0.18 | 0.66 |
| challenge/bilstm_crf | Unwan fusion | 133.4 | 0.45 | 0.57 | 0.85 |
| challenge/bilstm_crf | district centre | 1772.5 | 0.01 | 0.01 | 0.05 |
| challenge/bilstm_crf | best landmark | 307.2 | 0.08 | 0.16 | 0.65 |
| test/gold | Unwan fusion | 289.2 | 0.26 | 0.33 | 0.61 |
| test/gold | district centre | 2673.6 | 0.00 | 0.00 | 0.04 |
| test/gold | best landmark | 336.4 | 0.09 | 0.17 | 0.55 |
| test/crf | Unwan fusion | 289.7 | 0.26 | 0.34 | 0.61 |
| test/crf | district centre | 2714.8 | 0.00 | 0.00 | 0.04 |
| test/crf | best landmark | 338.4 | 0.09 | 0.17 | 0.54 |
| test/bilstm_crf | Unwan fusion | 293.8 | 0.26 | 0.33 | 0.61 |
| test/bilstm_crf | district centre | 2672.5 | 0.00 | 0.00 | 0.04 |
| test/bilstm_crf | best landmark | 341.3 | 0.09 | 0.17 | 0.54 |

| Set | ECE | truth inside 80% radius | asked | ≤150 m: before → 1 question → 2 questions |
|---|---|---|---|---|
| challenge/crf | 0.110 | 0.87 | 65% | 0.54 → 0.58 → 0.61 |
| test/crf | 0.059 | 0.82 | 76% | 0.34 → 0.37 → 0.40 |
