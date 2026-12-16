| Set / parses | Method | Median error (m) | ≤100 m | ≤150 m | ≤500 m |
|---|---|---|---|---|---|
| challenge/gold | Unwan fusion | 111.8 | 0.48 | 0.58 | 0.84 |
| challenge/gold | district centre | 1772.5 | 0.01 | 0.01 | 0.05 |
| challenge/gold | best landmark | 296.8 | 0.09 | 0.18 | 0.65 |
| challenge/crf | Unwan fusion | 141.3 | 0.41 | 0.53 | 0.80 |
| challenge/crf | district centre | 1802.7 | 0.01 | 0.01 | 0.04 |
| challenge/crf | best landmark | 308.3 | 0.09 | 0.17 | 0.63 |
| challenge/bilstm_crf | Unwan fusion | 127.5 | 0.45 | 0.57 | 0.83 |
| challenge/bilstm_crf | district centre | 1772.5 | 0.01 | 0.01 | 0.05 |
| challenge/bilstm_crf | best landmark | 308.3 | 0.08 | 0.16 | 0.63 |
| test/gold | Unwan fusion | 290.9 | 0.26 | 0.34 | 0.61 |
| test/gold | district centre | 2673.6 | 0.00 | 0.00 | 0.04 |
| test/gold | best landmark | 342.5 | 0.09 | 0.17 | 0.53 |
| test/crf | Unwan fusion | 291.5 | 0.26 | 0.34 | 0.61 |
| test/crf | district centre | 2714.8 | 0.00 | 0.00 | 0.04 |
| test/crf | best landmark | 343.4 | 0.09 | 0.17 | 0.53 |
| test/bilstm_crf | Unwan fusion | 295.3 | 0.26 | 0.33 | 0.60 |
| test/bilstm_crf | district centre | 2672.5 | 0.00 | 0.00 | 0.04 |
| test/bilstm_crf | best landmark | 345.7 | 0.08 | 0.17 | 0.52 |

| Set | ECE | truth inside 80% radius | asked | ≤150 m: before → 1 question → 2 questions |
|---|---|---|---|---|
| challenge/crf | 0.104 | 0.85 | 67% | 0.53 → 0.59 → 0.61 |
| test/crf | 0.067 | 0.82 | 77% | 0.34 → 0.37 → 0.40 |
