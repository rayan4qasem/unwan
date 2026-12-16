| Parser | Synthetic test F1 | Challenge F1 | Challenge exact match | ms / address |
|---|---|---|---|---|
| rules | 0.797 | 0.801 | 0.28 | 0.21 |
| crf | 0.993 | 0.925 | 0.77 | 0.32 |
| bilstm_crf | 0.995 ± 0.000 | 0.920 ± 0.004 | 0.75 | 0.70 |
| transformer_scratch | 0.945 | 0.724 | 0.33 | 0.51 |

Per-label F1 on the challenge set:

| Label | rules | crf | bilstm_crf |
|---|---|---|---|
| BUILDING_NO (16) | 0.87 | 0.97 | 0.88 |
| CITY (2) | 0.67 | 0.80 | 0.80 |
| DESCRIPTOR (17) | 0.00 | 0.69 | 0.57 |
| DISTRICT (130) | 0.93 | 0.97 | 0.96 |
| INSTRUCTION (6) | 0.91 | 1.00 | 1.00 |
| LANDMARK (128) | 0.77 | 0.86 | 0.88 |
| ORDINAL (5) | 0.22 | 1.00 | 1.00 |
| POSTCODE (1) | 0.00 | 0.00 | 0.00 |
| SHORT_CODE (1) | 0.00 | 1.00 | 0.67 |
| SIDE (4) | 1.00 | 0.89 | 1.00 |
| SPATIAL_REL (124) | 0.94 | 0.98 | 0.98 |
| STREET (80) | 0.45 | 0.93 | 0.93 |
| UNIT (9) | 0.50 | 0.67 | 0.62 |
