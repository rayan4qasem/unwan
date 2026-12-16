| Parser | Synthetic test F1 | Challenge F1 | Challenge exact match | ms / address |
|---|---|---|---|---|
| rules | 0.775 | 0.810 | 0.29 | 0.08 |
| crf | 0.992 | 0.939 | 0.83 | 0.21 |
| bilstm_crf | 0.992 ± 0.001 | 0.942 ± 0.003 | 0.83 | 0.40 |

Per-label F1 on the challenge set:

| Label | rules | crf | bilstm_crf |
|---|---|---|---|
| BUILDING_NO (16) | 0.87 | 0.97 | 0.94 |
| CITY (2) | 0.67 | 0.80 | 0.80 |
| DESCRIPTOR (17) | 0.00 | 0.76 | 0.56 |
| DISTRICT (130) | 0.94 | 0.97 | 0.97 |
| INSTRUCTION (6) | 0.91 | 1.00 | 0.83 |
| LANDMARK (128) | 0.78 | 0.89 | 0.94 |
| ORDINAL (5) | 0.22 | 1.00 | 1.00 |
| POSTCODE (1) | 0.00 | 1.00 | 1.00 |
| SHORT_CODE (1) | 0.00 | 1.00 | 1.00 |
| SIDE (4) | 1.00 | 1.00 | 1.00 |
| SPATIAL_REL (124) | 0.94 | 0.97 | 0.98 |
| STREET (80) | 0.48 | 0.94 | 0.96 |
| UNIT (9) | 0.50 | 0.88 | 0.78 |
