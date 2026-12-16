| Strategy | First-attempt success | Found without a call | Failed / 1000 | Extra min / stop | Extra km / stop | Cost SAR / 1000 |
|---|---|---|---|---|---|---|
| district_centre | 71.4% | 0.1% | 286.2 | 13.83 | 3.918 | 16098 |
| best_landmark | 73.0% | 6.4% | 270.0 | 9.8 | 2.33 | 12747 |
| customer_pin | 89.9% | 64.2% | 101.2 | 3.66 | 0.783 | 4774 |
| unwan | 78.1% | 22.1% | 218.8 | 7.97 | 1.827 | 10353 |
| unwan_ask | 78.4% | 25.1% | 216.2 | 9.21 | 2.376 | 11230 |
| unwan_pin | 91.9% | 70.5% | 81.2 | 2.94 | 0.578 | 3828 |

One van day per scenario (VRPTW on the true points, replayed with each strategy's search time and failures):

| Scenario | Served / dropped | Planned drive (min) | Strategy | Replayed drive (min) | Late stops | Failed | Last return (h) |
|---|---|---|---|---|---|---|---|
| normal | 60 / 0 | 596.0 | district_centre | 587.0 | 20 | 16 | 26.72 |
| normal | 60 / 0 | 596.0 | customer_pin | 623.8 | 8 | 3 | 21.67 |
| normal | 60 / 0 | 596.0 | unwan | 614.4 | 11 | 12 | 23.52 |
| normal | 60 / 0 | 596.0 | unwan_pin | 621.1 | 8 | 3 | 21.8 |
| ramadan | 60 / 0 | 594.0 | district_centre | 548.2 | 11 | 16 | 29.47 |
| ramadan | 60 / 0 | 594.0 | customer_pin | 525.6 | 2 | 3 | 26.26 |
| ramadan | 60 / 0 | 594.0 | unwan | 525.7 | 6 | 12 | 27.16 |
| ramadan | 60 / 0 | 594.0 | unwan_pin | 524.7 | 2 | 3 | 26.32 |
| summer | 53 / 7 | 604.0 | district_centre | 598.2 | 29 | 15 | 27.41 |
| summer | 53 / 7 | 604.0 | customer_pin | 615.2 | 7 | 2 | 22.9 |
| summer | 53 / 7 | 604.0 | unwan | 596.0 | 21 | 11 | 24.8 |
| summer | 53 / 7 | 604.0 | unwan_pin | 621.5 | 6 | 2 | 23.21 |
| friday | 60 / 0 | 555.0 | district_centre | 500.1 | 27 | 16 | 26.75 |
| friday | 60 / 0 | 555.0 | customer_pin | 547.3 | 8 | 3 | 22.09 |
| friday | 60 / 0 | 555.0 | unwan | 551.5 | 12 | 12 | 22.9 |
| friday | 60 / 0 | 555.0 | unwan_pin | 547.3 | 8 | 3 | 22.01 |

Assumptions: found_within_m = 75.0; p_customer_answers = 0.7; call_min = 3.0; wait_before_giving_up_min = 5.0; walk_search_m_per_min = 60.0; failed_attempt_cost_sar = 20.0; driver_cost_sar_per_min = 0.75; pin_model = 65% accurate (N(0, 15 m)); 25% stale or dropped elsewhere (150-2000 m off); 10% no pin (falls back to district centre)
