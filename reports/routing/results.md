| Strategy | First-attempt success | Found without a call | Failed / 1000 | Extra min / stop | Extra km / stop | Cost SAR / 1000 |
|---|---|---|---|---|---|---|
| district_centre | 71.3% | 0.0% | 287.5 | 14.27 | 4.095 | 16449 |
| best_landmark | 73.0% | 6.0% | 270.0 | 9.59 | 2.243 | 12593 |
| customer_pin | 89.9% | 64.2% | 101.2 | 3.72 | 0.806 | 4814 |
| unwan | 76.9% | 21.4% | 231.2 | 7.84 | 1.74 | 10507 |
| unwan_ask | 76.9% | 23.7% | 231.2 | 9.01 | 2.249 | 11385 |
| unwan_pin | 91.4% | 69.6% | 86.2 | 2.86 | 0.528 | 3871 |

One van day per scenario (VRPTW on the true points, replayed with each strategy's search time and failures):

| Scenario | Served / dropped | Planned drive (min) | Strategy | Replayed drive (min) | Late stops | Failed | Last return (h) |
|---|---|---|---|---|---|---|---|
| normal | 60 / 0 | 653.0 | district_centre | 654.6 | 17 | 16 | 25.12 |
| normal | 60 / 0 | 653.0 | customer_pin | 684.6 | 6 | 3 | 21.85 |
| normal | 60 / 0 | 653.0 | unwan | 673.8 | 10 | 11 | 23.35 |
| normal | 60 / 0 | 653.0 | unwan_pin | 684.6 | 6 | 3 | 21.82 |
| ramadan | 60 / 0 | 655.0 | district_centre | 597.8 | 15 | 16 | 29.02 |
| ramadan | 60 / 0 | 655.0 | customer_pin | 593.2 | 3 | 3 | 26.32 |
| ramadan | 60 / 0 | 655.0 | unwan | 585.9 | 8 | 11 | 27.36 |
| ramadan | 60 / 0 | 655.0 | unwan_pin | 581.6 | 2 | 3 | 26.21 |
| summer | 53 / 7 | 644.0 | district_centre | 614.3 | 25 | 16 | 27.01 |
| summer | 53 / 7 | 644.0 | customer_pin | 650.6 | 5 | 3 | 22.59 |
| summer | 53 / 7 | 644.0 | unwan | 635.1 | 16 | 11 | 24.2 |
| summer | 53 / 7 | 644.0 | unwan_pin | 657.1 | 4 | 3 | 22.42 |
| friday | 60 / 0 | 601.0 | district_centre | 587.4 | 17 | 16 | 25.03 |
| friday | 60 / 0 | 601.0 | customer_pin | 586.6 | 8 | 3 | 22.62 |
| friday | 60 / 0 | 601.0 | unwan | 590.0 | 11 | 11 | 23.38 |
| friday | 60 / 0 | 601.0 | unwan_pin | 586.6 | 8 | 3 | 22.3 |

Assumptions: found_within_m = 75.0; p_customer_answers = 0.7; call_min = 3.0; wait_before_giving_up_min = 5.0; walk_search_m_per_min = 60.0; failed_attempt_cost_sar = 20.0; driver_cost_sar_per_min = 0.75; pin_model = 65% accurate (N(0, 15 m)); 25% stale or dropped elsewhere (150-2000 m off); 10% no pin (falls back to district centre)
