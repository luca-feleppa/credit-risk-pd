# Declining the riskiest loans by each score (test, illustrative)

| declined_share | model | declined | defaults_declined | default_rate_declined | share_of_all_defaults | default_rate_accepted |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0500 | Benchmark (sub_grade) | 14151 | 4598 | 0.3249 | 0.1091 | 0.1396 |
| 0.0500 | Scorecard (calibrated) | 14151 | 4666 | 0.3297 | 0.1107 | 0.1393 |
| 0.0500 | LightGBM (calibrated) | 14151 | 5032 | 0.3556 | 0.1194 | 0.1380 |
| 0.1000 | Benchmark (sub_grade) | 28303 | 8593 | 0.3036 | 0.2040 | 0.1317 |
| 0.1000 | Scorecard (calibrated) | 28303 | 8472 | 0.2993 | 0.2011 | 0.1321 |
| 0.1000 | LightGBM (calibrated) | 28303 | 9080 | 0.3208 | 0.2155 | 0.1298 |
| 0.2000 | Benchmark (sub_grade) | 56605 | 15148 | 0.2676 | 0.3595 | 0.1192 |
| 0.2000 | Scorecard (calibrated) | 56605 | 15073 | 0.2663 | 0.3578 | 0.1195 |
| 0.2000 | LightGBM (calibrated) | 56605 | 15876 | 0.2805 | 0.3768 | 0.1160 |
