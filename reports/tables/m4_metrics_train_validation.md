# Metrics on train and validation (test not used)

| model | split | n | default_rate | mean_pd | auc | gini | ks | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benchmark (sub_grade) | train | 172988.0000 | 0.1243 | 0.1243 | 0.6384 | 0.2767 | 0.2037 | 0.1061 |
| Benchmark (sub_grade) | validation | 162570.0000 | 0.1373 | 0.1296 | 0.6592 | 0.3183 | 0.2365 | 0.1143 |
| LightGBM (calibrated) | train | 172988.0000 | 0.1243 | 0.1315 | 0.7305 | 0.4609 | 0.3324 | 0.1004 |
| LightGBM (calibrated) | validation | 162570.0000 | 0.1373 | 0.1373 | 0.6856 | 0.3713 | 0.2697 | 0.1122 |
| LightGBM (raw) | train | 172988.0000 | 0.1243 | 0.1244 | 0.7307 | 0.4614 | 0.3343 | 0.1001 |
| LightGBM (raw) | validation | 162570.0000 | 0.1373 | 0.1305 | 0.6850 | 0.3699 | 0.2697 | 0.1124 |
| Scorecard (calibrated) | train | 172988.0000 | 0.1243 | 0.1283 | 0.6658 | 0.3316 | 0.2369 | 0.1047 |
| Scorecard (calibrated) | validation | 162570.0000 | 0.1373 | 0.1373 | 0.6629 | 0.3259 | 0.2353 | 0.1137 |
| Scorecard (raw) | train | 172988.0000 | 0.1243 | 0.1243 | 0.6658 | 0.3316 | 0.2369 | 0.1047 |
| Scorecard (raw) | validation | 162570.0000 | 0.1373 | 0.1337 | 0.6629 | 0.3259 | 0.2353 | 0.1137 |
