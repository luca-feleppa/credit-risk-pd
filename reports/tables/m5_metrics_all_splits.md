# Metrics on train, validation and test (test used once)

| model | split | n | default_rate | mean_pd | auc | gini | ks | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Benchmark (sub_grade) | test | 283026.0000 | 0.1489 | 0.1242 | 0.6784 | 0.3568 | 0.2619 | 0.1216 |
| Benchmark (sub_grade) | train | 172988.0000 | 0.1243 | 0.1243 | 0.6384 | 0.2767 | 0.2037 | 0.1061 |
| Benchmark (sub_grade) | validation | 162570.0000 | 0.1373 | 0.1296 | 0.6592 | 0.3183 | 0.2365 | 0.1143 |
| LightGBM (calibrated) | test | 283026.0000 | 0.1489 | 0.1368 | 0.6877 | 0.3754 | 0.2716 | 0.1196 |
| LightGBM (calibrated) | train | 172988.0000 | 0.1243 | 0.1315 | 0.7305 | 0.4609 | 0.3324 | 0.1004 |
| LightGBM (calibrated) | validation | 162570.0000 | 0.1373 | 0.1373 | 0.6856 | 0.3713 | 0.2697 | 0.1122 |
| LightGBM (raw) | test | 283026.0000 | 0.1489 | 0.1304 | 0.6879 | 0.3757 | 0.2721 | 0.1199 |
| LightGBM (raw) | train | 172988.0000 | 0.1243 | 0.1244 | 0.7307 | 0.4614 | 0.3343 | 0.1001 |
| LightGBM (raw) | validation | 162570.0000 | 0.1373 | 0.1305 | 0.6850 | 0.3699 | 0.2697 | 0.1124 |
| Scorecard (calibrated) | test | 283026.0000 | 0.1489 | 0.1333 | 0.6699 | 0.3397 | 0.2469 | 0.1212 |
| Scorecard (calibrated) | train | 172988.0000 | 0.1243 | 0.1283 | 0.6658 | 0.3316 | 0.2369 | 0.1047 |
| Scorecard (calibrated) | validation | 162570.0000 | 0.1373 | 0.1373 | 0.6629 | 0.3259 | 0.2353 | 0.1137 |
| Scorecard (raw) | test | 283026.0000 | 0.1489 | 0.1297 | 0.6699 | 0.3397 | 0.2469 | 0.1213 |
| Scorecard (raw) | train | 172988.0000 | 0.1243 | 0.1243 | 0.6658 | 0.3316 | 0.2369 | 0.1047 |
| Scorecard (raw) | validation | 162570.0000 | 0.1373 | 0.1337 | 0.6629 | 0.3259 | 0.2353 | 0.1137 |
