# Stage A: train 2007-2013 and validation 2014 (calibrated PD; gini_raw before calibration). Validation is also used for tuning, early stopping and calibration.

| model | split | n | default_rate | mean_pd | auc | gini | gini_raw | ks | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 LightGBM (Part 1) | train | 172988 | 0.1243 | 0.1315 | 0.7305 | 0.4609 | 0.4614 | 0.3324 | 0.1004 |
| A1 LightGBM (Part 1) | validation | 162570 | 0.1373 | 0.1373 | 0.6856 | 0.3713 | 0.3699 | 0.2697 | 0.1122 |
| A2 LightGBM + state macro | train | 172988 | 0.1243 | 0.1369 | 0.7337 | 0.4674 | 0.4674 | 0.3392 | 0.1000 |
| A2 LightGBM + state macro | validation | 162570 | 0.1373 | 0.1373 | 0.6849 | 0.3698 | 0.3698 | 0.2702 | 0.1123 |
| A2s LightGBM + state macro as deviation (sensitivity) | train | 172988 | 0.1243 | 0.1325 | 0.7280 | 0.4561 | 0.4561 | 0.3306 | 0.1004 |
| A2s LightGBM + state macro as deviation (sensitivity) | validation | 162570 | 0.1373 | 0.1373 | 0.6848 | 0.3696 | 0.3696 | 0.2700 | 0.1123 |
| A3 TabM | train | 172988 | 0.1243 | 0.1312 | 0.7195 | 0.4390 | 0.4390 | 0.3157 | 0.1010 |
| A3 TabM | validation | 162570 | 0.1373 | 0.1373 | 0.6850 | 0.3700 | 0.3700 | 0.2691 | 0.1123 |
| A4 TabM + state macro | train | 172988 | 0.1243 | 0.1312 | 0.7248 | 0.4496 | 0.4496 | 0.3262 | 0.1006 |
| A4 TabM + state macro | validation | 162570 | 0.1373 | 0.1373 | 0.6845 | 0.3689 | 0.3689 | 0.2683 | 0.1123 |
| A5 TabPFN-3.5 (sampled) | train | 10000 | 0.1276 | 0.1338 | 0.6694 | 0.3388 | 0.3388 | 0.2550 | 0.1070 |
| A5 TabPFN-3.5 (sampled) | validation | 20000 | 0.1425 | 0.1425 | 0.6740 | 0.3481 | 0.3481 | 0.2588 | 0.1164 |
| A6 FT-Transformer | train | 172988 | 0.1243 | 0.1337 | 0.7020 | 0.4040 | 0.4040 | 0.2940 | 0.1024 |
| A6 FT-Transformer | validation | 162570 | 0.1373 | 0.1373 | 0.6828 | 0.3656 | 0.3656 | 0.2683 | 0.1124 |
| A7 FT-Transformer + state macro | train | 172988 | 0.1243 | 0.1377 | 0.6884 | 0.3769 | 0.3769 | 0.2732 | 0.1034 |
| A7 FT-Transformer + state macro | validation | 162570 | 0.1373 | 0.1373 | 0.6787 | 0.3575 | 0.3575 | 0.2622 | 0.1127 |
| A1 LightGBM on the A5 samples | train | 10000 | 0.1276 | 0.1321 | 0.7286 | 0.4572 | 0.4574 | 0.3329 | 0.1027 |
| A1 LightGBM on the A5 samples | validation | 20000 | 0.1425 | 0.1372 | 0.6860 | 0.3719 | 0.3699 | 0.2803 | 0.1156 |
