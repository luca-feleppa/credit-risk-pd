# Stage A on the TEST 2015, ALREADY OBSERVED IN PART 1: calibrated PD, 95% bootstrap CI of the Gini, PSI of the PD against train

| model | arm | n | default_rate | mean_pd | auc | gini | gini_ci95_low | gini_ci95_high | gini_raw | ks | brier | psi_pd_train_vs_test | psi_reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 LightGBM (Part 1) | a1 | 283026 | 0.1489 | 0.1368 | 0.6877 | 0.3754 | 0.3702 | 0.3808 | 0.3757 | 0.2716 | 0.1196 | 0.0108 | stable |
| A2 LightGBM + state macro | a2 | 283026 | 0.1489 | 0.1353 | 0.6877 | 0.3754 | 0.3702 | 0.3810 | 0.3754 | 0.2710 | 0.1197 | 0.0066 | stable |
| A2s LightGBM + state macro as deviation (sensitivity) | a2s | 283026 | 0.1489 | 0.1355 | 0.6885 | 0.3770 | 0.3718 | 0.3823 | 0.3770 | 0.2719 | 0.1196 | 0.0065 | stable |
| A3 TabM | a3 | 283026 | 0.1489 | 0.1381 | 0.6912 | 0.3825 | 0.3771 | 0.3875 | 0.3825 | 0.2775 | 0.1194 | 0.0105 | stable |
| A4 TabM + state macro | a4 | 283026 | 0.1489 | 0.1355 | 0.6917 | 0.3834 | 0.3782 | 0.3885 | 0.3834 | 0.2775 | 0.1194 | 0.0074 | stable |
| A6 FT-Transformer | a6 | 283026 | 0.1489 | 0.1377 | 0.6884 | 0.3768 | 0.3713 | 0.3819 | 0.3768 | 0.2749 | 0.1196 | 0.0044 | stable |
| A7 FT-Transformer + state macro | a7 | 283026 | 0.1489 | 0.1343 | 0.6838 | 0.3676 | 0.3624 | 0.3727 | 0.3676 | 0.2650 | 0.1201 | 0.0021 | stable |
| A5 TabPFN-3.5 (sampled) | a5 | 20000 | 0.1504 | 0.1425 | 0.6776 | 0.3552 | 0.3342 | 0.3762 | 0.3552 | 0.2499 | 0.1212 | 0.0181 | stable |
| A1 LightGBM on the A5 test sample | a1 | 20000 | 0.1504 | 0.1375 | 0.6899 | 0.3798 | 0.3604 | 0.4007 | 0.3798 | 0.2787 | 0.1204 | 0.0131 | stable |
