# B2 sensitivity (validation only, uncalibrated PD; B2 cannot replace B1)

| model | variant | train_rows | train_default_rate | n_features | train_gini | val_auc | val_gini | val_ks | val_brier_raw | val_mean_pd_raw | val_default_rate | gbm_best_iteration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scorecard | B1 (train 2007-2013) | 172988 | 0.1243 | 17 | 0.3316 | 0.6629 | 0.3259 | 0.2353 | 0.1137 | 0.1337 | 0.1373 | nan |
| scorecard | B2 (train from 2012-09) | 120683 | 0.1244 | 17 | 0.3370 | 0.6641 | 0.3281 | 0.2359 | 0.1137 | 0.1297 | 0.1373 | nan |
| gbm | B1 (train 2007-2013) | 172988 | 0.1243 | 80 | 0.4614 | 0.6850 | 0.3699 | 0.2697 | 0.1124 | 0.1305 | 0.1373 | 801.0000 |
| gbm | B2 (train from 2012-09) | 120683 | 0.1244 | 80 | 0.4697 | 0.6843 | 0.3686 | 0.2682 | 0.1124 | 0.1299 | 0.1373 | 590.0000 |
