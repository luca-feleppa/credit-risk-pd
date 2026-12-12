# A5 vs LightGBM on the same context vs A1, same validation loans (descriptive, addendum E)

| model | n_train | calibration | n_validation | auc | gini | brier | mean_pd | default_rate | train_seconds | inference_seconds | inference_ms_per_loan | device | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A5 TabPFN-3.5 | 10000 | sigmoid | 20000 | 0.6740 | 0.3481 | 0.1164 | 0.1425 | 0.1425 | 0.4937 | 13470.6527 | 673.5326 | cpu (PyTorch, 8 threads) | context only, no training |
| LightGBM on the A5 context | 10000 | sigmoid | 20000 | 0.6623 | 0.3246 | 0.1172 | 0.1425 | 0.1425 | 1.8921 | 0.0818 | 0.0041 | cpu (LightGBM, 16 threads) | 266 trees (early stopping) |
| A1 LightGBM, full train | 172988 | isotonic | 20000 | 0.6860 | 0.3719 | 0.1156 | 0.1372 | 0.1425 | 9.8262 | 0.1374 | 0.0069 | cpu (LightGBM, 16 threads) | 801 trees (frozen Part 1) |
