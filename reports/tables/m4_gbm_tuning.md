# LightGBM tuning: train 2007-2013, early stopping on validation 2014

| num_leaves | min_child_samples | best_iteration | validation_auc | validation_gini | selected |
| --- | --- | --- | --- | --- | --- |
| 15 | 200 | 722 | 0.6835 | 0.3669 | False |
| 15 | 1000 | 801 | 0.6850 | 0.3699 | True |
| 31 | 200 | 484 | 0.6835 | 0.3670 | False |
| 31 | 1000 | 445 | 0.6847 | 0.3694 | False |
| 63 | 200 | 355 | 0.6831 | 0.3663 | False |
| 63 | 1000 | 359 | 0.6844 | 0.3689 | False |
