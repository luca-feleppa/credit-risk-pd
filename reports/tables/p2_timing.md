# Stage A: training and inference times (seconds), with the device; CPU and GPU times are never compared

| arm | device | train_seconds | inference_seconds_train | inference_seconds_validation | n_train | n_validation | max_epochs | predict_batch | calibration | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a1 | cpu (LightGBM, 16 threads) | 9.8262 | 0.9400 | 0.9575 | 172988 | 162570 | nan | nan | isotonic |  |
| a2 | cpu (LightGBM, 16 threads) | 49.9739 | 0.9801 | 0.8904 | 172988 | 162570 | nan | nan | sigmoid | num_leaves=15, min_child_samples=1000, trees=832 |
| a2s | cpu (LightGBM, 16 threads) | 50.9370 | 0.8304 | 0.7905 | 172988 | 162570 | nan | nan | sigmoid | num_leaves=15, min_child_samples=1000, trees=708 |
| a3 | cpu (8 threads) | 17165.4921 | 14.0457 | 13.5512 | 172988 | 162570 | 100 | 8192 | sigmoid | tabm_n_blocks3_d_block256 |
| a4 | cpu (8 threads) | 20867.4778 | 9.5693 | 9.4661 | 172988 | 162570 | 50 | 8192 | sigmoid | tabm_n_blocks2_d_block256 |
| a6 | cpu (8 threads) | 20856.7883 | 149.5258 | 144.0415 | 172988 | 162570 | 25 | 2048 | sigmoid | ftt |
| a7 | cpu (8 threads) | 15169.7705 | 153.4060 | 144.3914 | 172988 | 162570 | 25 | 2048 | sigmoid | ftt |
| a5 | cpu (PyTorch, 8 threads) | 0.4937 | 6758.2216 | 13470.6527 | 10000 | 20000 | nan | 1000 | sigmoid |  |
