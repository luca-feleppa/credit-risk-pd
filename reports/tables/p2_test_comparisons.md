# Stage A on the TEST 2015, ALREADY OBSERVED IN PART 1: paired bootstrap of Gini differences (primary at 98.75%, Bonferroni for 4; others at 95%)

| comparison | kind | question | n | gini_model | gini_bench | difference | ci_level | ci_low | ci_high | resamples | difference_raw_pd | validation_difference | success | significant | ci_excludes_zero | practical_relevance | robust |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A3 - A1 (TabM vs LightGBM) | primary | D1 | 283026 | 0.3825 | 0.3754 | 0.0071 | 0.9875 | 0.0047 | 0.0096 | 1000 | 0.0067 | -0.0013 | True | True | above | limited | False |
| A6 - A1 (FT-Transformer vs LightGBM) | primary | D1 | 283026 | 0.3768 | 0.3754 | 0.0014 | 0.9875 | -0.0014 | 0.0042 | 1000 | 0.0010 | -0.0056 | False | False | no | nan | None |
| A5 - A1 (TabPFN vs LightGBM, same loans) | primary | D1 | 20000 | 0.3552 | 0.3798 | -0.0245 | 0.9875 | -0.0387 | -0.0101 | 1000 | -0.0246 | -0.0239 | False | False | below | nan | None |
| A2 - A1 (LightGBM with vs without state macro) | primary | D2 | 283026 | 0.3754 | 0.3754 | 0.0000 | 0.9875 | -0.0010 | 0.0010 | 1000 | -0.0003 | -0.0014 | False | False | no | nan | None |
| A4 - A3 (TabM with vs without macro) | secondary | D2 | 283026 | 0.3834 | 0.3825 | 0.0009 | 0.9500 | 0.0000 | 0.0018 | 1000 | 0.0009 | -0.0011 | None | True | above | limited | False |
| A7 - A6 (FT-Transformer with vs without macro) | secondary | D2 | 283026 | 0.3676 | 0.3768 | -0.0092 | 0.9500 | -0.0113 | -0.0069 | 1000 | -0.0092 | -0.0081 | None | False | below | nan | None |
| A2s - A1 (sensitivity A.4) | informative | D2 | 283026 | 0.3770 | 0.3754 | 0.0016 | 0.9500 | 0.0008 | 0.0025 | 1000 | 0.0012 | -0.0016 | None | True | above | limited | False |
| A2s - A2 (sensitivity A.4) | informative | D2 | 283026 | 0.3770 | 0.3754 | 0.0016 | 0.9500 | 0.0009 | 0.0023 | 1000 | 0.0016 | -0.0002 | None | True | above | limited | False |
