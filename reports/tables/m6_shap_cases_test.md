# Top SHAP contributions of the three illustrative test loans (high/low PD = top/bottom 10% of the sample; median loan of each group)

| case | default | pd | rank | feature | value | shap |
| --- | --- | --- | --- | --- | --- | --- |
| hit | 1 | 0.2986 | 1 | fico_mid | 667 | 0.3559 |
| hit | 1 | 0.2986 | 2 | loan_to_income | 0.333 | 0.2857 |
| hit | 1 | 0.2986 | 3 | annual_inc | 18000 | 0.1806 |
| hit | 1 | 0.2986 | 4 | acc_open_past_24mths | 6 | 0.1768 |
| hit | 1 | 0.2986 | 5 | emp_length_years | missing | 0.1722 |
| hit | 1 | 0.2986 | 6 | total_bc_limit | 4500 | 0.1391 |
| hit | 1 | 0.2986 | 7 | credit_history_months | 73 | -0.1284 |
| hit | 1 | 0.2986 | 8 | dti | 23.5 | 0.1061 |
| missed | 1 | 0.0324 | 1 | fico_mid | 737 | -0.3764 |
| missed | 1 | 0.0324 | 2 | dti | 28.1 | 0.2350 |
| missed | 1 | 0.0324 | 3 | total_rev_hi_lim | 112600 | -0.2239 |
| missed | 1 | 0.0324 | 4 | num_il_tl | 37 | -0.2126 |
| missed | 1 | 0.0324 | 5 | annual_inc | 154000 | -0.1749 |
| missed | 1 | 0.0324 | 6 | acc_open_past_24mths | 7 | 0.1746 |
| missed | 1 | 0.0324 | 7 | loan_to_income | 0.0584 | -0.1655 |
| missed | 1 | 0.0324 | 8 | bc_open_to_buy | 67812 | -0.1639 |
| false_alarm | 0 | 0.2874 | 1 | fico_mid | 672 | 0.2982 |
| false_alarm | 0 | 0.2874 | 2 | mths_since_recent_inq | 1 | 0.2321 |
| false_alarm | 0 | 0.2874 | 3 | acc_open_past_24mths | 6 | 0.1871 |
| false_alarm | 0 | 0.2874 | 4 | revol_bal | 1988 | 0.1630 |
| false_alarm | 0 | 0.2874 | 5 | mths_since_last_delinq | 4 | 0.1608 |
| false_alarm | 0 | 0.2874 | 6 | bc_util | 22.2 | 0.1151 |
| false_alarm | 0 | 0.2874 | 7 | loan_to_income | 0.142 | -0.1078 |
| false_alarm | 0 | 0.2874 | 8 | credit_history_months | 226 | 0.1032 |
