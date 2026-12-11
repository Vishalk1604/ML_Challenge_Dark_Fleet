# v2_tabular_ensemble

| | |
|---|---|
| Uploaded as | `sub_own_tab_v2.csv` |
| Public macro-F1 | **0.4005** |
| Family rules | v2 |
| Models | lgb2, lgb3, et1 |
| Files | `submission.csv`, `test_probabilities.npy` (calibrated, adjusted test probabilities, rows in the order of `artifacts/X_test.parquet`) |

Three tabular models. The tow rule now requires both ships to move together, because dense Bay of Bengal traffic produced false tows.

Reproduce (from the repository root):

```
python versions/v2_tabular_ensemble/final.py
```

Code: [`versions/v2_tabular_ensemble/`](../../versions/v2_tabular_ensemble)
