# v1_lgbm_family

| | |
|---|---|
| Uploaded as | `sub_own_lgb2_w05.csv` |
| Public macro-F1 | **0.3961** |
| Family rules | v1 |
| Models | lgb2 |
| Files | `submission.csv`, `test_probabilities.npy` (calibrated, adjusted test probabilities, rows in the order of `artifacts/X_test.parquet`) |

First submission of the solution: one LightGBM, calibrated, blended 50/50 with the family label mix, rare classes protected, expected-macro-F1 decisions.

Reproduce (from the repository root):

```
python versions/v1_lgbm_family/final.py
```

Code: [`versions/v1_lgbm_family/`](../../versions/v1_lgbm_family)
