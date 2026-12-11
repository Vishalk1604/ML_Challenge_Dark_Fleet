# v4_ensemble

| | |
|---|---|
| Uploaded as | `sub_own_v4.csv` |
| Public macro-F1 | **0.4325** |
| Family rules | v3 |
| Models | lgb2, lgb3, et1, nn1, nn2 |
| Files | `submission.csv`, `test_probabilities.npy` (calibrated, adjusted test probabilities, rows in the order of `artifacts/X_test.parquet`) |

Adds a second sequence-network seed (nn2) to v3 and gives the models 80% weight against the family label mix (20%). The Bay of Bengal adjustment is rescue_assist x3.78.

Reproduce (from the repository root):

```
python versions/v4_ensemble/final.py
```

Code: [`versions/v4_ensemble/`](../../versions/v4_ensemble)
