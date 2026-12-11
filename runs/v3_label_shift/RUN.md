# v3_label_shift

| | |
|---|---|
| Uploaded as | `sub_own_ls_v3.csv` |
| Public macro-F1 | **0.4322** |
| Family rules | v3 |
| Models | lgb2, lgb3, et1, nn1 |
| Files | `submission.csv`, `test_probabilities.npy` (calibrated, adjusted test probabilities, rows in the order of `artifacts/X_test.parquet`) |

Adds the GPU sequence network (nn1), the Bay of Bengal behaviour-mix adjustment for rescue_assist (x3.78, estimated from unlabelled tracks by versions/v3_label_shift/labelshift2.py), and going-dark gap speeds in training units (rules v3).

Reproduce (from the repository root):

```
python versions/v3_label_shift/final.py
```

Code: [`versions/v3_label_shift/`](../../versions/v3_label_shift)
