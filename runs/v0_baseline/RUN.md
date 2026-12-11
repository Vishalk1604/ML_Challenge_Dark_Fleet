# v0_baseline

Three uploads from the same pipeline, which differ in the strength of the Bay of Bengal prior adjustment (`CONFIGS` in `16_permits.py`).

| File | Uploaded as | Public macro-F1 |
|---|---|---|
| `submission_moderate_clean.csv` | `16_moderate_clean_submission.csv` | **0.4228** |
| `submission.csv` | `16_balanced_clean_submission.csv` | 0.4166 |
| `submission_partial_clean.csv` | `16_partial_clean_submission.csv` | 0.4138 |

Reproduce (from the repository root):

```
see versions/v0_baseline/README.md (python 16_permits.py, run inside that folder)
```

Code: [`versions/v0_baseline/`](../../versions/v0_baseline)
