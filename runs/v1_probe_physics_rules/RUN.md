# v1_probe_physics_rules

| | |
|---|---|
| Uploaded as | `probe_physics_rules.csv` |
| Public macro-F1 | **0.2962** |
| Family rules | v1 |
| Models | none (rules only) |
| Files | `submission.csv` |

Diagnostic upload. Each test ship gets the label its signature family physically implies. Comparing its public score with each validation scheme showed that the Bay of Bengal differs by label shift, not covariate shift (README, section 7).

Reproduce (from the repository root):

```
python versions/v1_lgbm_family/probe_physics.py
```

Code: [`versions/v1_lgbm_family/`](../../versions/v1_lgbm_family)
