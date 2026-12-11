# v5_fleet_decisions

| | |
|---|---|
| Uploaded as | `submission_v5.csv` (also as `v5.csv`, same file) |
| Public macro-F1 | **0.4361** (best) |
| Built on | the v4 probabilities, v0 features and model outputs |
| Files | `submission.csv`, `validation.csv`, `verification.json` |

Changes 294 of v4's 15,000 predictions where specialist models, encounter evidence and the estimated Bay of Bengal mix support it under both validation splits.

Reproduce (from the repository root):

```
python versions/v5_fleet_decisions/final.py
```

Code: [`versions/v5_fleet_decisions/`](../../versions/v5_fleet_decisions)
