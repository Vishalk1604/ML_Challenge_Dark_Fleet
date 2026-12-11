# Full rebuild reports

## Full retrain

Output of `python reproduce_all.py`, run on 11 December 2026 on a laptop with an RTX 5060 8 GB, starting from the code and raw data only.

Mode: full retrain including the GPU networks
Time taken: 98 minutes

| Uploaded file | Public F1 | Ships that differ (of 15,000) |
|---|---|---|
| `runs/v0_baseline/submission_partial_clean.csv` | 0.4138 | 16 |
| `runs/v0_baseline/submission.csv` | 0.4166 | 10 |
| `runs/v0_baseline/submission_moderate_clean.csv` | 0.4228 | 8 |
| `runs/v1_probe_physics_rules/submission.csv` | 0.2962 | 0 (identical labels) |
| `runs/v1_lgbm_family/submission.csv` | 0.3961 | 0 (identical labels) |
| `runs/v2_tabular_ensemble/submission.csv` | 0.4005 | 0 (identical labels) |
| `runs/v3_label_shift/submission.csv` | 0.4322 | 306 |
| `runs/v4_ensemble/submission.csv` | 0.4325 | 530 |
| `runs/v5_fleet_decisions/submission.csv` | 0.4361 | 502 |

Suspected wrong labels: uploaded list 617, rebuilt list 617, 617 ships in both.

## Without a GPU

Output of `python reproduce_all.py --no-gpu` on a fresh clone with the raw data added, same day and machine.

Mode: no GPU (saved network outputs reused)
Time taken: 17 minutes

| Uploaded file | Public F1 | Ships that differ (of 15,000) |
|---|---|---|
| `runs/v0_baseline/submission_partial_clean.csv` | 0.4138 | 16 |
| `runs/v0_baseline/submission.csv` | 0.4166 | 10 |
| `runs/v0_baseline/submission_moderate_clean.csv` | 0.4228 | 8 |
| `runs/v1_probe_physics_rules/submission.csv` | 0.2962 | 0 (identical labels) |
| `runs/v1_lgbm_family/submission.csv` | 0.3961 | 0 (identical labels) |
| `runs/v2_tabular_ensemble/submission.csv` | 0.4005 | 0 (identical labels) |
| `runs/v3_label_shift/submission.csv` | 0.4322 | 0 (identical labels) |
| `runs/v4_ensemble/submission.csv` | 0.4325 | 0 (identical labels) |
| `runs/v5_fleet_decisions/submission.csv` | 0.4361 | 0 (identical labels) |

Suspected wrong labels: uploaded list 617, rebuilt list 617, 617 ships in both.
