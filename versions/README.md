# versions

One folder of code per uploaded run, with the same name as its folder in [`runs/`](../runs). Run everything from the repository root.

| Version | Public macro-F1 | Rebuild its submission |
|---|---|---|
| [`v0_baseline`](v0_baseline) | 0.4228, 0.4166, 0.4138 | see its README (separate pipeline) |
| [`v1_lgbm_family`](v1_lgbm_family) | 0.3961 | `python versions/v1_lgbm_family/final.py` |
| [`v2_tabular_ensemble`](v2_tabular_ensemble) | 0.4005 | `python versions/v2_tabular_ensemble/final.py` |
| [`v3_label_shift`](v3_label_shift) | 0.4322 | `python versions/v3_label_shift/final.py` |
| [`v4_ensemble`](v4_ensemble) | 0.4325 | `python versions/v4_ensemble/final.py` |
| [**`v5_fleet_decisions`**](v5_fleet_decisions) | **0.4361** | `python versions/v5_fleet_decisions/final.py` |

v1 to v4 are one solution growing step by step, so they share most files. Each folder is complete for its run: its family rules and its `final.py` settings are written into the code. v5 is a decision layer on top of v4 that also reads features from v0.

The v1 to v4 folders were assembled at the end of the round from the final code plus each run's rules and settings, and each one rebuilds its uploaded file byte-for-byte.
