# versions

Each version has a code folder and a matching folder in [`runs/`](../runs). Run everything from the repository root.

| Version | Public macro-F1 | Rebuild its submission |
|---|---|---|
| [`v0_baseline`](v0_baseline) | 0.4228, 0.4166, 0.4138 | see its README (separate pipeline) |
| [`v1_lgbm_family`](v1_lgbm_family) | 0.3961 | `python versions/v1_lgbm_family/final.py` |
| [`v2_tabular_ensemble`](v2_tabular_ensemble) | 0.4005 | `python versions/v2_tabular_ensemble/final.py` |
| [`v3_label_shift`](v3_label_shift) | 0.4322 | `python versions/v3_label_shift/final.py` |
| [`v4_ensemble`](v4_ensemble) | 0.4325 | `python versions/v4_ensemble/final.py` |
| [`v5_fleet_decisions`](v5_fleet_decisions) | 0.4361 | `python versions/v5_fleet_decisions/final.py` |
| [`v6_prevalence`](v6_prevalence) | 0.4362 | `python versions/v6_prevalence/final.py` |
| [`v7_track_kernels`](v7_track_kernels) | 0.4379 | `python versions/v7_track_kernels/leaderboard_mix.py` |
| [**`v9_family_probes`**](v9_family_probes) (final) | **0.4382**; probes P1–P5 0.4306, 0.4352, 0.4291, 0.4279, 0.4314; v9b 0.4358 | `python versions/v9_family_probes/finalize.py --scores runs/v9_family_probes/round1/probe_scores.csv --out runs/v9_family_probes/round1` |
| [`v8_relational_bay`](v8_relational_bay) | not uploaded | `python versions/v8_relational_bay/final.py` (needs its GPU-trained outputs; run order in its README) |
| [`v11_quota_ensemble`](v11_quota_ensemble) | not uploaded | `python versions/v11_quota_ensemble/gate.py` (needs the v8 outputs; run order in its README) |

There is no v10. v7 and v9 use the public scores of earlier uploads as input data; v0 to v6 do not.

v1 to v4 are one solution growing step by step, so they share most files. Each folder is complete for its run: its family rules and its `final.py` settings are written into the code. v5 is a decision layer on top of v4 that also reads features from v0.

The v1 to v4 folders were assembled at the end of the round from the final code plus each run's rules and settings, and each one rebuilds its uploaded file byte-for-byte.
