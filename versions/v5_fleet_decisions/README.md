# v5_fleet_decisions: public macro-F1 0.4361 (best)

v5 starts from the v4 probabilities and decides, ship by ship and for the fleet as a whole, when the Bay of Bengal tracks give enough evidence to change an ambiguous v4 answer. It changes 294 of the 15,000 predictions. The largest moves are `at_anchor` → `drifting_breakdown` (147), `cargo_transit` → `tanker_transit` (87) and `research_survey` → `unlicensed_fishing` (22).

## Rebuild the uploaded file

From the repository root, under a minute, using only committed files and `data/`:

```
python versions/v5_fleet_decisions/final.py
```

Output: [`runs/v5_fleet_decisions/submission.csv`](../../runs/v5_fleet_decisions).

## Stages

| Script | What it does |
|---|---|
| `challenger.py` | shared inputs; rebuilds the v4 probabilities and checks them against the v4 run |
| `gap_evidence.py` | compares the distance across a long AIS silence with the motion on each side of it |
| `experts.py`, `evaluate.py` | small specialist models for fishing, encounters and tankers; ablations on held-out blocks |
| `prior_experiments.py` | estimates the Bay of Bengal behaviour mix from two family definitions and uses their geometric mean |
| `paired_reports.py` | models single-ship and two-ship events in the order of the training reports; estimates the label-noise matrix |
| `encounter_graph.py` | classifies encounters from both ships' motion and roles |
| `rank_stack.py` | ranks ships within a motion family by combining nine score streams (v4 and v0 models) |
| `robust_allocation.py` | picks labels by expected macro-F1 averaged over several probability scenarios, with a cost for leaving v4 |
| `action_support.py` | checks whether each kind of change helped comparable training ships |
| `compose.py`, `deployment_check.py` | combine the above; a recurrent change needs support from both validation splits |
| `finalize.py` | checks the file, measures uncertainty, merges the label reviews |
| `export_inputs.py` | saves the small inputs `final.py` uses |

## Validation

v4 and v5 scored on the same held-out training ships, with blocks held out by departure time or by latitude. The weighting is the estimated Bay of Bengal class mix:

| Split | v4 | v5 | Gain | 95% interval (paired block bootstrap) |
|---|---|---|---|---|
| time | 0.3851 | 0.3881 | +0.0030 | +0.0017 to +0.0043 |
| latitude | 0.3854 | 0.3877 | +0.0023 | +0.0012 to +0.0034 |

The gain is positive under all four weighting schemes in [`validation.csv`](../../runs/v5_fleet_decisions/validation.csv). The design choices were made on these same reports, so read it as development performance.

## Run the full pipeline

It needs, in this order:

1. the v4 outputs: `bash versions/v4_ensemble/run_all.sh` (the model probabilities are committed, but the feature tables are not);
2. the v0 features and model outputs: all the steps in [`versions/v0_baseline/README.md`](../v0_baseline/README.md);
3. then, from the repository root:

```
python versions/v5_fleet_decisions/run_pipeline.py
```

The pipeline writes intermediate files to `artifacts/v5/`. Tested from a clean copy with the v4 and v0 feature tables rebuilt from the raw data and the committed network outputs, it matches the uploaded file on all 15,000 ships. If the GPU networks are retrained as well, the v4 probabilities change slightly and v5 should differ a little from the upload (that combination was not run); use `final.py` for the exact uploaded file.
