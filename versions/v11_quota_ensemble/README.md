# v11: quota ensemble (tested against v9; final file unchanged from v9)

v11 starts from the v9 submission and tries seven independent ways to improve it. Each idea is scored on the training ships against a v9-like baseline (`inputs.shadow` copies v9's within-family changes onto the training decisions). Each idea's test-set proposal is also scored under probability models fitted to the public leaderboard scores of all 18 uploads, so v11, like v7 and v9, **uses public leaderboard scores as an input**.

## Scripts (run in this order)

| Script | Idea |
|---|---|
| `allocation.py` | Reassign labels inside each motion family while keeping v9's label counts, with a cost per change |
| `transfer.py` | Pairwise model of ship-to-ship transfer events, using time-aligned motion from the two tracks |
| `ensemble.py` (with `mix_model.py`) | Fits three probability views to all 18 public scores, with family-level terms for the probed families; checks each fit by forecasting later uploads |
| `policy.py` | Chooses changes that raise expected macro-F1 under all three views (`wide`, `consensus`, `strict`) |
| `permits.py` | Rebuilds licence coverage from the permit grid and scores unlicensed-fishing risk |
| `counterfactual.py` | Gives ships with incidental encounters the label of physically similar ordinary ships |
| `actions.py` | Learns, on training folds, which fraction of a family to move between two labels |
| `hulls.py` | Learns tanker vs cargo hull shape from registry types (unlabelled Bay ships for the test set), then relabels `b_transit_other` ships whose hull disagrees |
| `gate.py` | Splits every proposal into change types (family, old label, new label) and keeps only those that pass all checks below; writes the submission |

`inputs.py` holds shared loading code. It needs the v6 caches and the v8 model outputs (`artifacts/v8/*_final.npz`).

## Results on the training ships

Change in macro-F1 against the v9-like baseline, averaged over the four weighting scenarios:

| Idea | Time split | Latitude split | Test ships changed |
|---|---:|---:|---:|
| Allocation (12 settings) | −0.0001 to −0.0016 | −0.0001 to −0.0011 | up to ~1,200 |
| Transfer events | −0.0021 | 0 | 0–1 |
| Permit risk | −0.0003 to −0.0011 | −0.0003 to −0.0013 | 3–31 |
| Similar-ship labels | −0.0006 to −0.0010 | −0.0004 to −0.0008 | 140–182 |
| Action rules | −0.0001 to −0.0004 | +0.0000 to +0.0003 | 0–79 |
| Policy `wide` / `consensus` / `strict` | −0.0009 / −0.0002 / −0.0002 | −0.0009 / −0.0001 / +0.0000 | 329 / 156 / 105 |
| **Hull rule** (threshold 0.65 / 0.8 / 0.95) | **+0.0002 / +0.0002 / +0.0001** | **+0.0003 / +0.0002 / +0.0001** | 33 / 14 / 9 |

The fitted views forecast the later uploads well for v9 and v9b (errors +0.0003 and +0.0006). They missed P3 by +0.006 and P4 by +0.010. Family-level effects can't be forecast from the earlier scores.

## The gate (`gate.py`)

A change type is kept only if it passes all of these. They were fixed before the results were looked at:

1. It raises training macro-F1 under all four scenarios on both splits, by at least one standard error on average.
2. It does not lower expected macro-F1 under any of five Bay models fitted to the public scores: the 18-upload class model, the v9 probe-tilted model and the three v11 views.
3. It does not move ships to at anchor in the drift and anchor families, which probes P1–P3 showed is over-assigned there, and does not touch unlicensed fishing among trawlers (settled by v9b).
4. It changes at least five test ships.

**No change type passes**, so `runs/v11_quota_ensemble/submission.csv` is identical to v9 (SHA-256 `20d8d8aa…`). As a check, the gate was also run on a random half of the training ships and scored on the other half. What it selected lost 0.00003, the pattern expected when the candidates are noise. The full table is in `artifacts/v11/gate_change_types.csv`.

## Optional test file: hull rule only (not uploaded)

`runs/v11_quota_ensemble/hull_test/submission.csv` changes 33 `b_transit_other` ships from v9 (29 cargo → tanker transit, 4 tanker → cargo transit). SHA-256 `e9de374660fefa8774f100aaff3a743c4c696c3eacd044b6267df2106fc76ab2`.

- It is the only v11 idea that gains on both training splits at every threshold: +0.0002 on time, +0.0003 on latitude.
- It fails check 2: the Bay models give −0.00005 to −0.0001. Those models don't see hull shape, so they only judge the label counts it moves.
- Its public score would vary by about ±0.0003 from luck against v9, more than its likely effect. An upload can't confirm it.

All numbers are in `runs/v11_quota_ensemble/verification.json`.

## Conclusion

Seven independent ideas, scored change type by change type, found nothing that reliably improves on v9. The final submission stays v9 (public 0.4382).
