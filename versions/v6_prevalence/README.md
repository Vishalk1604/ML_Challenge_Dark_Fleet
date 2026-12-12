# v6 · Pairwise ranking and trip evidence

V5 earned 0.4361 on the public leaderboard. V6 changes 202 of its 15,000 predictions and scored **0.4362** (+0.0001). The development gain below had suggested more: it was up to +0.0039 on two splits, and +0.0010 to +0.0023 in a sensitivity check that better represents the Bay rescue candidates. [Submission](../../runs/v6_prevalence/submission.csv) · [Validation results](../../runs/v6_prevalence/validation.csv)

## Rebuild the submission

From the repository root with the project's CPU requirements installed, run

```sh
python versions/v6_prevalence/final.py
```

This uses the scored v5 CSV, the saved ship features and families, and the two inference files in `artifacts/v6/`. It also reads the competition's test AIS pings, licences, port calls and sample submission. It reconstructs the decisions in sample order. The expected SHA-256 begins with `7cfdb37db5a6fd6b`. [Full verification](../../runs/v6_prevalence/verification.json)

## Which predictions changed

| Evidence | Test ships | Decision |
|---|---:|---|
| Independent pairwise ranker | 186 | 37 anchor/breakdown swaps, 23 anchor/rendezvous swaps, 26 longline/purse-seine swaps and 7 cargo/tanker swaps. Each swap involves two ships. |
| Terminal motion after a distress report | 15 | Of the 59 distressed vessels v5 still called breakdowns, choose the lowest quartile by mean speed over the last 20% of elapsed track time. Relabel them as rescue assists. |
| Permit expiry evidence | 1 | A longlining prediction becomes unlicensed fishing when expired permits explain the recorded dates far better than valid permits. |

The ranker fits a regularized binary logistic regression for each pair of frequently predicted labels in each ordinary motion family. Inputs are within-family ranks of 23 physical features and seven model odds ratios. The seven predictors comprise three tree models and four sequence networks from the original training and the independent GPU rebuild. For a proposed exchange, the ship currently assigned B must score at least 0.6 log-odds units higher for A than the ship currently assigned A. At most a quarter of the smaller predicted group enters each proposed exchange list, with a one-pair minimum. The strongest proposals are applied first and each ship appears once. Relative scoring inside a fleet gives the reranker a way to distinguish ships without estimating new class totals. [Menon and Williamson on bipartite ranking](https://jmlr.org/papers/v17/14-265.html)

On each outer validation fold, the family selection uses inner held-out predictions from the other four folds. A family qualifies when it has at least 20 changed source ships and improves both ordinary and prior-weighted macro-F1. For deployment the time and latitude fits independently retained the same five families. The unconstrained physical ranker would have changed another 454 test ships in the trawl family. Its changes in that family reduced prior-weighted macro-F1 on both splits. Scoring changes against the full fleet accounts for each class's denominator. [Narasimhan et al. on confusion-matrix performance measures](https://proceedings.mlr.press/v37/narasimhanb15.html)

The permit model integrates feasible reference days using the ship's permit issue and expiry dates and its recent port calls. It compares the relative likelihood of valid documents with one or more expired documents. Of 14 training ships above the selected odds cutoff in the four fishing families in the audit, all 14 carried an unlicensed-fishing report. Four of those decisions changed on each validation split. These dates are evidence within the synthetic challenge. The cutoff and date windows were selected during development.

## How large is the gain?

Both validations use the same Arabian Sea ships with different five-fold splits. They share labels, and the architecture and thresholds were chosen during development. The table uses v5's estimated Bay class-frequency weights. The 95% intervals resample paired three-day departure blocks or half-degree latitude bands 2,000 times. They describe variability within the source fleet.

| Comparison | Split | v5 | v6 | Change | Paired 95% interval for the change |
|---|---|---:|---:|---:|---:|
| Full decision rule | Time | 0.38809 | 0.39155 | +0.00347 | +0.00034 to +0.00716 |
| Full decision rule | Latitude | 0.38774 | 0.39161 | +0.00387 | +0.00155 to +0.00706 |
| Rescue candidates matched to Bay speed ranks | Time | 0.38809 | 0.38904 | +0.00095 | −0.00167 to +0.00360 |
| Rescue candidates matched to Bay speed ranks | Latitude | 0.38774 | 0.39007 | +0.00233 | −0.00018 to +0.00512 |

V5 already identified many of the slowest distressed Bay vessels as rescues. The additional Bay candidates fall between the 28.3rd and 57.5th percentiles for terminal speed among all distressed Bay ships. The ordinary source evaluation includes ships as low as the first few percentiles. Restricting the rescue change to that same Bay percentile band on the source gives the last two rows. With family-frequency weighting alone, the matched time-split change is −0.00089. The rank swaps alone gained +0.00041 and +0.00071 on the prior-weighted time and latitude splits.

Sixteen target-mixture scenarios also evaluated the score differences between historic submissions. Even the best-fitting scenario missed the known v4-to-v5 public gain by more than 0.002. This limits the precision of a leaderboard forecast from unlabelled Bay tracks. [History check](history_check.py)

## Other experiments

| Experiment | Finding |
|---|---|
| Fleet prevalence and macro-F1 allocation | A regularized mixture model fit movement-family counts on the 25,000 unlabelled Bay tracks. Weak shrinkage cost 0.00556 and 0.00463 on the two prior-weighted splits. The stricter family-and-v5-prediction policy failed to select a transferable change on the test fleet. |
| Local AIS reception and fishing documents | Compare an AIS gap with gaps reported by other vessels in the same area and time window. Adding reception and document features to the fishing specialist improved time-split log-loss from 0.42931 to 0.42715 and latitude log-loss from 0.43107 to 0.42868. The broad probability override gave little macro-F1 benefit. |
| Paired distress reports | Recover candidate rescue episodes from neighbouring **training** reports and use visible tows in the unlabelled fleet to estimate rescue prevalence. Only seven source pairs had visible tows. The unconstrained rescue allocation gained 0.00213 on the prior-weighted time split and lost 0.00345 on latitude. |
| Network-only exchanges | At the stricter margin, scoring exchanges solely with the four sequence networks cost 0.00144 on time and 0.00062 on latitude. Adding physical measurements and validating each family produced the selected exchange rule. |

Label-shift estimation assumes a stable feature distribution within each class. The ships' reporting rates and the visibility of encounters change between the seas. That motivated the separate class-frequency, family-frequency and matched-speed comparisons. External publications informed the methods. Training and inference used only competition data and models trained on it. [Lipton et al.](https://proceedings.mlr.press/v80/lipton18a.html) · [Alexandari et al.](https://proceedings.mlr.press/v119/alexandari20a.html)

## Reproduce the experiments

All scripts below are in this version folder. The research pipeline reads the root v4 feature tables, the v5 held-out scores and the independent GPU rebuild in `full_rebuild/artifacts/`. The last dependency supplies the two additional sequence networks. The existing project reproduction guide explains how to regenerate those inputs. GPU retraining can change the scores slightly. The two saved inference files preserve exact replay of the delivered CSV on CPU. [Repository reproduction guide](../../README.md#reproducing-everything)

| Order | Scripts | Outputs |
|---|---|---|
| 1 | `allocation.py` uses `mixture.py`, then `policy.py` | Family mixtures, calibrated probabilities, constrained decisions and scores |
| 2 | `reception.py`, `documents.py`, `specialists.py`, `permit_odds.py` | Reception features, fishing specialist scores, permit evidence and ablations |
| 3 | `distress.py` | Distress motion summaries, paired-report prevalence and rescue ablations |
| 4 | `swaps.py`, then `swap_gate.py` | Pair rankings, nested family selections and the two frozen inference inputs |
| 5 | `final.py`, `validate.py`, `history_check.py` | Submission, per-split validation, changed-ship audit, file verification and calibration against previous scores |

Each script can be invoked as `python versions/v6_prevalence/<script>.py`. Intermediate research outputs go to `artifacts/v6/`. The submission and its validation go to `runs/v6_prevalence/`. The existing review of suspicious training labels is available separately. [Training-label review](../../runs/label_errors/label_review.csv)
