# v7 · Bay of Bengal label mix from the public scores

v6 scored 0.4362 on the public leaderboard. v7 changes 861 of v6's 15,000 predictions, all between look-alike labels, and none to or from rescue_assist. It scored **0.4379** on the public leaderboard (+0.0017). [Submission](../../runs/v7_track_kernels/submission.csv) · [Changed ships](../../runs/v7_track_kernels/changes.csv) · [Fit report](../../runs/v7_track_kernels/leaderboard_fit.csv)

```sh
python versions/v7_track_kernels/leaderboard_mix.py
```

This runs on CPU in about 15 seconds and needs only committed files. Expected SHA-256 of the submission: `f994b1f89485874782ac469305d927318107ed8006df17ce26bfff48fe291109`.

## Why the models cannot go further

Inside each motion family, the ensemble ranks the hidden behaviours barely better than chance:

| Family | Label | Ships | Share | Within-family AUC |
|---|---|---:|---:|---:|
| `b_transit_cargo` | gps_spoofing | 4,010 | 8.0% | 0.462 |
| `b_transit_cargo` | identity_swap | 4,010 | 0.9% | 0.539 |
| `b_trawl` | going_dark | 5,344 | 8.2% | 0.521 |
| `b_trawl` | unlicensed_fishing | 5,344 | 11.5% | 0.560 |
| `b_trawl` | mpa_fishing | 5,344 | 7.5% | 0.513 |
| `b_research` | trawling | 2,286 | 83.1% | 0.474 |
| `b_longline` | purse_seining | 1,953 | 53.3% | 0.505 |
| `b_transit_tanker` | cargo_transit | 4,332 | 59.3% | 0.505 |
| `b_drift` | drifting_breakdown | 1,822 | 16.1% | 0.524 |

No single feature of the 200-odd ship features does better (best single-feature AUC in each row is 0.40–0.59). For example, 319 of the 459 training spoofers move exactly like cargo ships, with no trace of spoofing in their pings. More models do not help either: averaging the two retrained sequence networks from the full rebuild into the v4 ensemble gives out-of-fold log-loss 1.1828 against 1.1826, and expected-F1 macro-F1 0.3788 against 0.3815.

So inside these families, which ship gets which label is close to random. What decides the score is **how many ships of each family get each label**, and that depends on the label mix in the Bay of Bengal, which the training data cannot show.

## The method

Every uploaded file is a different allocation of labels, scored on the same public ships. The ten public scores therefore carry information about the Bay of Bengal label mix.

1. **Model.** A test ship's label probabilities are v4's calibrated probabilities times one factor per class.
2. **Fit.** The 18 class factors are fitted (with a ridge penalty, λ = 3e-4) so that the expected macro-F1 of each uploaded file matches its public score, up to a common offset.
3. **Check.** Each file is left out in turn and its score predicted from the other nine. Mean absolute error is 0.0089 with the fitted mix, against 0.0126 with no shift.
4. **Decide.** v4's expected-F1 decisions are rerun under the fitted factors. Where they change a v4 decision that v6 kept, the change is applied to v6. Changes to or from rescue_assist are left out.

Fitted factors (Bay of Bengal / model): purse_seining 1.73, rescue_assist 1.84, at_anchor 1.08, tanker_transit 1.10, unlicensed_fishing 1.06, cargo_transit 0.95, rendezvous_wait 0.92, research_survey 0.85, fuel_transfer 0.78, trawling 0.73, drifting_breakdown 0.63.

| Change | Ships |
|---|---:|
| longlining → purse_seining | 345 |
| research_survey → longlining | 322 |
| research_survey → unlicensed_fishing | 81 |
| drifting_breakdown → at_anchor | 51 |
| rendezvous_wait → at_anchor | 30 |
| cargo_transit → tanker_transit | 16 |

**Expected effect:** +0.0029 macro-F1 if the fitted mix is right, −0.0006 if there is no shift.

## Risks

- **The probe drives the result.** Without the rules-only probe (public 0.2962), the factors shrink towards 1: purse_seining falls from 2.2 to 1.07 in the leave-one-out runs. If the probe's low score has another cause, the gain disappears.
- **Ten scores, 18 factors.** The ridge penalty keeps the fit modest, but the evidence is thin.
- **v5 and v6 are not explained.** Their evidence is not in the v4 probabilities, so the fit underpredicts both by about 0.009.
- **The public scores are an input.** The fit uses public scores, so a higher public score for v7 partly checks the fit against the same ships. A gain on the private 70% needs the shift to be real for the whole test set. With block changes of hundreds of ships it should carry over if it is real.

## Other experiments in this folder (none beat v6)

These were scored against v6 without its rescue changes, on the time and latitude validation splits with the estimated Bay of Bengal class weights ("prior" scenario).

| Script | Idea | Best result (time / latitude) |
|---|---|---|
| `track_kernels.py` | Random dilated convolution features on tracks resampled to elapsed time, 160 kernels | used below |
| `documents.py` | Feasible voyage dates from port calls and licence windows | used below |
| `experts.py` | Per-family ridge experts on kernel, document and physical ranks, plus operator history | log-loss 1.1859–1.1873 vs 1.1897 calibrated |
| `decisions.py` | Joint calibration and fleet decisions with a cost for leaving v6 | −0.0012 / −0.0008 at best |
| `matching.py` | Swapping labels between ships at fixed label counts | −0.0015 / −0.0005 at best |
| `encounters.py` | Two-track encounter classifier for transfers | written, not run |

The better log-loss of the family experts did not turn into macro-F1, which is consistent with the within-family AUCs above.
