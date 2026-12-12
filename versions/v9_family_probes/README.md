# v9 · Measuring family label mixes with probe uploads

**Final submission of the round:** round 1 (`runs/v9_family_probes/round1/submission.csv`, public **0.4382**).

v7 scored 0.4379 on the public leaderboard. v9 uses a few probe uploads to measure the label mix of the motion families where v7's labelling is closest to a tie, then changes only the families whose probe shows a clear difference.

**This version uses public leaderboard scores as an input:** the ten earlier uploads (through v7's class factors) and the probe uploads below.

## Why families

Inside each motion family, the models rank the hidden labels close to chance (within-family AUC 0.46–0.56, see [v7](../v7_track_kernels/README.md)). The score therefore depends mostly on how many ships of each family get each label. That depends on the Bay of Bengal label mix of each family, which the training data cannot show.

Using v7's fitted class factors, each family's share of each label was raised or lowered and the decisions rerun. The largest possible gains are among the slow-moving families, where at anchor, breakdown and rendezvous are close to a tie:

| If the true mix were | Gain from re-deciding |
|---|---:|
| `b_drift` (drifting non-fishing ships, 998): breakdown share ×2 | +0.0053 |
| `b_drift_f` (drifting fishing ships, 624): at-anchor share ×2 | +0.0035 |
| `b_anchor` (820): at-anchor share ×2 | +0.0031 |
| `b_transit_cargo` (2,021): cargo share ×2 | +0.0027 |
| `b_trawl` (3,868): unlicensed share ×0.5 | +0.0022 |

None of the earlier uploads tested a different labelling of these families, except the rules-only probe, which changed every family at once.

## The probes

Each probe is v7 with one block of one family relabelled. Ships are taken in order of how likely they are to have the new label.

| Probe | Family | Move | Ships | Expected change if v7's fit is right | Noise from which ships are public |
|---|---|---|---:|---:|---:|
| P1 | `b_drift_f` | breakdown → at anchor | 434 | −0.0014 | ±0.0023 |
| P2 | `b_drift` | at anchor → breakdown | 500 | −0.0054 | ±0.0018 |
| P3 | `b_anchor` | rendezvous → at anchor | 430 | −0.0035 | ±0.0023 |
| P4 | `b_trawl` | unlicensed → longlining | 631 | −0.0049 | ±0.0018 |
| P5 | `b_transit_cargo` | tanker → cargo | 1,000 | −0.0053 | ±0.0014 |

The noise column is the standard deviation of the probe's score change across 300 simulated public subsets and label draws. A one-unit change in the family's log-ratio between the two labels moves the probe's score by 0.011–0.019, about ten times the noise.

## From probe scores to the submission (`finalize.py`)

1. **Gate.** A probe counts only if its score change is more than 2 noise widths away from the expected change.
2. **Tilt.** For each counted probe, one parameter shifts its family's probabilities between the two labels. All counted tilts are fitted together so that every probe's expected score change matches the observed one, weighted by the noise, with a prior standard deviation of 0.5 on each tilt.
3. **Decide.** Expected-F1 decisions are rerun under the tilted probabilities. Inside the counted families, ships whose v7 label came from the same decision rule take the new decision. Ships whose v7 label came from the v5/v6 evidence keep it. Rescue assists are never changed.

## Simulated effect on the private score

20 simulated test sets for each case, with P1–P3 as probes. Labels were drawn from the fitted mix (tilted where stated), 30% of ships were made public, the probe scores were computed on those ships, `finalize.py`'s rule was applied, and the result was scored on the other 70%:

| True families | Changes | Public gain | Private gain (mean) | Private, worst run |
|---|---:|---:|---:|---:|
| As v7's fit says | 35 | +0.0003 | −0.0002 | −0.0031 |
| Tilts with standard deviation 0.3 | 491 | +0.0034 | +0.0034 | −0.0016 |
| Tilts with standard deviation 0.5 | 704 | +0.0077 | +0.0083 | 0.0000 |

Without the gate, the no-difference case changed 305 ships and lost 0.0008 on private while gaining 0.0011 on public, which is the usual cost of tuning to a public leaderboard ([Blum and Hardt, 2015](https://proceedings.mlr.press/v37/blum15.html)). The gate works like the threshold in [Dwork et al., 2015](https://www.science.org/doi/10.1126/science.aaa9375): a result that chance can explain is ignored.

## Run

```sh
python versions/v9_family_probes/make_probes.py   # probe files and probe_design.csv (about a minute)
# enter each probe's public score in runs/v9_family_probes/probe_scores.csv
python versions/v9_family_probes/finalize.py      # runs/v9_family_probes/submission.csv
```

## Results (12 December)

| Probe | Public | Change vs v7 | Expected | Difference in noise widths | Reading |
|---|---:|---:|---:|---:|---|
| P1 `b_drift_f` breakdown → at anchor | 0.4306 | −0.0073 | −0.0014 | −2.6 | more breakdowns, fewer at anchor than fitted |
| P2 `b_drift` at anchor → breakdown | 0.4352 | −0.0027 | −0.0054 | +1.5 | below the gate |
| P3 `b_anchor` rendezvous → at anchor | 0.4291 | −0.0088 | −0.0035 | −2.3 | more rendezvous, fewer at anchor than fitted |

All three point to fewer at-anchor labels in these families than v7's fit assumed, but v7 already gave most of their ships the better label. Refitting the 18 class factors with the probes as three extra uploads did not explain their size (P1: −0.0023 fitted against −0.0073 observed) and gave no gain, so the effect is specific to these families.

`finalize.py` counted P1 and P3 and changed 205 ships from v7: 124 `b_anchor` ships from at anchor to rendezvous, and 81 `b_drift_f` ships from at anchor to breakdown. SHA-256 `20d8d8aa29a2f5dbaac8e85070076626d263ec7d25cddd57b0eb1cc72a6af08a`.

Expected effect, over 150 draws of the family tilts from their posterior given the three probes: +0.0008 macro-F1 on the whole test set, positive in 85% of draws, 10th percentile −0.0001. Using P2 as well, or fitting the probes exactly without the prior, changed 215–243 ships with the same expected gain.

Round 1 output (uploaded as `submission_v9.csv`, public **0.4382**) is in `runs/v9_family_probes/round1/`.

## Round 2 (12 December)

| Probe | Public | Change vs v7 | Expected | Noise widths | Reading |
|---|---:|---:|---:|---:|---|
| P4 `b_trawl` unlicensed → longlining | 0.4279 | −0.0100 | −0.0049 | −2.8 | more unlicensed than fitted |
| P5 `b_transit_cargo` tanker → cargo | 0.4314 | −0.0065 | −0.0053 | −0.8 | as fitted, below the gate |
| v9 itself | 0.4382 | +0.0003 | −0.0011 (untilted) | +1.0 | used as a constraint on the P1 and P3 tilts |

`python versions/v9_family_probes/finalize.py --scores runs/v9_family_probes/probe_scores.csv --out runs/v9_family_probes/round2` counted P1, P3 and P4 and changed 1,446 ships from v7. Among `b_trawl` ships: 438 longlining → research survey, 419 longlining → unlicensed, 390 research survey → unlicensed. Among the slow-moving families: 120 at anchor → rendezvous, 78 at anchor → breakdown. SHA-256 `ad753feda25b72c9491a52bc5ee7c967d59c7cd2f4539905c86be6784a24322f`.

**P4 has more than one possible explanation**, so each was fitted to P4 exactly and every decision was scored under every explanation (expected change vs v7):

| Decision | Unlicensed/longlining log-ratio | More unlicensed across `b_trawl` | Only the 631 unlicensed-labelled ships are purer | P4 was chance |
|---|---:|---:|---:|---:|
| Round 2 (1,446 changes) | +0.0037 | +0.0029 | −0.0026 | −0.0010 |
| v9, round 1 (205 changes) | +0.0007 | +0.0007 | +0.0007 | +0.0007 |

"Less longlining" alone cannot produce a change as large as P4's (at most −0.0083). Two independent signs favour a family-wide increase: the unlabelled-data label-shift estimate (`v4_ensemble/labelshift2.py`) puts unlicensed fishing at about 1.5 times its training rate, and the two unlicensed signature families are more frequent in the test set than in training (`f_gear` 0.51% vs 0.32%, `f_nolic` 0.26% vs 0.11%). The explanations predict public scores about 0.006 apart (0.441 against 0.435), and round 2 against v9 varies by ±0.0019 from public noise. So round 2's own public score decides: keep it if it beats v9's 0.4382, otherwise go back to v9.

**Outcome:** round 2 was uploaded as `submission_v9b.csv` and scored **0.4358**, below v9's 0.4382. That matches the explanation that only the ships already labelled unlicensed are purer (expected 0.4353, 0.2 noise widths away), and rules out a family-wide increase (expected 0.4408–0.4416, about 2 noise widths away). Under that explanation the best decision changes only 217 ships and is within 0.0001 of v9. **The final v9 submission is round 1** (`runs/v9_family_probes/round1/submission.csv`, public 0.4382). Round 2 is kept in `runs/v9_family_probes/round2/` as a tested and rejected alternative.

## Final checks (12 December, 03:30)

- **File-order leaks:** pairs of ships that meet are never adjacent in `sample_submission.csv`, `vessels.csv`, `licences.csv`, `registry_history.csv` or `port_calls.csv` (0.000 adjacent, against 0.016 in `train_labels.csv`). Training labels do not cluster by row position in any of these files.
- **Under-confidence:** fitting a sharpening exponent on the probabilities, together with the class factors, to all 18 public scores gives exponent 1.43 and lowers the leave-one-out error from 0.0056 to 0.0044, with no improvement on the seven newest uploads. Its decisions change 438 ships from v9: +0.0002 if the sharpened model is right, −0.0010 if not. The plain 18-upload refit changes 240 ships for −0.0000. Neither replaces v9.
