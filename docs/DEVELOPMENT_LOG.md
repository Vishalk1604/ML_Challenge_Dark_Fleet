# Dark Fleet: development log

Chronological working notes written during the round. The README is the cleaned-up description; this log keeps the reasoning and numbers as they were found. File names refer to the final code (`versions/v4_ensemble/`) and `runs/`.

All code is in `versions/v4_ensemble/`; run from the repository root. The v0 baseline (`versions/v0_baseline/`) is not used by the final pipeline.

## What the data shows

- **Motion archetypes are clean** (transit, survey lines, trawl, longline, purse seine, anchored, drifting, ...), but inside each archetype the labels are almost random: e.g. research vessels on survey lines are labelled `trawling` 85% of the time, and tankers in transit are labelled `cargo_transit` 61% of the time. Inside the big ambiguous groups, 200+ engineered features beat the group's label mix by < 0.002 nats of log-loss. The only separable information is in **signatures**.
- **Signatures** (rules, `versions/v4_ensemble/families.py`), each ~85-100% pure in training:
  antenna-dimension change → identity_swap; receiver/RSSI anomaly or position jump → gps_spoofing;
  not-under-command + partner → rescue_assist; not-under-command alone → drifting_breakdown;
  fishing+reefer meeting with draught change → catch_transshipment; bunker + cargo/tanker meeting → fuel_transfer;
  slow fishing track with a >4 h gap crossed at >5.5 kn → going_dark; track starts inside a protected zone → mpa_fishing;
  licence gear ≠ gear actually used, or no licence → unlicensed_fishing; tanker with variable speed and no partner → sanctions_tanker.
- Only ~20% of each special class shows its signature in the Arabian Sea, but the **Bay of Bengal test set has many more signature ships** (58 identity-swap dimension changes vs 8 in all of train; 81 tows vs 30).
- **Label noise**: signature groups are ~85-92% pure, consistent with "1 in 10 wrong". 489 training labels (2%) are flagged as clearly wrong (`runs/label_errors/suspected_label_errors.csv`); the rest of the noise flips between look-alike behaviours and cannot be detected.

## Pipeline

1. `features.py`, `prep.py`: 211 per-ship features (motion, gaps, receivers/RSSI physics, MPA, sectors/licences, ports, registry history, nearest ships and meeting partners, identity-swap jump matching), sea-specific archetypes, Bay of Bengal speeds rescaled to training units, rank normalisation per (sea, archetype).
2. `sigfeats.py`: track-start protected-zone distance, gear-vs-licence mismatch.
3. Models (5-fold OOF, same folds):
   - `model2.py` LightGBM (regularised, early stopping) — `lgb2`
   - `model3.py lgb3` LightGBM + signature family as categorical; `model3.py et1` ExtraTrees on quantile-normalised features
   - `seqprep.py` + `seqnn.py` **GPU sequence model** (RTX 5060, torch 2.11/CUDA 12.8): per-ping channels (speed, course, heading, ROT, nav status, message type, receiver, RSSI residual, draught/antenna/destination changes, shore, depth, zone, licence validity, nearest-ship distance/type) + time/distance features computed on the GPU after augmentation; Conv + Transformer encoder, attention pooling, tabular side input; ping-dropout/crop augmentation to mimic the sparser Bay of Bengal sampling; domain-adversarial head (gradient reversal) trained against the 40k unlabelled + test Bay of Bengal tracks; label smoothing for noisy labels.
4. Decision layer (`stack.py`, `final.py`): per-class isotonic calibration of each model (cross-fitted), average, blend 50/50 with the smoothed label mix of the ship's family, suppress identity_swap/gps_spoofing/rescue outside their signature families, then choose labels for the whole test set by coordinate ascent on expected macro-F1.

## Validation

- Plain 5-fold CV on noisy Arabian Sea labels: macro-F1 ≈ 0.383.
- Same predictions re-weighted to the Bay of Bengal family mix (what the test sea looks like): ≈ 0.456.
- A 30% public-leaderboard-sized subset moves by about ±0.02, so small leaderboard differences are noise.

## Leaderboard feedback (10 Dec, public 30%)

- `sub_own_lgb2_w05.csv`: 0.3961. `probe_physics_rules.csv` (label = physically natural behaviour): 0.2962, vs 0.2996 predicted from training labels, so the test labels follow the same look-alike structure as training.
- Fixes after that: the tow rule now requires the two ships to move together (> 2 kn, >= 3 half-hours): denser Bay of Bengal traffic made a broken-down ship with a random neighbour look like a tow (rescue predictions 85 -> 63). The going-dark gap speed is converted to training speed units for Bay of Bengal trawlers (test hits 53 -> 89).
- `sub_own_nn_v2.csv`: calibrated LightGBM x2 + ExtraTrees + GPU sequence network, 60% models / 40% family mix, both fixes.

## Label noise from the label-file order

`train_labels.csv` lists the two ships of each pair event (fuel, catch, rescue, identity swap) on consecutive rows; 84% of fuel/catch rows have a same-label neighbour (5% by chance). Pairs whose labels disagree show how labels get flipped: to the nearest look-alike (fuel_transfer -> rendezvous_wait, catch_transshipment -> trawling), about 13% per label. Test files carry no such ordering (checked), so this is used only to find wrong training labels (152 added; 617 total in `runs/label_errors/suspected_label_errors.csv`). About 75% of these pairs never overlap in time or space in the data, i.e. most transfer/rescue labels have no visible meeting.

## Different mix of behaviours (label shift), 10 Dec evening

The statement says the Bay of Bengal has "a different mix of behaviours". Two leaderboard points pin down what kind of shift this is:

| Validation scheme | physics probe | v1 (`sub_own_lgb2_w05`) |
|---|---|---|
| plain 5-fold CV (training mix) | 0.2969 | 0.3772 |
| family-frequency re-weighting (covariate shift; used until now) | 0.3636 | 0.454 |
| class re-weighting (label shift, `lsval.py`) | 0.296-0.299 | 0.370-0.377 |
| **public leaderboard** | **0.2962** | **0.3961** |

Family re-weighting assumed the extra signature ships in the Bay of Bengal come on top of an unchanged label mix; it overestimates both files by ~0.06. Label shift (each behaviour looks the same in both seas, but behaviours occur at different rates) matches both. `labelshift2.py` estimates the Bay of Bengal class mix from family frequencies (regularised least squares on P(family | class), pulled towards the training mix with strength n0 = 2000): rescue_assist ~3.8x, identity_swap 2.7x (12x if taken at face value from dimension changes), going_dark 1.65x, mpa_fishing 1.6x, unlicensed 1.5x, catch/spoofing 1.4x, drifting 1.3x; cargo_transit 0.7x, at_anchor 0.8x, tanker_transit 0.9x. Both rescue signatures (visible tows and broken-down ships) rise by about this much, and the strict tow rule's 3.7x rise is fully explained by it (the loose rule's 4.5x was not: random neighbours in denser traffic).

Re-weighting decisions by these rates (`final.py --shift=2000`): all of the gain comes from rescue_assist (validation F1 0.25 -> 0.55); the other classes' changes add churn but nothing on average. Rescue-only re-weighting (`--shift-classes=rescue_assist`) keeps the full gain (+0.012 if the shift is real) and costs nothing if it is not (0.3780 vs 0.3786), so that is what the submission uses (`sub_own_ls_v3.csv`).

Dead ends checked: hidden pair partners (adjacent in `train_labels.csv` but never meeting in the tracks) share no owner, flag, port visit, registry change or licence beyond chance, and no other file's row order pairs them, so hidden pairs cannot be found in the test set.

## Leaderboard, 10 Dec 21:20 (public 30%)

| File | What changed | Public |
|---|---|---|
| `sub_own_lgb2_w05.csv` | LightGBM + family mix | 0.3961 |
| `sub_own_tab_v2.csv` | + LightGBM x2/ExtraTrees, strict tow rule | 0.4005 |
| `sub_own_ls_v3.csv` | + GPU network, going-dark speed units, rescue re-weighting for the Bay of Bengal mix | **0.4322** (rank 1) |
| `probe_physics_rules.csv` | rules only (diagnostic) | 0.2962 |

How the leaderboard is used: only as a check on the validation, never to tune small settings. The public score covers 30% of test ships; the final ranking uses the other 70%. Simulating labels from the test probabilities, the public-score difference between two similar files has a luck component of about +-0.006 (`pubnoise.py`), so small public gains are noise. Every change in the pipeline is backed by the training labels (validation) or by the unlabelled Bay of Bengal tracks (speed, reporting rate, family frequencies), not by public scores. Example: the v0 baseline file predicts far fewer unlicensed_fishing and scored higher, but licence features of Bay of Bengal trawlers look the same as in the Arabian Sea, so that was not adopted.

The v3 gain over tab_v2 (+0.032) was larger than expected (+0.012 +- 0.006), so part of 0.4322 is probably luck on the public 30%.

## Final submission: `runs/v4_ensemble/submission.csv` (uploaded as `sub_own_v4.csv`, public 0.4325)

```
python versions/v4_ensemble/final.py
```

- Models: LightGBM x2 (`lgb2`, `lgb3`), ExtraTrees (`et1`), GPU sequence network with ship/registry side input, two seeds (`nn1`, `nn2`); each calibrated per class (isotonic), then averaged. Ensemble log-loss 1.1826 (single models 1.187-1.195).
- 80% models / 20% family label mix (weight re-checked under the label-shift validation; 0.6-0.9 are within +-0.001).
- rescue_assist probabilities x3.8 for the Bay of Bengal behaviour mix; expected-F1 decisions over the whole test set.
- Tried and left out: a sequence-only network without ship/registry inputs (`nn3`, log-loss 1.2189; makes the ensemble worse); a stronger rescue weight (x5.1, slightly worse in every scenario); lower partner thresholds for sparser Bay of Bengal reporting (adds 25%-pure fuel ships; the catch rule already keys on draught changes).
- Versus `sub_own_ls_v3.csv` (public 0.4322): 625 predictions differ, mostly between look-alike classes; simulated difference +0.0004 +- 0.0025 on public and +0.0006 +- 0.0016 on private, so the two are equal in expectation and v4 is preferred only for its steadier probabilities (two network seeds).
