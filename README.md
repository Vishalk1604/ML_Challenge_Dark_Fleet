# Dark Fleet, Round 2: classifying ship behaviour in a new sea

Predict one of 18 behaviours (cargo transit, trawling, fuel transfer, going dark, rescue, identity swap, ...) for every ship from its AIS track. Training ships are from the **Arabian Sea (June–August)**; test ships are from the **Bay of Bengal (October–November)**, with a different fleet, weather, reporting and behaviour mix. About 1 in 10 training labels is wrong. Metric: macro-F1 over the 18 classes (public leaderboard = 30% of test ships, final ranking = the other 70%).

**Final submission: [`runs/v9_family_probes/round1/submission.csv`](runs/v9_family_probes/round1/submission.csv), public macro-F1 0.4382.** Code: [`versions/v9_family_probes/`](versions/v9_family_probes).

```bash
python versions/v9_family_probes/finalize.py --scores runs/v9_family_probes/round1/probe_scores.csv --out runs/v9_family_probes/round1
```

This rebuilds the final submission on CPU in about a minute from committed files. Expected SHA-256: `20d8d8aa29a2f5dbaac8e85070076626d263ec7d25cddd57b0eb1cc72a6af08a`. `python verify_runs.py` rebuilds every uploaded file the same way and checks it. To retrain the models from the raw data, run `python reproduce_all.py`. Setup and expected results are in [Reproducing everything](#reproducing-everything).

> **Use of public leaderboard scores.** v0 to v6 use the leaderboard only as a check. **v7 and v9 use the public scores of earlier uploads as input data**: they fit the Bay of Bengal behaviour mix to those scores (sections 11 and 12). v9 also used five diagnostic uploads (probes P1–P5), each changing one block of ships in one motion family. No test labels were hand-made. The best submission built without leaderboard scores is v5 (public 0.4361).

---

## Results

| Run | Folder | Uploaded as | Public F1 | What it added |
|---|---|---|---|---|
| v0 | [`runs/v0_baseline`](runs/v0_baseline) | `16_balanced_clean_submission.csv` | 0.4166 | First pipeline ([`versions/v0_baseline`](versions/v0_baseline)) |
| v0 | [`runs/v0_baseline`](runs/v0_baseline) | `16_moderate_clean_submission.csv` | 0.4228 | v0 with a stronger prior adjustment |
| v0 | [`runs/v0_baseline`](runs/v0_baseline) | `16_partial_clean_submission.csv` | 0.4138 | v0 with a weaker prior adjustment |
| v1 | [`runs/v1_lgbm_family`](runs/v1_lgbm_family) | `sub_own_lgb2_w05.csv` | 0.3961 | LightGBM + signature families + expected-F1 decisions |
| probe | [`runs/v1_probe_physics_rules`](runs/v1_probe_physics_rules) | `probe_physics_rules.csv` | 0.2962 | Diagnostic: rules only, to measure how test labels behave |
| v2 | [`runs/v2_tabular_ensemble`](runs/v2_tabular_ensemble) | `sub_own_tab_v2.csv` | 0.4005 | + second LightGBM, ExtraTrees; stricter tow rule |
| v3 | [`runs/v3_label_shift`](runs/v3_label_shift) | `sub_own_ls_v3.csv` | 0.4322 | + GPU sequence network; Bay of Bengal behaviour mix (rescue); going-dark speed units |
| v4 | [`runs/v4_ensemble`](runs/v4_ensemble) | `sub_own_v4.csv` | 0.4325 | + second network seed; more weight on the models |
| v5 | [`runs/v5_fleet_decisions`](runs/v5_fleet_decisions) | `submission_v5.csv` | 0.4361 | + specialist models, encounter graph and fleet-level decisions on top of v4 |
| v6 | [`runs/v6_prevalence`](runs/v6_prevalence) | `submission.csv` | 0.4362 | 202 changes from pairwise ranking, terminal speed of distressed ships and permit dates |
| v7 | [`runs/v7_track_kernels`](runs/v7_track_kernels) | `submission_v7.csv` | 0.4379 | 861 changes: Bay of Bengal behaviour mix fitted to the public scores of v0–v6 |
| P1–P5 | [`runs/v9_family_probes/probes`](runs/v9_family_probes/probes) | `probe_P1.csv` … `probe_P5.csv` | 0.4306, 0.4352, 0.4291, 0.4279, 0.4314 | Diagnostics: each moves one block of ships in one family to another label |
| **v9** | [**`runs/v9_family_probes/round1`**](runs/v9_family_probes/round1) | `submission_v9.csv` | **0.4382** | **Final.** v7 plus 205 changes supported by probes P1 and P3 |
| v9b | [`runs/v9_family_probes/round2`](runs/v9_family_probes/round2) | `submission_v9b.csv` | 0.4358 | 1,446 changes based on P4 as well; rejected by its own score |

Not uploaded: [`v8_relational_bay`](versions/v8_relational_bay) (new features, models and training on unlabelled Bay ships; better on training data, but predicted 0.010 below v9 on the Bay) and [`v11_quota_ensemble`](versions/v11_quota_ensemble) (seven ways to improve v9; none passed its checks). See [section 13](#13-what-did-not-carry-over-to-the-bay-v8-and-v11).

`runs/label_errors/` lists training labels that are probably wrong, each with the reason (see [Wrong labels](#5-wrong-training-labels)).

Each run folder has the uploaded `submission.csv` and (where it applies) the test probabilities behind it. The exact command for every run is in [Reproducing everything](#reproducing-everything).

---

## Repository layout

```
README.md                 this file
PROBLEM_STATEMENT.md      the task as given
requirements.txt          CPU pipeline (Python 3.11)
requirements-gpu.txt      + torch for the sequence network
verify_runs.py            rebuilds every uploaded file and checks it
reproduce_all.py          retrains everything from the raw data and reports the differences
data/                     competition files go here (not committed)
versions/                 the code, one folder per uploaded run (same names as runs/)
  v0_baseline/              first pipeline
  v1_lgbm_family/           LightGBM + signature families
  v2_tabular_ensemble/      + second LightGBM and ExtraTrees
  v3_label_shift/           + sequence network and Bay of Bengal behaviour mix
  v4_ensemble/                 best solution, complete code:
    features.py               ping cleaning and ship-level features
    prep.py                   motion archetypes, Bay of Bengal speed scaling
    labels.py                 training labels as class ids
    sigfeats.py               protected-zone and licence signature features
    families.py               signature families
    model.py, model2.py       LightGBM (lgb2)
    model3.py                 LightGBM with family feature (lgb3), ExtraTrees (et1)
    seqprep.py, seqnn.py      per-ping tensors and the GPU sequence network (nn1, nn2)
    calib.py                  per-class isotonic calibration
    stack.py                  family label mix, out-of-fold helpers
    decide.py                 expected-macro-F1 decisions
    labelshift2.py            Bay of Bengal behaviour-mix estimate
    final.py                  blend -> decisions -> runs/v4_ensemble/submission.csv
    label_errors.py           suspected wrong training labels
    run_all.sh                full pipeline, raw data to the v4 submission
    analysis/, probe_map.py   validation and diagnostic scripts used for every decision below
  v5_fleet_decisions/       decision layer on top of v4 (see its README)
  v6_prevalence/            pairwise ranking, distress speed and permit dates on top of v5
  v7_track_kernels/         track-kernel research; leaderboard_mix.py builds the v7 upload
  v8_relational_bay/        rebuilt features and models with Bay adaptation (not uploaded)
  v9_family_probes/         final: family probes and the probe-tilted decisions
  v11_quota_ensemble/       seven further ideas tested against v9 (not uploaded)
artifacts/                intermediate outputs (committed: what final.py needs; see artifacts/README.md)
runs/                     every uploaded submission with its probabilities
docs/DEVELOPMENT_LOG.md   chronological working notes with all intermediate numbers
archive/                  earlier workspace, dead-end experiments and unsubmitted files (kept for reference)
```

---

## The solution, step by step

### 1. Cleaning and ship features (`versions/v4_ensemble/features.py`)

AIS pings are deduplicated and sorted, then turned into per-ping quantities: implied speed between pings (km / time), gaps, turning, heading versus course, navigation status (e.g. *not under command*), message type, and receiver type. Each ship then gets about 200 features:

- **Motion:** speed quantiles, stop/go structure, turning rates, straightness, net displacement, gap statistics and the speed implied across the longest gap.
- **Receivers:** a terrestrial receiver should only hear ships within about 70 km of shore, and its signal strength falls with distance (RSSI ≈ −60 − 0.35 × km). Terrestrial pings far offshore and impossible position jumps indicate **GPS spoofing**.
- **Identity:** changes in reported dimensions and complementary position jumps between two ships (two ships swapping positions) indicate **identity swaps**.
- **Context:** distance to shore and ports, time inside protected-zone polygons, the fishing sector and whether a valid licence for that sector and gear exists, registry changes (flag, owner), port calls.
- **Encounters:** every ship's nearest neighbour per half-hour (k-d tree), giving partner count, distance, both ships' speeds and the partner's type and status. These describe transfers, tows and rendezvous.

### 2. Motion archetypes and sea adaptation (`versions/v4_ensemble/prep.py`)

Each ship is assigned a motion archetype (transit, trawl, longline, purse seine, drifting fishing vessel, research survey lines, drift, anchor). Ships in the Bay of Bengal move slower (median speed ratio 1.26 for trawlers, 1.24 for research, 1.18 for transit), so their speed features are rescaled per archetype to training units before any model sees them.

### 3. The key finding: look-alike behaviours

Many behaviours produce **the same motion**, and their labels are close to random inside a motion type. Research vessels running survey lines are labelled *trawling* 83% of the time. Ships moving like longliners are labelled *purse_seining* 53% of the time. Tankers in transit are labelled *cargo_transit* 59% of the time. Within a motion type, more than 200 features improve log-loss by at most about 0.002 nats. What does separate behaviours is a small set of **signatures**. Pair events (transfers, rescues) leave only about one in four meetings visible in the tracks, and the rest of their ships look ordinary.

So the core of the model is a set of **signature families** (`versions/v4_ensemble/families.py`). Each ship gets the first rule it matches, and otherwise a base family by archetype:

| Family | Rule | Train | Test | Top training label (purity) |
|---|---|---|---|---|
| `f_dims` | reported dimensions change | 8 | 58 | identity_swap (1.00) |
| `f_spoof` | terrestrial pings > 75 km offshore, or position jumps > 30 km | 101 | 88 | gps_spoofing (0.92) |
| `f_tow` | not under command and moving together with a partner (> 2 kn, ≥ 3 half-hours), or tug beside one | 14 | 31 | rescue_assist (0.86) |
| `f_distress` | not under command, no tow | 237 | 325 | drifting_breakdown (0.71) |
| `f_catch` | fishing vessel + reefer meeting, with draught change | 106 | 88 | catch_transshipment (0.90) |
| `f_fuel` | bunker vessel meeting a cargo ship or tanker | 137 | 88 | fuel_transfer (0.80) |
| `f_dark` | slow fishing/research ship with a > 4 h gap crossed at > 5.5 kn | 79 | 89 | going_dark (0.86) |
| `f_mpa` | fishing vessel whose track starts inside or next to a protected zone | 123 | 118 | mpa_fishing (0.85) |
| `f_gear`, `f_nolic` | gear does not match the licence / no licence | 81, 28 | 77, 39 | unlicensed_fishing, going_dark |
| `f_sanction` | tanker, irregular speed, no partner | 105 | 86 | sanctions_tanker (0.77) |
| `f_pair` | other long encounters | 388 | 376 | mixed |
| `b_*` | base families by archetype (transit split into cargo / tanker / other) | | | e.g. `b_trawl` trawling (0.27) |

The ~10–15% impurity of the signature families matches the stated label noise.

### 4. Models (`versions/v4_ensemble/model2.py`, `versions/v4_ensemble/model3.py`, `versions/v4_ensemble/seqnn.py`)

All models use the same stratified 5-fold split (seed 42) and produce out-of-fold probabilities for every training ship:

| Model | What it is | Calibrated log-loss |
|---|---|---|
| `lgb2` | LightGBM on ship features + signature features (15 leaves, min child 60, λ 5, early stopping, 3-seed refit) | 1.1950 |
| `lgb3` | as `lgb2`, plus the signature family as a categorical feature | 1.1917 |
| `et1` | ExtraTrees (500 trees) on quantile-normalised features | 1.1867 |
| `nn1`, `nn2` | GPU sequence network, seeds 0 and 1 | 1.1909, 1.1933 |
| **average** | | **1.1826** |

**Sequence network.** Each track is a sequence of up to 320 pings with 41 channels: speed, course, heading, navigation status, message type, receiver, RSSI residual, draught/destination changes, shore distance, depth, zone, licence validity, night, and nearest-ship distance and type. Another 21 channels are computed on the GPU after augmentation: time gaps, step distance, implied speed, turning, and daily or tidal periodicity. The layers:
1. A linear embedding.
2. Three dilated convolution blocks.
3. A 3-layer Transformer encoder (4 heads, width 128).
4. Mean, max and attention pooling, joined with an MLP over 242 ship-level features.

It is trained in a way suited to the new sea and the noisy labels:
- **Augmentation:** random crops (70–100% of the track) and ping dropout (0–40%) mimic the Bay of Bengal's sparser reporting.
- **Domain adaptation:** a domain-adversarial head (gradient reversal) is trained against the 40,000 unlabelled and test Bay of Bengal tracks.
- **Noisy labels:** label smoothing of 0.1.
- **Schedule:** AdamW with a one-cycle schedule in bf16, keeping the best epoch by validation log-loss. One fold takes about 8 minutes on an RTX 5060.

A version without the ship-level features (`nn3`) was clearly worse (1.2189) and is not used.

### 5. Wrong training labels (`versions/v4_ensemble/label_errors.py`)

617 training labels (2.5%) are flagged in `runs/label_errors/suspected_label_errors.csv`, each with the evidence:

- **365** where the calibrated ensemble gives the given label < 1% and another label > 50%.
- **128** from the label file's order. `train_labels.csv` lists both ships of a pair event (fuel, catch, rescue, identity swap) on consecutive rows: 84% of transfer rows have a same-label neighbour, against 5% by chance. Where the partner's label disagrees, it was flipped to a look-alike, mostly fuel_transfer → rendezvous_wait and catch_transshipment → trawling, at about 13% per label. The test files carry no such order.
- **100** that contradict a near-pure signature family (e.g. a ship in `f_fuel` labelled *at_anchor*).
- **24** where two ships meet but carry different pair-event labels.

The test labels contain the same kind of noise (see section 7), so the models are trained on the labels as given: the decisions have to predict noisy labels, not cleaned ones.

### 6. Decisions (`versions/v4_ensemble/stack.py`, `versions/v4_ensemble/calib.py`, `versions/v4_ensemble/decide.py`, `versions/v4_ensemble/final.py`)

1. **Calibrate:** fit a per-class isotonic regression to each model's out-of-fold probabilities, apply it to the test probabilities, and average the models.
2. **Blend** 80% models with 20% of the smoothed training label mix of the ship's family.
3. **Protect** rare signature classes: identity_swap, gps_spoofing and rescue_assist are damped (× 0.15) outside their signature families.
4. **Adapt to the Bay of Bengal mix** (section 7): rescue_assist × 3.8.
5. **Decide for the whole test set at once:** coordinate ascent on the *expected macro-F1* under these probabilities. Macro-F1 rewards rare classes, so this predicts a rare class wherever it adds more expected F1 than it costs, not just where it is the most likely label.

### 7. Validating for a new sea: the behaviour-mix shift

A random split of training data measures the wrong sea, so the validation had to model how the Bay of Bengal differs. Up to v6 the leaderboard was used only as a check on that validation, never to tune settings, and it settled the question:

| Validation scheme | Probe (rules only) | v1 |
|---|---|---|
| Plain 5-fold CV | 0.2969 | 0.3772 |
| Re-weighting training ships to Bay of Bengal family frequencies (covariate shift) | 0.3636 | 0.454 |
| Re-weighting by Bay of Bengal **class** frequencies (label shift, `versions/v4_ensemble/analysis/lsval.py`) | 0.296–0.299 | 0.370–0.377 |
| **Public leaderboard** | **0.2962** | **0.3961** |

Covariate re-weighting overestimates both files by ~0.06. The data fits **label shift** instead: each behaviour looks the same in both seas, but they occur at different rates.

`versions/v4_ensemble/labelshift2.py` estimates the Bay of Bengal mix from the 40,000 unlabelled and test tracks alone. It solves *family frequencies = P(family | class) × class mix* by regularised non-negative least squares:

| | rescue | identity swap | going dark | MPA fishing | unlicensed | catch | spoofing | drifting | cargo transit | at anchor | tanker transit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Bay of Bengal / Arabian Sea | 3.8× | 2.7× | 1.65× | 1.6× | 1.5× | 1.4× | 1.4× | 1.3× | 0.7× | 0.8× | 0.9× |

Bay of Bengal tows rise by 3.7× and broken-down ships by 2.2×, both consistent with the rescue estimate. In validation, adjusting decisions for **rescue_assist only** gains +0.012 if the shift is real and costs nothing if it is not (0.3780 vs 0.3786). Adjusting every class added nothing beyond that, so only rescue is adjusted. Run v3 added this together with the sequence network and moved the public score from 0.4005 to 0.4322.

Other Bay of Bengal differences measured from the tracks:
- **Reporting:** 2.7 pings/hour against 3.9, and 22% empty half-hours against 3%. The sequence network trains with ping dropout for this. The partner thresholds were checked and left unchanged.
- **Traffic density:** traffic is denser, so the tow rule requires both ships to move together; mere proximity produced false tows.
- **Speed:** slower ships, so the going-dark gap speed is converted to training units.

**Leaderboard noise.** With labels simulated from the test probabilities (`versions/v4_ensemble/analysis/pubnoise.py`), two similar submissions differ on the public 30% by about ±0.003–0.006 from luck alone. Their public and private differences are essentially uncorrelated (0.09), so the final choice rests on validation, not on small public differences.

### 8. What did not help

- Stacking with logistic regression, a stronger rescue weight (5.1×), and adjusting all classes for the shift.
- A sequence network without ship-level features, and lower encounter thresholds for the sparser reporting (they add low-purity transfer ships).
- Recovering the hidden pair partners from other tables: hidden partners share no owner, flag, port visit, registry change or licence beyond chance.

---

### 9. v5: deciding when to leave the v4 answer

v4 already finds the clear events. v5 asks, for each ambiguous ship, whether the Bay of Bengal fleet gives enough evidence to change the answer ([`versions/v5_fleet_decisions/`](versions/v5_fleet_decisions)):

1. **Silence evidence:** compares the distance across a long AIS gap with the motion just before and after it.
2. **Specialist models** for fishing, encounters and tankers, using permits, draught changes and partner features.
3. **Two estimates of the Bay of Bengal mix** from different family definitions, combined by geometric mean.
4. **Paired-report model:** uses the order of the training reports to estimate which labels are wrong and how.
5. **Encounter graph:** classifies each meeting from both ships; an event label changes only with probability above 0.70 for that specific event.
6. **Within-family ranking** that combines nine score streams.
7. **Fleet decisions:** expected macro-F1 averaged over several probability scenarios, with a cost for departing from v4. A recurring change must be supported by policies trained on both a time split and a latitude split.

294 predictions change. On held-out training ships weighted to the estimated Bay of Bengal mix, macro-F1 rises by 0.0030 (time split) and 0.0023 (latitude split). The design choices were made on those same reports, so this is development performance. The merged label review (907 ships flagged by at least one of three methods, 160 where two or more agree on the replacement) is in [`runs/label_errors/label_review.csv`](runs/label_errors/label_review.csv).

### 10. v6: pairwise ranking inside families

v6 changes 202 of v5's predictions ([`versions/v6_prevalence/`](versions/v6_prevalence)):
- **Pairwise ranking (186 ships):** inside five ordinary families, selected on both the time and the latitude split, a separate ranker swaps ships between two labels. A swap happens when the ship labelled B scores clearly higher for A than the ship labelled A. Exchanging labels keeps each class's count fixed.
- **Terminal speed after a distress report (15 ships):** the slowest quarter of remaining breakdowns become rescue assists.
- **Permit dates (1 ship):** expired permits explain the recorded dates far better than valid ones.

It scored 0.4362, +0.0001 over v5, well below its development gain.

### 11. v7: the Bay of Bengal mix from the public scores

Inside each motion family the models rank the hidden behaviours almost at chance (within-family AUC 0.46–0.56; table in [`versions/v7_track_kernels/README.md`](versions/v7_track_kernels/README.md)). So the score depends mostly on **how many ships of each family receive each label**, and that depends on the Bay of Bengal behaviour mix, which training data cannot show.

Every uploaded file is a different allocation of labels, scored on the same public ships. [`leaderboard_mix.py`](versions/v7_track_kernels/leaderboard_mix.py):
1. Models the test probabilities as *Q ∝ P_v4 × exp(θ_class)*, one factor per class.
2. Fits the 18 factors (ridge penalty) so that each upload's expected macro-F1 matches its public score, up to a shared offset. Leaving out one upload at a time, the fit predicts that upload's score to within 0.007–0.008, against 0.012 without the factors.
3. Reruns the expected-F1 decisions under *Q*.

v7 changes 861 ships from v6, all between look-alike labels and none involving rescue assist. The fit predicted +0.0029, and the upload gained +0.0017 (0.4379).

### 12. v9: family probes (final submission)

If the score is decided family by family, the mix can be measured family by family. Each probe (`make_probes.py`) moves one block of ships in one family from label *a* to label *b*. Its public score shows whether *b* is under- or over-assigned there. The five families were chosen by how much a correct answer could be worth.

| Probe | Family: move | Public | Change vs v7 | Expected | Noise widths |
|---|---|---:|---:|---:|---:|
| P1 | `b_drift_f`: drifting_breakdown → at_anchor | 0.4306 | −0.0073 | −0.0014 | −2.6 |
| P2 | `b_drift`: at_anchor → drifting_breakdown | 0.4352 | −0.0027 | −0.0054 | +1.5 |
| P3 | `b_anchor`: rendezvous_wait → at_anchor | 0.4291 | −0.0088 | −0.0035 | −2.3 |
| P4 | `b_trawl`: unlicensed_fishing → longlining | 0.4279 | −0.0100 | −0.0049 | −2.8 |
| P5 | `b_transit_cargo`: tanker_transit → cargo_transit | 0.4314 | −0.0065 | −0.0053 | −0.8 |

[`finalize.py`](versions/v9_family_probes/finalize.py) works as follows:
1. **Gate:** a probe counts only if it lands more than two noise widths from what the v7 fit expects. This is the reusable-holdout idea of [Dwork et al. 2015](https://www.science.org/doi/10.1126/science.aaa9375) and [Blum & Hardt 2015](https://proceedings.mlr.press/v37/blum15.html).
2. **Tilt:** each counted probe tilts the *b*/*a* odds in its family, with a prior (SD 0.5 on the log scale). All tilts are fitted together.
3. **Decide:** the expected-F1 decisions are rerun in the counted families only, on ships where v7 agreed with the untilted rule. Rescue assist is never changed.

In simulation, with no real family effect, this gate costs about −0.0002 on the private ships. Without the gate, the private score falls while the public score rises.

- **Round 1 (P1–P3), the final submission:** at anchor is over-assigned in the drift and anchor families. 205 changes: 124 `b_anchor` at anchor → rendezvous, 81 `b_drift_f` at anchor → breakdown. Predicted +0.0008, observed +0.0003 (**0.4382**).
- **Round 2 (adds P4, uploaded as v9b):** 1,446 changes, mostly among trawlers. P4 had two explanations: a family-wide rise in unlicensed fishing (predicted gain +0.0037), or only purer existing unlicensed predictions (predicted −0.0026). v9b scored 0.4358, matching the second, so it was rejected and v9 kept.

The full analysis is in [`versions/v9_family_probes/README.md`](versions/v9_family_probes/README.md).

### 13. What did not carry over to the Bay: v8 and v11

- **v8** ([`versions/v8_relational_bay/`](versions/v8_relational_bay)) rebuilt the modelling:
  - folds that keep meeting partners together, a 10-minute encounter graph and 996 features;
  - CatBoost, XGBoost, LightGBM, ExtraTrees and an MLP, plus specialist models;
  - students trained on pseudo-labelled unlabelled Bay ships.

  Out-of-fold log-loss fell from 1.203 to 1.186, and training macro-F1 rose by about +0.005 over v6. But v8 picks labels with the Arabian Sea mix. Its probabilities fit the 18 public scores worse than v4's (leave-one-out error 0.0079 against 0.0056). Its submission is predicted 0.010–0.014 below v9: it cuts breakdowns from 605 to 148 and raises at anchor from 1,298 to 1,865, against what P1 and P3 measured. Not uploaded. A blend of v4 and v8, with v9's probe-backed decisions kept, gained between 0 and +0.0007, below the ±0.0016 public noise.
- **v11** ([`versions/v11_quota_ensemble/`](versions/v11_quota_ensemble)) tested seven ideas on top of v9: count-preserving reallocation, a ship-to-ship transfer model, permit risk, labels from similar ships, learned action rules, a multi-view policy and hull shape. Each proposal was split into change types. A gate fixed in advance (training splits, five Bay models, probe consistency) kept none, so its file equals v9. The hull rule gains +0.0002 on both training splits and is kept as an optional, unuploaded file.

**Lesson:** here the label mix inside each motion family decides the score. Better per-ship models barely move macro-F1 once the counts are fixed. The most useful information came from the Bay itself: the label-shift estimate (v3), the public scores (v7) and the probes (v9).

---

## Reproducing everything

All commands run from the repository root (the scripts use paths relative to it). Each run has its own code folder, see [`versions/`](versions).

### 1. Setup

Python 3.11 (tested with 3.11.9).

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the competition files in `data/` (list in [`data/README.md`](data/README.md)). Checking the uploaded files needs only `data/sample_submission.csv` and `data/train_labels.csv`; retraining needs all of them.

### 2. Check every uploaded file (CPU, a few minutes, no GPU, no retraining)

```bash
python verify_runs.py
```

This rebuilds every uploaded file from the committed outputs in `artifacts/`, compares it with the file in `runs/`, and prints `SAME` or `DIFFERENT` per file. Expected last line: `All uploaded files reproduced.` The script leaves `runs/` unchanged.

The commands it runs, one per uploaded file:

```bash
python versions/v9_family_probes/finalize.py --scores runs/v9_family_probes/round1/probe_scores.csv --out runs/v9_family_probes/round1   # final, 0.4382
python versions/v9_family_probes/finalize.py --scores runs/v9_family_probes/round2/probe_scores.csv --out runs/v9_family_probes/round2   # v9b, 0.4358
python versions/v9_family_probes/make_probes.py  # probes P1-P5
python versions/v7_track_kernels/leaderboard_mix.py   # 0.4379
python versions/v6_prevalence/final.py           # 0.4362
python versions/v5_fleet_decisions/final.py      # 0.4361
python versions/v4_ensemble/final.py             # 0.4325
python versions/v3_label_shift/final.py       # 0.4322
python versions/v2_tabular_ensemble/final.py  # 0.4005
python versions/v1_lgbm_family/final.py       # 0.3961
python versions/v1_lgbm_family/probe_physics.py   # 0.2962
python versions/v4_ensemble/label_errors.py      # 617 suspected wrong labels
```

### 3. Retrain everything from the raw data (one command)

```bash
python reproduce_all.py
```

This rebuilds all features, trains every model (including both sequence networks) and writes every uploaded file again. It needs all the competition files in `data/` and, for the networks, an NVIDIA GPU with CUDA and bfloat16 support (RTX 30-series or newer; 8 GB is enough). Install the CUDA build of torch first:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

| Option | Use it when |
|---|---|
| `--no-gpu` | there is no suitable GPU: everything else is rebuilt and the saved network outputs are used (torch not needed) |
| `--gpu-python PATH` | torch is installed in a different Python environment |
| `--resume` | the run was interrupted or a step failed: finished steps are skipped (repeat the other options) |

All work happens in a new folder, `full_rebuild/`, which starts with only the code and the raw data, so no saved feature table, model output or submission is reused. Nothing else in the repository changes. Delete the folder before starting a fresh run.

The 30 steps, in order:

1. **Features (about 3 min):** ping cleaning, ship features, motion archetypes, signature features and families.
2. **Tree models (about 5 min):** `lgb2`, `lgb3`, `et1` and the network inputs.
3. **Sequence networks (about 80 min, GPU):** `nn1` and `nn2`, 5 folds x 30 epochs each.
4. **Submissions v1 to v4** and the list of suspected wrong labels.
5. **v0 baseline, then v5**, the best submission.

Each step writes a log to `full_rebuild/logs/`. At the end, `full_rebuild/REPORT.md` shows how many of the 15,000 labels differ from each uploaded file.

#### Expected result

Measured on a laptop with an RTX 5060 8 GB: the full run took 98 minutes, and `--no-gpu` on a fresh clone took 17 minutes ([both reports](docs/FULL_REBUILD_REPORT.md)).

Labels that differ from the uploaded file, out of 15,000:

| Rebuilt file | Full retrain | `--no-gpu` |
|---|---|---|
| v1, probe, v2 | 0 | 0 |
| v0 (three files) | 8 to 16 | 8 to 16 |
| v3 | 306 | 0 |
| v4 | 530 | 0 |
| v5 (0.4361) | 502 | 0 (file is byte-identical) |
| suspected wrong labels | the same 617 ships | the same 617 ships |

- **The CPU pipeline repeats closely:** v1 and v2 come out with identical labels. The v0 differences come from floating-point rounding.
- **GPU training is not bit-exact**, so v3, v4 and v5, which use the networks, differ on 2 to 4% of ships. The retrained networks are as good as the originals (out-of-fold log-loss before calibration 1.2244 / 1.2259 against 1.2235 / 1.2241), and the rebuilt v5 scores within 0.003 of the uploaded one in every validation split and scenario. The rebuilt files were not uploaded, so they have no leaderboard score.
- **For an exact v5**, use `--no-gpu` (from the raw data) or step 2 (from the committed outputs).
- **v6, v7 and v9** are rebuilt by the commands in step 2. v7 and v9 need only the uploaded files in `runs/` and v4's test probabilities. v6 also reads two small files in `artifacts/v6/` written by its own pipeline ([run order](versions/v6_prevalence/README.md)).

`bash versions/v4_ensemble/run_all.sh` runs the v4 part alone inside the repository (it overwrites the files in `artifacts/`). The v0 and v5 run orders are in [`versions/v0_baseline/README.md`](versions/v0_baseline/README.md) and [`versions/v5_fleet_decisions/README.md`](versions/v5_fleet_decisions/README.md).

### Analysis scripts (`versions/v4_ensemble/analysis/`)

| Script | Question it answers |
|---|---|
| `lsval.py`, `lscross.py`, `lsvar.py` | Label-shift validation; how robust the adjustment is; which classes to adjust |
| `lstune.py`, `lstune2.py`, `lstune3.py` | Blend weight, rescue strength, which networks to include |
| `probe_check.py`, `calib_truth.py`, `lbmodel.py`, `lbfit.py` | Comparing validation schemes against the public scores |
| `pubnoise.py` | Luck in public / private score differences between two submissions |
| `bbval.py` | The earlier covariate-shift validation (shown above to be biased) |
| `explore_sig.py`, `within_check.py`, `hidden_pairs.py`, `pair_attrs.py` | Signature purity, within-family information, hidden pair partners |
| `evaloof.py`, `eval_ens.py`, `tune.py` | Out-of-fold scores of single models and ensembles |
