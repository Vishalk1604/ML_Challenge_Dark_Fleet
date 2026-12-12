# V8 — Relational Graph, Bay-Invariant Kinematics & Semi-Supervised Domain Adaptation

> **Status: not uploaded.** The validation below is on Arabian Sea training ships. On the Bay of Bengal test set, v8 picks labels with the training label mix. Fitted to the 18 public scores, its submission is predicted 0.010–0.014 below the final v9, and its probabilities fit those scores worse than v4's. See section 13 of the [main README](../../README.md). Its probabilities are used as inputs in v11.

## 1. Diagnosis of the V4 / V5 / V6 / V7 Plateau
Previous versions (`v5` at **0.4361** public macro-F1; `v6` at **0.4362**; `v7` negative on all CV variants) plateaued because they left `v4`'s base probability engine untouched (`oof_lgb2`, `oof_lgb3`, `oof_et1`, `oof_nn1`, `oof_nn2`) and only tuned post-hoc heuristics or swaps on top. Auditing the raw AIS pings, side tables, and `v4`/`v5`/`v6` predictions revealed five structural bottlenecks:

1. **Uncontrolled Pair Leakage & Sea-Leaking Columns:** `challenger.groups` only merged explicit `partner_id`/`swap_partner` links, leaving 981/1362 (`time`) and 1000/1362 (`latitude`) hidden label-order pairs split across CV folds (`artifacts/train_pairs_from_order.csv`). Meanwhile `challenger.data()` included raw cross-sea shifters (`old_bloc` timestamp AUC=1.000 between AS and BB, `old_split`, `speed_fac`, unadjusted gap counts `gaps_1h`, `dt_q90`, and encounter density counts `enc10_lt10_pts`).
2. **Missing Model Diversity & Underfit Tiny Signature Groups:** V4–V6 had zero CatBoost (oblivious trees), zero XGBoost, zero noise-downweighted training, and no `unlabelled` Bay adaptation. Furthermore, global trees with large minimum leaf sizes (`min_child_samples=100`) underfit tiny crisp signature groups (`f_dims` n=8, `f_tow` n=14, `f_nolic` n=28, `b_other` n=37), while V4's uniform `0.8 * Pm + 0.2 * Pf` diluted strong groups (`b_transit_cargo`, `f_distress`, `f_pair`).
3. **Smeared 30-Min Encounters & Missed Non-Tug Rescuers:** `v4`–`v6` bucketed pings into coarse 30-minute bins, missing thousands of close passages (`< 5 km`) in both AS (`12,883` train tracks) and BB (`6,165` test + `10,074` unlabelled tracks). V4–V6 also locked non-tug rescuers (`VWYLJ7Z2`, `nontug_tr=6` with 5/6 true `rescue_assist`, `nontug_te=16`) into breakdown or transit predictions.
4. **Bay Speed Shift Breaking `v6` Distress Heuristics:** Bay of Bengal ships travel slower and report more sparsely (`~2.8 vs ~4.0 pings/h`). `v6`'s raw `finish_speed` rule inside `f_distress` dropped sharply under Bay speed-band matching (`0.39155 -> 0.38904` on `time`).
5. **Unlabelled Bay Tracks Unused for Representation Learning:** The 25,000 `unlabelled` BB tracks (sharing exact Oct–Nov 2026 timeframe and geography with `test`) were only used for naive priors rather than cross-domain pseudo-label adaptation and joint BB encounter graph discovery.

---

## 2. V8 Architecture & New Methodology

### 2.1 Zero-Leakage Pair-Clean CV Harness ([`common.py`](common.py))
- Built `pair_clean_folds(x_train, mode)` for both `time` and `latitude` splits merging mutual encounter partners, swap partners, **and** `train_pairs_from_order.csv` via union-find prior to time/latitude partitioning (`0` leaked order, partner, or swap edges across folds).
- Evaluates against exact V5 and V6 OOF baselines (`source`, `prior`, `mixed`, `family`) plus `bay_speed_band_weights` (`AS` rows reweighted within `arch` to match the Bay `test + unlabelled` `sog_q50` distribution) and 2,000-rep block-bootstrap 95% CIs over connected pair blocks.

### 2.2 Multi-Modal Relational & Bay-Invariant Feature Pipeline ([`encounters_v8.py`](encounters_v8.py), [`features_v8.py`](features_v8.py))
Generates `artifacts/v8/encounters_v8.parquet` `(65000, 37)` and `artifacts/v8/features_v8.parquet` `(65000, 996)`:
- **10-Minute Linearly Interpolated Encounter & Swap Graph (`encounters_v8.py`):** Interpolates AS (25k tracks) and combined BB (`unlabelled` + `test` = 40k tracks) onto 600s slots (`<= 4h` gap), spatially hashes `(slot, 0.15 deg)` neighborhoods, computes multi-radius contacts (`<0.5, 1, 2, 5, 10 km`), aligned moving pairs, cross-type interactions (`fishing+reefer`, `bunker+ship`, `tanker+tanker`), 2-hop partner degree, non-tug rescuer kinematics, and complementary endpoint/jump handoff scores.
- **Raw Ping Physics, MPA Polygon Geometry & Sector Licences (`features_v8.py`):** Computes ping-level vector ocean-current flow residuals (`v8_flow_res_*`), dead-reckoning consistency (`v8_dr_vec_res_*`, `v8_dr_sog_ratio_*`), early/mid/late & rolling-5 speed profiles, COG entropy & turn autocorrelation, Shapely exact signed MPA boundary distances & `v8_gap_crosses_mpa_cnt`, visited 2x2-degree sector licence coverage, static ship proportions (`v8_gt_per_L3`, `v8_draught_over_L`), compact `(320, 41)` sequence stats, and joins V5/V6/V7 evidence tables.
- **Adversarial Cleanup & Tie-Safe Within-(Sea, Arch) Rank-Gaussianization:** Drops `old_bloc`, `old_split`, `speed_fac`, identifiers, and constant-in-AS columns; maps distribution-shifting kinematic, reception, gap, and encounter metrics into tie-safe normal scores inside `(sea, arch)` across all 9 true archetypes (`0.0` preserved identically for zero/sentinel ties so defaults do not leak sea identity).

### 2.3 Stage-1 Multi-Architecture Ensemble & Noise-Aware Training ([`models_v8.py`](models_v8.py))
Trained strictly inside `pair_clean_folds` on both `time` and `latitude` across three feature views (`FEAT_ALL`, `FEAT_BAY_SAFE`, `FEAT_COMPACT`):
- `cb_bay`, `cb_cmp`: GPU CatBoost oblivious trees (`depth=6, l2_leaf_reg=15`).
- `xgb_bay`, `xgb_clean`: GPU XGBoost (`max_depth=5`), where `xgb_clean` estimates fold-internal mislabeled rows via inner 3-fold XGBoost (`p[y] < 0.015 & p_max > 0.60`, downweighted to `0.15`).
- `lgb_bay`, `lgb_cmp`: Regularized shallow LightGBM (`num_leaves=20, min_child_samples=100, reg_lambda=15`).
- `et_v8`: Depth-regularized ExtraTrees (`max_depth=18, min_samples_leaf=10`).
- `mlp_v8`: Custom vectorized Residual MLP (`LayerNorm + SiLU/GELU + Dropout(0.30) + AdamW + Cosine LR + label smoothing 0.05`).

### 2.4 Domain Specialists & Semi-Supervised Bay Adaptation ([`specialists_v8.py`](specialists_v8.py), [`bay_adapt_v8.py`](bay_adapt_v8.py))
- **Targeted Cross-Fitted Specialists:** `permits_fishing` (`unlicensed_fishing` AUC 0.7865 / 0.7885), `identity_swap` (AUC 0.6905 / 0.6743), `encounters_pair` (`catch_transshipment` 0.8913 / 0.8845, `fuel_transfer` 0.9225 / 0.9197), hierarchical Empirical-Bayes family priors (`Pf`), and regularized `PCA(96)` Logistic Regression on V7 multiscale track kernels (`spec_kernel_pca96`).
- **Fold-Pure Semi-Supervised Bay of Bengal Adaptation (`bay_adapt_v8.py`):** Inside each fold `f` (teacher trained strictly on `folds != f` with internal validation holdout, zero leakage to `va`), combines GPU CatBoost + XGBoost teachers on `unlabelled` Bay tracks, applies damped MLLS shift alignment (`clip(0.55..2.4)`), selects confident & rare-event Bay tracks (`~1,460–4,668 / 25,000`), and trains Bay-adapted students `bay_cb` and `bay_xgb`. Both strictly improved AS validation log-loss (`cb_bay 1.20006 -> bay_cb 1.19911` on `time`; `1.20414 -> 1.20249` on `latitude`).

### 2.5 Calibration, Bay-Invariant Distress Composite & Decision Pipeline ([`calibrate_decide_v8.py`](calibrate_decide_v8.py), [`final.py`](final.py))
- **Analytical-Gradient Convex Log-Odds Stacker + Rank Specialists + Group `Pf`:** Combines all V8 models (`v8_pure`, OOF log-loss `1.18812` time / `1.18886` latitude vs V4 `1.20300` / `1.20314`), and optionally pre-built sequence models `seq_nn1` + `seq_nn2` (`v8_hybrid`, OOF log-loss **`1.18610`** time / **`1.18658`** latitude). Rank-only specialist mixing (`w_mass=0`) sharpens within-subset ordering without inflating predicted counts.
- **Bay-Invariant 6-Axis `f_distress` Composite & Spillover Guard:** Replaces noisy raw speed rules with a strictly OOF standardized composite (`+dcog_med_rg_arch - v8_dr_sog_ratio_med_rg_arch - v8_sog_min_roll5_rg_arch - 0.8*dm_finish_speed_rg_arch + 0.6*old_visit_days_mean + 0.6*v8_cog_entropy_rg_arch`, OOF AUC **0.6622** on `time`, beating our 18-feat classifier `0.5473` and prior `spec_rescue_distress` `0.4896`). Applies `b_*` low-confidence `fuel_transfer` spillover guard (`<0.25 -> *0.25`) before `ef1_decide`, then assigns `f_tow`, high-confidence non-tug rescuers (`pt_nav2 > 0 & nav2_any == 0 & enc10_rescuer_score >= 3 & sog_q50 > 2 & enc10_best_pt_sog > 2`), and OOF quantile threshold inside `f_distress` (`frac ~ 0.52`).
- **Joint Time + Latitude Fusion (`final.py`):** Averages calibrated log-probabilities (`corr = 0.99973`, `label agreement = 97.59%`), aligns IDs to `data/sample_submission.csv`, and writes verified submissions.

---

## 3. Observed Validation Results (`runs/v8_relational_bay/validation.csv`)

### OOF Log-Loss Progression
| Stage | `time` OOF Log-Loss | `latitude` OOF Log-Loss |
|---|---:|---:|
| V4 full ensemble (`oof`) | 1.20300 | 1.20314 |
| V8 Stage-1 `cb_bay` alone | 1.20006 | 1.20414 |
| V8 Stage-2 `bay_adapt_cb` | 1.19911 | 1.20249 |
| V8 Pure Stack (`11` models) | 1.19385 | 1.19653 |
| V8 Pure Stack + Spec + `Pf` | 1.18812 | 1.18886 |
| V8 Hybrid Stack + Spec + `Pf` | **1.18610** | **1.18658** |

### Macro-F1 Comparison vs V5 (`0.4361` LB) and V6 (`0.4362` LB)
*(All V8 results evaluated on zero-leakage `pair_clean_folds` with 2,000-rep block-bootstrap 95% CIs)*

| Split | Policy | `source` | `prior` | `mixed` | `family` | `bay_src` | `bay_pri` | `bay_mix` | `bay_fam` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `time` | V5 | 0.38144 | 0.38809 | 0.41908 | 0.44716 | 0.37228 | 0.38033 | 0.40608 | 0.43483 |
| `time` | V6 | 0.38379 | 0.39155 | 0.42159 | 0.44864 | 0.37458 | 0.38365 | 0.40838 | 0.43613 |
| `time` | **V8 Pure** | 0.38662 | 0.39200 | 0.42605 | 0.45638 | 0.38079 | 0.38682 | 0.41747 | 0.45017 |
| `time` | **V8 Hybrid** | **0.38924** | **0.39357** | **0.42887** | **0.46056** | **0.38398** | **0.38891** | **0.42081** | **0.45477** |
| `latitude` | V5 | 0.38019 | 0.38774 | 0.41699 | 0.44525 | 0.37111 | 0.37982 | 0.40562 | 0.43418 |
| `latitude` | V6 | 0.38283 | 0.39161 | 0.41994 | 0.44720 | 0.37344 | 0.38321 | 0.40805 | 0.43568 |
| `latitude` | **V8 Pure** | 0.38429 | 0.38980 | 0.42291 | 0.45408 | 0.37846 | 0.38408 | 0.41577 | 0.44909 |
| `latitude` | **V8 Hybrid** | **0.38718** | **0.39193** | **0.42618** | **0.45851** | **0.38183** | **0.38655** | **0.41949** | **0.45405** |

Notable paired 95% block-bootstrap CIs (`V8 Hybrid - V6` on `time`): `source +0.00545 [+0.00052, +0.01030]`, `mixed +0.00728 [+0.00118, +0.01414]`, `family +0.01193 [+0.00520, +0.02109]`. Largest class gains vs V6 (`prior`, avg time & latitude): `at_anchor` (`+0.0345`), `identity_swap` (`+0.0203`), `longlining` (`+0.0174`), `rendezvous_wait` (`+0.0057`), `research_survey` (`+0.0046`), and `drifting_breakdown` (`+0.0852` under `family`).

---

## 4. Reproducibility & File Map
Run sequentially to rebuild from raw data, or run `final.py` directly from `artifacts/v8/`:
```bash
python versions/v8_relational_bay/encounters_v8.py
python versions/v8_relational_bay/features_v8.py
python versions/v8_relational_bay/models_v8.py --modes time latitude
python -c "import sys; sys.path.insert(0, 'versions/v8_relational_bay'); import specialists_v8, bay_adapt_v8; [specialists_v8.run_specialists(m) or bay_adapt_v8.run_bay_adaptation(m) for m in ('time','latitude')]"
python versions/v8_relational_bay/calibrate_decide_v8.py --modes time latitude --both
python versions/v8_relational_bay/final.py
```
- Primary submission: [`runs/v8_relational_bay/submission.csv`](../../runs/v8_relational_bay/submission.csv) (`15,000` rows, `sha256: 8894e8da62de323e7fc91de8f18d331367c05623722458965c3795df736d5c35`, `2,516` changes vs V6, `2,494` changes vs V5).
- Standalone Pure variant (zero V4 OOF inputs): [`runs/v8_relational_bay/submission_pure.csv`](../../runs/v8_relational_bay/submission_pure.csv).
