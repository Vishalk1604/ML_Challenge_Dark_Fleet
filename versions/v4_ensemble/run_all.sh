#!/usr/bin/env bash
# Full pipeline from raw data to the v4 submission (runs/v4_ensemble). Run from the repository root:
#   bash versions/v4_ensemble/run_all.sh
# PY = CPU Python with requirements.txt; PY_GPU = Python with torch + CUDA (requirements-gpu.txt).
set -euo pipefail
PY=${PY:-python}
PY_GPU=${PY_GPU:-$PY}
V=versions/v4_ensemble
mkdir -p artifacts/logs

$PY $V/features.py                  # ping-level cleaning + ship features       -> artifacts/F_*, hp_*, jumps_*
$PY $V/prep.py                      # archetypes, Bay of Bengal speed scaling   -> artifacts/X_*
$PY $V/labels.py                    # labels as class ids                       -> artifacts/y_train.npy
$PY $V/sigfeats.py                  # signature features (zones, licences)      -> artifacts/S_*
$PY versions/v1_lgbm_family/families.py   # v1 family rules: input feature of lgb3  -> artifacts/families_v1.parquet
$PY $V/families.py                  # final family rules                        -> artifacts/families_v3.parquet
$PY $V/model2.py lgb2               # LightGBM                                  -> artifacts/oof_lgb2.npy, ptest_lgb2.npy
$PY $V/seqprep.py                   # per-ping tensors and ship features        -> artifacts/seq/
$PY $V/model3.py lgb3               # LightGBM + family feature
$PY $V/model3.py et1                # ExtraTrees
$PY_GPU $V/seqnn.py --tag nn1 --seed 0 > artifacts/logs/log_nn1.txt 2>&1   # sequence network, seed 0
$PY_GPU $V/seqnn.py --tag nn2 --seed 1 > artifacts/logs/log_nn2.txt 2>&1   # sequence network, seed 1

$PY $V/final.py                     # v4 submission (public 0.4325)           -> runs/v4_ensemble/
$PY $V/label_errors.py              # suspected wrong training labels           -> runs/label_errors/
