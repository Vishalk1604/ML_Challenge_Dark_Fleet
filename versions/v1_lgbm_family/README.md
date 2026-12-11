# v1_lgbm_family: public macro-F1 0.3961

First version: one LightGBM, calibrated and blended 50/50 with the signature-family label mix, rare classes protected, expected-macro-F1 decisions.

**Rebuild the uploaded file** (from the repository root, about a minute, no retraining):

```
python versions/v1_lgbm_family/final.py
```

Output: [`runs/v1_lgbm_family/`](../../runs/v1_lgbm_family). 

**Train this version from the raw data** (from the repository root):

```
python versions/v1_lgbm_family/features.py
python versions/v1_lgbm_family/prep.py
python versions/v1_lgbm_family/labels.py
python versions/v1_lgbm_family/sigfeats.py
python versions/v1_lgbm_family/families.py
python versions/v1_lgbm_family/model2.py lgb2
python versions/v1_lgbm_family/final.py
```

## Files

| File | Does |
|---|---|
| `features.py`, `prep.py`, `labels.py`, `sigfeats.py` | cleaning, ship features, motion archetypes, labels |
| `families.py` | signature family rules of this version |
| `model.py`, `model2.py` | LightGBM `lgb2` |
| `calib.py`, `stack.py`, `decide.py` | calibration, family label mix, expected-F1 decisions |
| `final.py` | settings at the top; writes the submission |
| `probe_physics.py` | rules-only probe upload (public 0.2962), `python versions/v1_lgbm_family/probe_physics.py` |
