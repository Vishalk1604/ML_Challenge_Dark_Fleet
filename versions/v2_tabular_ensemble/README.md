# v2_tabular_ensemble: public macro-F1 0.4005

Changes from v1: adds a LightGBM with the family as a feature (`lgb3`) and ExtraTrees (`et1`); the tow rule now needs both ships to move together.

**Rebuild the uploaded file** (from the repository root, about a minute, no retraining):

```
python versions/v2_tabular_ensemble/final.py
```

Output: [`runs/v2_tabular_ensemble/`](../../runs/v2_tabular_ensemble). 

**Train this version from the raw data** (from the repository root):

```
python versions/v2_tabular_ensemble/features.py
python versions/v2_tabular_ensemble/prep.py
python versions/v2_tabular_ensemble/labels.py
python versions/v2_tabular_ensemble/sigfeats.py
python versions/v1_lgbm_family/families.py
python versions/v2_tabular_ensemble/families.py
python versions/v2_tabular_ensemble/model2.py lgb2
python versions/v2_tabular_ensemble/seqprep.py
python versions/v2_tabular_ensemble/model3.py lgb3
python versions/v2_tabular_ensemble/model3.py et1
python versions/v2_tabular_ensemble/final.py
```

## Files

| File | Does |
|---|---|
| `features.py`, `prep.py`, `labels.py`, `sigfeats.py` | cleaning, ship features, motion archetypes, labels |
| `families.py` | signature family rules of this version |
| `model.py`, `model2.py` | LightGBM `lgb2` |
| `calib.py`, `stack.py`, `decide.py` | calibration, family label mix, expected-F1 decisions |
| `final.py` | settings at the top; writes the submission |
| `seqprep.py` | ship-level feature matrix used by ExtraTrees |
| `model3.py` | `lgb3` (uses the v1 family rules as its input feature) and `et1` |
