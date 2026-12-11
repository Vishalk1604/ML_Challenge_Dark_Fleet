# v3_label_shift: public macro-F1 0.4322

Changes from v2: adds the GPU sequence network (`nn1`), re-weights rescue_assist to the estimated Bay of Bengal behaviour mix, converts the going-dark gap speed to training units, and gives the models weight 0.6.

**Rebuild the uploaded file** (from the repository root, about a minute, no retraining):

```
python versions/v3_label_shift/final.py
```

Output: [`runs/v3_label_shift/`](../../runs/v3_label_shift). 

**Train this version from the raw data** (from the repository root):

```
python versions/v3_label_shift/features.py
python versions/v3_label_shift/prep.py
python versions/v3_label_shift/labels.py
python versions/v3_label_shift/sigfeats.py
python versions/v1_lgbm_family/families.py
python versions/v3_label_shift/families.py
python versions/v3_label_shift/model2.py lgb2
python versions/v3_label_shift/seqprep.py
python versions/v3_label_shift/model3.py lgb3
python versions/v3_label_shift/model3.py et1
python versions/v3_label_shift/seqnn.py --tag nn1 --seed 0
python versions/v3_label_shift/final.py
```

## Files

| File | Does |
|---|---|
| `features.py`, `prep.py`, `labels.py`, `sigfeats.py` | cleaning, ship features, motion archetypes, labels |
| `families.py` | signature family rules of this version |
| `model.py`, `model2.py` | LightGBM `lgb2` |
| `calib.py`, `stack.py`, `decide.py` | calibration, family label mix, expected-F1 decisions |
| `final.py` | settings at the top; writes the submission |
| `seqprep.py`, `seqnn.py` | per-ping tensors and the sequence network |
| `model3.py` | `lgb3` and `et1` |
| `labelshift2.py` | Bay of Bengal behaviour-mix estimate |
