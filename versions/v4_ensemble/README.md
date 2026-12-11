# v4_ensemble: public macro-F1 0.4325

Changes from v3: adds a second network seed (`nn2`) and raises the model weight to 0.8. This is the complete model code that v5 builds on, including the analysis scripts behind each decision.

**Rebuild the uploaded file** (from the repository root, about a minute, no retraining):

```
python versions/v4_ensemble/final.py
```

Output: [`runs/v4_ensemble/`](../../runs/v4_ensemble). 

**Train this version from the raw data** (from the repository root):

```
bash versions/v4_ensemble/run_all.sh
# separate GPU environment:  PY=python PY_GPU=/path/to/gpu-env/python bash versions/v4_ensemble/run_all.sh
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
| `label_errors.py` | suspected wrong training labels |
| `probe_map.py`, `analysis/` | validation and diagnostic scripts |
| `run_all.sh` | the whole pipeline |
