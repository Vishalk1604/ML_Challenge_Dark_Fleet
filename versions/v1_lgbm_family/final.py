"""Run v1_lgbm_family (public macro-F1 0.3961): calibrated model average + family label mix -> protect rare classes -> expected-F1 decisions.
python versions/v1_lgbm_family/final.py      (from the repository root)
Writes runs/v1_lgbm_family/submission.csv and runs/v1_lgbm_family/test_probabilities.npy
"""
import os
import numpy as np, pandas as pd
from decide import ef1_decide
from calib import iso_fit, iso_apply
from stack import fam_post, protect, FAM, y, fam_tr
from model import CLASSES

OUT = 'runs/v1_lgbm_family'
MODELS = ['lgb2']
W = 0.5   # weight of the model average; 1 - W goes to the family label mix
K = len(CLASSES)


def test_probs():
    x_ids = pd.read_parquet('artifacts/X_test.parquet', columns=['arch']).index.values.astype(str)
    fam_te = FAM[FAM.split == 'test'].fam.reindex(x_ids).values
    Pf = fam_post(fam_tr, y, fam_te)
    Pm = 0
    for m in MODELS:
        oof = np.load(f'artifacts/oof_{m}.npy'); pt = np.load(f'artifacts/ptest_{m}.npy')
        Pm = Pm + iso_apply(iso_fit(oof, y), pt) / len(MODELS)
    P = protect((1 - W) * Pf + W * Pm, fam_te)
    return x_ids, P


if __name__ == '__main__':
    x_ids, P = test_probs()
    d = ef1_decide(P)
    pred = pd.Series(np.array(CLASSES)[d], index=x_ids)
    sub = pd.read_csv('data/sample_submission.csv')
    assert set(sub.id) == set(pred.index) and len(sub) == 15000
    sub['label'] = sub.id.map(pred)
    assert sub.label.isin(CLASSES).all()
    os.makedirs(OUT, exist_ok=True)
    sub.to_csv(f'{OUT}/submission.csv', index=False)
    np.save(f'{OUT}/test_probabilities.npy', P)
    vc = sub.label.value_counts()
    print(OUT, 'written;', len(vc), 'classes predicted')
    print(vc.to_string())
