"""Run v3_label_shift (public macro-F1 0.4322): calibrated model average + family label mix -> protect rare classes -> Bay of Bengal mix -> expected-F1 decisions.
python versions/v3_label_shift/final.py      (from the repository root)
Writes runs/v3_label_shift/submission.csv and runs/v3_label_shift/test_probabilities.npy
"""
import os
import numpy as np, pandas as pd
from decide import ef1_decide
from calib import iso_fit, iso_apply
from stack import fam_post, protect, FAM, y, fam_tr
from model import CLASSES
import labelshift2

OUT = 'runs/v3_label_shift'
MODELS = ['lgb2', 'lgb3', 'et1', 'nn1']
W = 0.6   # weight of the model average; 1 - W goes to the family label mix
SHIFT_N0 = 2000                    # strength of the pull of the Bay of Bengal estimate towards the training mix
SHIFT_CLASSES = ['rescue_assist']  # only these classes are re-weighted
K = len(CLASSES)


def test_probs():
    te_ids = np.load('artifacts/seq/test_ids.npy')
    x_ids = pd.read_parquet('artifacts/X_test.parquet', columns=['arch']).index.values.astype(str)
    assert (te_ids == x_ids).all()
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
    # Bay of Bengal behaviour mix (labelshift2.py), applied to the validated classes only
    lw = labelshift2.weights(SHIFT_N0)
    lw = np.where(np.isin(np.arange(K), [CLASSES.index(k) for k in SHIFT_CLASSES]), lw, 1.0)
    print('label-shift weights:', {k: float(x) for k, x in zip(CLASSES, lw.round(2)) if x != 1})
    P = P * lw
    P = P / P.sum(1, keepdims=True)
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
